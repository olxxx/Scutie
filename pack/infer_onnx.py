import argparse
import json
import os
import sys
import threading
import time
from typing import Callable
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def get_app_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def find_default_file(candidates: list[str]) -> str:
    for path in candidates:
        if os.path.isfile(path):
            return path
    return candidates[0]


def sample_next_token(
    logits: np.ndarray,
    generated_history: np.ndarray,
    temperature: float = 0.70,
    top_k: int = 40,
    top_p: float = 0.85,
    repetition_penalty: float = 1.05,
    do_sample: bool = True,
) -> int:
    """Match ScutieForCausalLM._sample in pure NumPy."""
    logits = logits.astype(np.float64, copy=True)

    if repetition_penalty is not None and repetition_penalty != 1.0 and generated_history.size > 0:
        unique_ids = np.unique(generated_history)
        scores = logits[unique_ids]
        logits[unique_ids] = np.where(scores > 0, scores / repetition_penalty, scores * repetition_penalty)

    if (not do_sample) or temperature is None or temperature <= 0:
        return int(np.argmax(logits))

    if temperature != 1.0:
        logits = logits / temperature

    vocab_size = logits.shape[0]
    if top_k is not None and 0 < top_k < vocab_size:
        kth_idx = np.argpartition(logits, -top_k)[-top_k]
        kth_val = logits[kth_idx]
        logits = np.where(logits < kth_val, -np.inf, logits)

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_indices = np.argsort(-logits, kind="mergesort")
        sorted_logits = logits[sorted_indices]
        max_val = sorted_logits[0]
        exp_logits = np.exp(sorted_logits - max_val)
        probs_sorted = exp_logits / np.sum(exp_logits)
        cumulative = np.cumsum(probs_sorted)
        remove = cumulative > top_p
        remove[1:] = remove[:-1].copy()
        remove[0] = False
        logits[sorted_indices[remove]] = -np.inf

    max_l = np.max(logits)
    exp_l = np.exp(logits - max_l)
    probs = exp_l / np.sum(exp_l)
    return int(np.random.choice(vocab_size, p=probs))


def build_chat_prompt(conversation: list[dict[str, str]]) -> str:
    """Match tokenizer_config.json chat_template (no system segment)."""
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in conversation]
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def resolve_intra_threads(threads: int = 0) -> int:
    """Resolve ORT intra-op thread count: explicit >0, or min(max(1, logical_cores // 2), 6)."""
    if threads > 0:
        return threads
    logical_cores = os.cpu_count() or 1
    physical_cores = max(1, logical_cores // 2)
    return min(physical_cores, 6)


class ScutieOnnxEngine:
    def __init__(self, onnx_path: str, tokenizer_path: str, config_path: str, threads: int = 0):
        if not os.path.isfile(onnx_path):
            raise FileNotFoundError(f"找不到 ONNX 模型文件: {onnx_path}")
        if not os.path.isfile(tokenizer_path):
            raise FileNotFoundError(f"找不到分词器文件: {tokenizer_path}")

        self.onnx_path = onnx_path
        self.tokenizer = Tokenizer.from_file(tokenizer_path)

        if os.path.isfile(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        else:
            cfg = {}

        self.num_layers = int(cfg.get("num_hidden_layers", 18))
        self.kv_heads = int(cfg.get("num_key_value_heads", 3))
        self.head_dim = int(cfg.get("head_dim", 64))
        self.max_pos = int(cfg.get("max_position_embeddings", 8192))
        self.bos_id = int(cfg.get("bos_token_id", 1))
        self.eos_id = int(cfg.get("eos_token_id", 2))

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = resolve_intra_threads(threads)
        sess_opts.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )

    def build_sft_inputs(
        self,
        conversation: list[dict[str, str]],
        history_rounds: int = 0,
        max_length: int = 512,
        max_new_tokens: int = 512,
    ) -> tuple[list[int], int]:
        history = conversation[:-1]
        latest_user = conversation[-1:]
        if history_rounds > 0 and history:
            trimmed = history[-(history_rounds * 2) :] + latest_user
        else:
            trimmed = latest_user

        prompt = build_chat_prompt(trimmed)
        ctx_limit = min(max_length, self.max_pos)
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        if len(input_ids) > ctx_limit:
            input_ids = input_ids[:ctx_limit]
        if not input_ids:
            input_ids = [self.bos_id]

        eff_new_tokens = min(max_new_tokens, max(1, self.max_pos - len(input_ids)))
        return input_ids, eff_new_tokens

    def build_pretrain_inputs(
        self,
        raw_prompt: str,
        max_length: int = 512,
        max_new_tokens: int = 512,
    ) -> tuple[list[int], int]:
        """Match web_demo.py v2+ pretrain rule: prepend BOS=1, stop at EOS=2."""
        encoded = self.tokenizer.encode(raw_prompt, add_special_tokens=False).ids
        input_ids = [self.bos_id] + encoded
        ctx_limit = min(max_length, self.max_pos)
        if len(input_ids) >= ctx_limit:
            input_ids = input_ids[-(ctx_limit - 1) :]
        eff_new_tokens = min(max_new_tokens, max(1, ctx_limit - len(input_ids)))
        return input_ids, eff_new_tokens

    def generate_from_ids(
        self,
        input_ids: list[int],
        max_new_tokens: int = 512,
        do_sample: bool = True,
        temperature: float = 0.70,
        top_p: float = 0.85,
        top_k: int = 40,
        repetition_penalty: float = 1.05,
        on_update: Callable[[str, int, float], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[str, int, float]:
        history_ids = list(input_ids)
        generated_ids: list[int] = []

        ort_inputs: dict[str, np.ndarray] = {
            "input_ids": np.asarray([input_ids], dtype=np.int64)
        }
        empty_kv = np.zeros((1, self.kv_heads, 0, self.head_dim), dtype=np.float32)
        for i in range(self.num_layers):
            ort_inputs[f"past_k_{i}"] = empty_kv
            ort_inputs[f"past_v_{i}"] = empty_kv

        t0 = time.time()
        last_clean = ""
        for _ in range(max_new_tokens):
            if stop_event is not None and stop_event.is_set():
                break

            outputs = self.session.run(None, ort_inputs)
            logits = outputs[0][0, -1, :]

            next_id = sample_next_token(
                logits,
                np.asarray(history_ids, dtype=np.int64),
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                do_sample=do_sample,
            )

            if next_id == self.eos_id:
                break

            generated_ids.append(next_id)
            history_ids.append(next_id)

            if on_update is not None:
                decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                clean = decoded.rstrip("\ufffd")
                if clean != last_clean:
                    last_clean = clean
                    on_update(clean, len(generated_ids), max(time.time() - t0, 1e-4))

            ort_inputs = {"input_ids": np.asarray([[next_id]], dtype=np.int64)}
            for i in range(self.num_layers):
                ort_inputs[f"past_k_{i}"] = outputs[1 + 2 * i]
                ort_inputs[f"past_v_{i}"] = outputs[2 + 2 * i]

        elapsed = max(time.time() - t0, 1e-4)
        final_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        if on_update is not None:
            on_update(final_text, len(generated_ids), elapsed)
        return final_text, len(generated_ids), elapsed

    def generate(
        self,
        conversation: list[dict[str, str]],
        history_rounds: int = 0,
        max_length: int = 512,
        max_new_tokens: int = 512,
        do_sample: bool = True,
        temperature: float = 0.70,
        top_p: float = 0.85,
        top_k: int = 40,
        repetition_penalty: float = 1.05,
        stream: bool = True,
    ) -> tuple[str, int, float]:
        input_ids, eff_new = self.build_sft_inputs(
            conversation,
            history_rounds=history_rounds,
            max_length=max_length,
            max_new_tokens=max_new_tokens,
        )
        printed_len = 0

        def _cli_stream(clean: str, _cnt: int, _elapsed: float):
            nonlocal printed_len
            if stream and len(clean) > printed_len:
                print(clean[printed_len:], end="", flush=True)
                printed_len = len(clean)

        return self.generate_from_ids(
            input_ids,
            max_new_tokens=eff_new,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            on_update=_cli_stream if stream else None,
        )


def parse_args():
    app_dir = get_app_dir()
    model_dir = os.path.join(app_dir, "model")
    default_onnx = find_default_file([
        os.path.join(model_dir, "scutie_sft.onnx"),
        os.path.join(model_dir, "scutie_pretrain.onnx"),
        os.path.join(app_dir, "scutie_sft.onnx"),
    ])
    default_tok = find_default_file([
        os.path.join(model_dir, "tokenizer.json"),
        os.path.join(app_dir, "tokenizer.json"),
    ])
    default_cfg = find_default_file([
        os.path.join(model_dir, "scutie_config.json"),
        os.path.join(app_dir, "scutie_config.json"),
    ])

    p = argparse.ArgumentParser(description="scutie-v5 ONNX 终端推理")
    p.add_argument("--model", type=str, default=default_onnx)
    p.add_argument("--tokenizer", type=str, default=default_tok)
    p.add_argument("--config", type=str, default=default_cfg)
    p.add_argument("--mode", type=str, default="chat", choices=["chat", "pretrain"])
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--history_rounds", type=int, default=0)
    p.add_argument("--do_sample", type=int, default=1, choices=[0, 1])
    p.add_argument("--temperature", type=float, default=0.70)
    p.add_argument("--top_p", type=float, default=0.85)
    p.add_argument("--top_k", type=int, default=40)
    p.add_argument("--repetition_penalty", type=float, default=1.05)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--seed", type=int, default=-1)
    p.add_argument("--show_speed", action="store_true")
    p.add_argument("--prompt", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    if args.seed >= 0:
        np.random.seed(args.seed)

    t_load = time.time()
    engine = ScutieOnnxEngine(args.model, args.tokenizer, args.config, threads=args.threads)
    load_s = time.time() - t_load

    if args.prompt is not None:
        if args.mode == "pretrain":
            ids, eff_new = engine.build_pretrain_inputs(args.prompt, args.max_length, args.max_new_tokens)
            printed = 0

            def _cb(clean, _c, _e):
                nonlocal printed
                if len(clean) > printed:
                    print(clean[printed:], end="", flush=True)
                    printed = len(clean)

            print(args.prompt, end="", flush=True)
            _, n_tok, elapsed = engine.generate_from_ids(
                ids, eff_new, bool(args.do_sample), args.temperature, args.top_p, args.top_k, args.repetition_penalty, _cb
            )
        else:
            _, n_tok, elapsed = engine.generate(
                [{"role": "user", "content": args.prompt}],
                max_length=args.max_length,
                max_new_tokens=args.max_new_tokens,
                do_sample=bool(args.do_sample),
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                repetition_penalty=args.repetition_penalty,
                stream=True,
            )
        print()
        if args.show_speed and n_tok > 0:
            print(f"[Speed] {n_tok} tokens | {elapsed:.2f}s | {n_tok / elapsed:.1f} tokens/s")
        return

    print(f"Scutie-v5 ONNX CLI ({os.path.basename(args.model)}, loaded in {load_s:.2f}s)")
    print("输入 /new 清空历史，/exit 退出\n")

    conversation: list[dict[str, str]] = []
    while True:
        try:
            raw = input("User: ")
        except (KeyboardInterrupt, EOFError):
            break
        cmd = raw.strip().lower()
        if cmd in ("/exit", "exit", "quit"):
            break
        if not raw.strip():
            continue
        if cmd == "/new":
            conversation = []
            print("已清空历史。\n")
            continue

        conversation.append({"role": "user", "content": raw})
        print("Scutie: ", end="", flush=True)
        resp, n_tok, elapsed = engine.generate(
            conversation,
            history_rounds=args.history_rounds,
            max_length=args.max_length,
            max_new_tokens=args.max_new_tokens,
            do_sample=bool(args.do_sample),
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            stream=True,
        )
        conversation.append({"role": "assistant", "content": resp})
        if args.show_speed and n_tok > 0:
            print(f"\n[{n_tok} tokens · {elapsed:.2f}s · {n_tok / elapsed:.1f} tokens/s]\n")
        else:
            print("\n")


if __name__ == "__main__":
    main()
