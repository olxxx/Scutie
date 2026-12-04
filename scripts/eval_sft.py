import os
import sys
import json
import time
import argparse
import torch
from transformers import AutoTokenizer, TextStreamer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.model_scutie import ScutieConfig, ScutieForCausalLM

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def parse_args():
    parser = argparse.ArgumentParser(description="Scutie SFT 对话效果测试")
    parser.add_argument("--model_path", type=str, default=os.path.join(ROOT, "model"),
                        help="tokenizer 目录（默认: model/）")
    parser.add_argument("--weight", type=str, default=os.path.join(ROOT, "weight", "scutie_sft_1024.pth"),
                        help="SFT 权重路径（默认: weight/scutie_sft_1024.pth）")
    parser.add_argument("--config", type=str, default=os.path.join(ROOT, "model", "scutie_config.json"),
                        help="模型结构配置文件（默认: model/scutie_config.json）")
    parser.add_argument("--device", type=str, default=None,
                        help="运行设备（cuda/cpu，默认自动检测）")
    parser.add_argument("--max_new_tokens", type=int, default=512,
                        help="最大输出长度（默认 512）")
    parser.add_argument("--max_length", type=int, default=1024,
                        help="最大上下文长度（用于截断对话输入，默认 1024）")
    parser.add_argument("--history_rounds", type=int, default=0,
                        help="携带历史对话轮数（每轮含 1 问 1 答，0 表示仅单轮对话，默认 0）")
    parser.add_argument("--do_sample", type=int, default=1, choices=[0, 1],
                        help="是否采样解码（0=贪心，1=采样，默认 1）")
    parser.add_argument("--temperature", type=float, default=0.6,
                        help="采样温度（默认 0.6）")
    parser.add_argument("--top_p", type=float, default=0.85,
                        help="nucleus 采样阈值（默认 0.85）")
    parser.add_argument("--top_k", type=int, default=30,
                        help="top-k 采样数量（默认 30）")
    parser.add_argument("--repetition_penalty", type=float, default=1.05,
                        help="重复惩罚（默认 1.05）")
    parser.add_argument("--show_speed", action="store_true",
                        help="显示解码速度 tokens/s")
    return parser.parse_args()


def load_model(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"找不到词表目录：{args.model_path}")
    tok = AutoTokenizer.from_pretrained(args.model_path)

    if args.config and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg_dict = json.load(f)
        config = ScutieConfig(**cfg_dict)
        print(
            f"[Config] 成功从 {args.config} 加载模型结构配置 "
            f"(hidden_size={config.hidden_size}, layers={config.num_hidden_layers}, "
            f"{config.num_attention_heads}Q/{config.num_key_value_heads}KV, inter={config.intermediate_size})",
            flush=True,
        )
    else:
        config = ScutieConfig()
        print("[Config] 未找到配置文件，使用 ScutieConfig 默认参数 (139.30M / 18L / 768d)", flush=True)

    if not os.path.exists(args.weight):
        raise FileNotFoundError(
            f"找不到 SFT 权重：{args.weight}\n"
            f"提示：SFT 训练完成后会自动生成该文件；如需指定其它权重请使用 --weight 参数。"
        )

    model = ScutieForCausalLM(config).to(device)
    state_dict = torch.load(args.weight, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print(f"[Model] 权重加载成功：{args.weight} -> {device} (纯权重模式，eval 就绪)", flush=True)
    return model, tok, device


def main():
    args = parse_args()
    model, tok, device = load_model(args)
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)

    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id

    print("=" * 68)
    print("  scutie-v7 SFT 对话效果测试终端")
    print(f"  [Decoding] do_sample={bool(args.do_sample)}, temperature={args.temperature}, "
          f"top_p={args.top_p}, top_k={args.top_k}, "
          f"repetition_penalty={args.repetition_penalty}, "
          f"max_new_tokens={args.max_new_tokens}, max_length={args.max_length}, "
          f"history_rounds={args.history_rounds}", flush=True)
    print("  输入 /exit 退出, /new 开启新对话(清空历史)")
    print("=" * 68, "\n")

    conversation = []
    while True:
        try:
            raw = input(">> ")
        except (KeyboardInterrupt, EOFError):
            print("\n检测到退出信号，测试结束。")
            break

        cmd = raw.strip().lower()
        if cmd in ("/exit", "exit", "quit"):
            break
        if not raw.strip():
            continue
        if cmd == "/new":
            conversation = []
            print("已开启新对话,历史已清空", flush=True)
            continue

        conversation = conversation[-(args.history_rounds * 2):] if args.history_rounds > 0 else []
        conversation.append({"role": "user", "content": raw})
        prompt = tok.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        input_ids = tok(prompt, add_special_tokens=False,
                        truncation=True, max_length=args.max_length).input_ids
        input_ids = torch.tensor([input_ids]).to(device)

        print(">> ", end="", flush=True)
        st = time.time()
        generated_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=args.max_new_tokens,
            do_sample=bool(args.do_sample),
            temperature=args.temperature,
            top_p=args.top_p if args.do_sample else None,
            top_k=args.top_k if args.do_sample else None,
            repetition_penalty=args.repetition_penalty,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            streamer=streamer,
        )
        response = tok.decode(generated_ids[0][len(input_ids[0]):], skip_special_tokens=True)
        conversation.append({"role": "assistant", "content": response})
        gen_tokens = len(generated_ids[0]) - len(input_ids[0])
        if args.show_speed and gen_tokens > 0:
            print(f"\n[Speed]: {gen_tokens / (time.time() - st):.2f} tokens/s\n", flush=True)
        else:
            print("\n", flush=True)


if __name__ == "__main__":
    main()
