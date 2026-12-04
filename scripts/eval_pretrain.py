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
    parser = argparse.ArgumentParser(description="Scutie 预训练模型交互式效果测试")
    parser.add_argument("--model_path", type=str, default=os.path.join(ROOT, "model"),
                        help="tokenizer 目录（默认: model/）")
    parser.add_argument("--weight", type=str, default=os.path.join(ROOT, "weight", "scutie_pretrain_1024.pth"),
                        help="预训练纯权重路径（默认: weight/scutie_pretrain_1024.pth）")
    parser.add_argument("--config", type=str, default=os.path.join(ROOT, "model", "scutie_config.json"),
                        help="模型结构配置文件（默认: model/scutie_config.json）")
    parser.add_argument("--device", type=str, default=None,
                        help="运行设备（cuda/cpu，默认自动检测）")
    parser.add_argument("--max_length", type=int, default=1024,
                        help="最大总上下文长度（默认 1024 tokens）")
    parser.add_argument("--max_new_tokens", type=int, default=512,
                        help="单次续写最大生成长度（默认 512）")
    parser.add_argument("--do_sample", type=int, default=1, choices=[0, 1],
                        help="是否采样解码 (0=贪心搜索, 1=Top-p/Top-k采样，默认 1)")
    parser.add_argument("--temperature", type=float, default=0.85,
                        help="采样温度（默认 0.85）")
    parser.add_argument("--top_p", type=float, default=0.9,
                        help="Nucleus 采样阈值（默认 0.9）")
    parser.add_argument("--top_k", type=int, default=50,
                        help="Top-K 采样数量（默认 50）")
    parser.add_argument("--repetition_penalty", type=float, default=1.05,
                        help="重复惩罚系数（默认 1.05，防复读）")
    parser.add_argument("--show_speed", action="store_true", default=True,
                        help="显示生成速度 tokens/s")
    return parser.parse_args()


def load_model(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"找不到词表目录：{args.model_path}")
    tok = AutoTokenizer.from_pretrained(args.model_path)
    print(f"[Tokenizer] 词表加载成功：vocab_size={tok.vocab_size}, pad={tok.pad_token_id}", flush=True)

    if args.config and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg_dict = json.load(f)
        config = ScutieConfig(**cfg_dict)
        print(
            f"[Config] 成功从 {args.config} 加载配置 "
            f"(hidden_size={config.hidden_size}, layers={config.num_hidden_layers}, "
            f"{config.num_attention_heads}Q/{config.num_key_value_heads}KV, inter={config.intermediate_size})",
            flush=True,
        )
    else:
        config = ScutieConfig()
        print("[Config] 未找到配置文件，使用 ScutieConfig 默认参数 (139.30M / 18L / 768d)", flush=True)

    if not os.path.exists(args.weight):
        raise FileNotFoundError(
            f"找不到预训练权重：{args.weight}\n"
            f"提示：全量训练完成后会自动生成该文件；如需指定其它权重请使用 --weight 参数。"
        )

    model = ScutieForCausalLM(config).to(device)
    state_dict = torch.load(args.weight, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print(f"[Model] 权重加载成功：{args.weight} -> {device} (纯权重模式，eval 就绪)\n", flush=True)

    return model, tok, device


def main():
    args = parse_args()
    model, tok, device = load_model(args)
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)

    bos_id = 1
    eos_id = 2

    print("=" * 68)
    print("  scutie-v7 预训练模型交互式续写测试终端")
    print(f"  停止条件: 命中 <|im_end|> (id=2) 或总长达 {args.max_length} tokens")
    print(f"  采样参数: do_sample={bool(args.do_sample)}, temp={args.temperature}, "
          f"top_p={args.top_p}, top_k={args.top_k}, rep_penalty={args.repetition_penalty}")
    print("  退出方式: 输入 exit 或 quit 并按回车")
    print("=" * 68, "\n")

    while True:
        try:
            raw = input("请输入提示词 (Prompt): ")
        except (KeyboardInterrupt, EOFError):
            print("\n检测到退出信号，测试结束。")
            break

        if raw.strip().lower() in ("exit", "quit"):
            print("退出测试。")
            break
        if not raw.strip():
            continue

        input_token_ids = [bos_id] + tok.encode(raw, add_special_tokens=False)

        prompt_len = len(input_token_ids)
        if prompt_len >= args.max_length:
            print(f"[提示] 输入过长 ({prompt_len} tokens)，已截断至末尾 {args.max_length - 1} tokens")
            input_token_ids = input_token_ids[-(args.max_length - 1):]
            prompt_len = len(input_token_ids)

        max_gen = min(args.max_new_tokens, args.max_length - prompt_len)
        input_tensor = torch.tensor([input_token_ids], device=device)

        print("\n[模型续写]: ", end="", flush=True)
        st = time.time()

        generated_ids = model.generate(
            input_ids=input_tensor,
            max_new_tokens=max_gen,
            do_sample=bool(args.do_sample),
            temperature=args.temperature,
            top_p=args.top_p if args.do_sample else None,
            top_k=args.top_k if args.do_sample else None,
            repetition_penalty=args.repetition_penalty,
            eos_token_id=eos_id,
            pad_token_id=0,
            streamer=streamer,
        )

        cost = time.time() - st
        gen_tokens = len(generated_ids[0]) - prompt_len

        if args.show_speed and gen_tokens > 0:
            speed = gen_tokens / max(cost, 1e-4)
            print(f"\n\n[统计]: 生成 {gen_tokens} tokens | 耗时 {cost:.2f}s | 速度 {speed:.2f} tokens/s\n")
        else:
            print("\n")


if __name__ == "__main__":
    main()
