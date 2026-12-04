# -*- coding: utf-8 -*-
"""scutie-v7 Stage 3B：1024 长对话混合 SFT 轻量启动器（复用 train_sft.py 主流程）。

用法：
  本地 8GB 卡一键运行：
    python train_sft_1024.py
  云端大卡（保持 64 条/步并开启 compile）：
    python train_sft_1024.py --batch_size 16 --accumulation_steps 4 --compile
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from trainer import train_sft


DEFAULTS = [
    "--pretrain_path", os.path.join(ROOT, "weight", "scutie_sft.pth"),
    "--data_path", os.path.join(ROOT, "dataset", "sft", "sft_1024_mix.jsonl"),
    "--val_path", os.path.join(ROOT, "dataset", "sft", "sft_val.jsonl"),
    "--val_path_extra", os.path.join(ROOT, "dataset", "sft", "sft_val_1024.jsonl"),
    "--seq_len", "1024",
    "--epochs", "1",
    "--batch_size", "2",
    "--accumulation_steps", "32",
    "--learning_rate", "3e-5",
    "--min_lr_ratio", "0.1",
    "--warmup_ratio", "0.05",
    "--log_interval", "50",
    "--eval_interval", "250",
    "--snapshot_interval", "500",
    "--prefix", "scutie_sft_1024",
    "--log_name", "sft_1024_log.txt",
]


def main():
    # 将预设默认参数插在用户显式 CLI 参数之前，argparse 后出现参数自动覆盖前者
    sys.argv = [sys.argv[0]] + DEFAULTS + sys.argv[1:]
    train_sft.main()


if __name__ == "__main__":
    main()
