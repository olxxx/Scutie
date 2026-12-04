# -*- coding: utf-8 -*-
"""scutie-v7 1024 上下文扩展继续预训练（单阶段独立脚本，复用 train_utils.py）。

特性：
  - 默认加载 512 阶段成品纯权重 weight/scutie_pretrain.pth，新建优化器从 Step 0 起训；
  - 完整继承云端友好特性：支持 --compile、跨平台 basename 校验、--resume 保持
    batch_size * accumulation_steps 恒定时自由调整 micro batch（如云端 --batch_size 16 --accumulation_steps 4 --compile）；
  - 与 512 预训练产物/日志天然隔离（scutie_pretrain_1024*.pth / pretrain_1024_log.txt）。
"""
import os
import sys
import json
import time
import signal
import shutil
import argparse
from datetime import datetime

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.model_scutie import ScutieConfig, ScutieForCausalLM
from dataset.lm_dataset import PackedPretrainDataset
from trainer.train_utils import (
    Logger,
    setup_seed,
    fmt_n,
    sync_device,
    lr_at,
    cfg_to_dict,
    build_optimizer,
    DataPrefetcher,
    save_resume,
    save_snapshot,
    save_final,
)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


STOP = False
LOGGER = None


def log(msg=""):
    if LOGGER is not None:
        LOGGER(msg)
    else:
        print(msg, flush=True)


def _on_sigint(signum, frame):
    global STOP
    if STOP:
        log("再次收到 Ctrl+C，强制退出（最后 checkpoint 不受影响）")
        os._exit(1)
    STOP = True
    log("收到 Ctrl+C：当前累积窗口跑完后保存并退出（再按一次强制退出）")


def parse_args():
    p = argparse.ArgumentParser(description="scutie-v7 1024 上下文扩展继续预训练（单阶段）")
    p.add_argument("--bin_path", type=str,
                   default=os.path.join(ROOT, "dataset", "packed", "train_ext1024.bin"),
                   help="1024 扩窗 uint16 token 流")
    p.add_argument("--init_weight", type=str,
                   default=os.path.join(ROOT, "weight", "scutie_pretrain.pth"),
                   help="初始纯权重（默认 512 成品 weight/scutie_pretrain.pth；--resume 时忽略）")
    p.add_argument("--save_dir", type=str, default=os.path.join(ROOT, "weight"),
                   help="权重 / resume / 快照目录")
    p.add_argument("--log_dir", type=str, default=os.path.join(ROOT, "log"),
                   help="日志目录")
    p.add_argument("--prefix", type=str, default="scutie_pretrain_1024", help="文件名前缀")
    p.add_argument("--log_name", type=str, default="pretrain_1024_log.txt", help="日志文件名")
    p.add_argument("--seq_len", type=int, default=1024, help="每条样本长度")
    p.add_argument("--batch_size", type=int, default=2,
                   help="micro batch size（本地 8G 卡默认 2；云端大卡可改 8/16/32 并对应调小 accum）")
    p.add_argument("--accumulation_steps", type=int, default=32,
                   help="梯度累积步数（2×32=64 条/步，65,536 tok/step）")
    p.add_argument("--learning_rate", type=float, default=1.2e-4, help="峰值学习率（1.00B 扩窗推荐 1.2e-4）")
    p.add_argument("--min_lr_ratio", type=float, default=0.1, help="cosine 最低比例（默认降到 1.2e-5）")
    p.add_argument("--warmup_ratio", type=float, default=0.02, help="warmup 占总步数比例（warmup_steps=0 时生效）")
    p.add_argument("--warmup_steps", type=int, default=200, help=">0 时覆盖 warmup_ratio（默认 200 步）")
    p.add_argument("--weight_decay", type=float, default=0.1, help="只作用于 2D 参数")
    p.add_argument("--beta2", type=float, default=0.95, help="AdamW beta2")
    p.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    p.add_argument("--compile", action="store_true",
                   help="开启 torch.compile 加速（推荐云端 Linux GPU 开启）")
    p.add_argument("--log_interval", type=int, default=100, help="日志间隔（优化器 step）")
    p.add_argument("--save_interval", type=int, default=500, help="resume 间隔（优化器 step）")
    p.add_argument("--snapshot_interval", type=int, default=3000,
                   help="快照间隔（优化器 step，仅模型，0 关闭；991M 约 15,126 步会在 3k/6k/9k/12k/15k 留档）")
    p.add_argument("--max_steps", type=int, default=0,
                   help=">0 时只训练这么多步（smoke test，LR 调度按它退火）")
    p.add_argument("--resume", action="store_true", help="从 1024 自身 resume 文件续训")
    p.add_argument("--seed", type=int, default=2026, help="随机种子")
    p.add_argument("--device", type=str, default=None, help="cuda / cpu，默认自动")
    return p.parse_args()


def train(args):
    setup_seed(args.seed)
    device = torch.device(args.device)

    if args.batch_size <= 0 or args.accumulation_steps <= 0 or args.seq_len <= 0:
        raise SystemExit("batch_size / accumulation_steps / seq_len 必须为正整数")
    if args.log_interval <= 0:
        raise SystemExit("--log_interval 必须 > 0")
    if not os.path.exists(args.bin_path):
        raise SystemExit(f"找不到数据文件：{args.bin_path}")

    size = os.path.getsize(args.bin_path)
    if size % 2 != 0:
        raise SystemExit(f"bin 文件字节数不是偶数：{args.bin_path} ({size})")
    n_tokens = size // 2
    n_blocks = n_tokens // args.seq_len
    n_batches = n_blocks // args.batch_size
    full_steps = n_batches // args.accumulation_steps
    if full_steps <= 0:
        raise SystemExit(
            f"数据太少：n_blocks={n_blocks}, batch={args.batch_size}, accum={args.accumulation_steps}"
        )
    n_micro_total = full_steps * args.accumulation_steps
    total_steps = min(full_steps, args.max_steps) if args.max_steps > 0 else full_steps

    if args.warmup_steps > 0:
        warmup_steps = args.warmup_steps
    else:
        warmup_steps = int(round(total_steps * args.warmup_ratio))
    warmup_steps = max(0, min(warmup_steps, total_steps))

    peak_lr = args.learning_rate
    min_lr_ratio = args.min_lr_ratio

    resume_path = os.path.join(args.save_dir, f"{args.prefix}_resume.pth")
    weight_path = os.path.join(args.save_dir, f"{args.prefix}.pth")
    config_path = os.path.join(args.save_dir, "scutie_config.json")

    ckpt = None
    old_bs, old_accum = 0, 0
    if args.resume:
        if not os.path.exists(resume_path):
            raise SystemExit(f"--resume 但找不到 {resume_path}；要从 init_weight 起训请去掉 --resume")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        if ckpt.get("format_version") != 1:
            raise SystemExit(f"不支持的 checkpoint 格式：{ckpt.get('format_version')}")
        old_args = ckpt.get("args", {})
        for key in ("seq_len", "seed"):
            if old_args.get(key) != getattr(args, key):
                raise SystemExit(f"恢复失败：{key} 不一致（存档={old_args.get(key)!r}, 当前={getattr(args, key)!r}）")
        old_bin = str(old_args.get("bin_path") or "").replace("\\", "/").rsplit("/", 1)[-1]
        new_bin = os.path.basename(args.bin_path)
        if old_bin != new_bin:
            raise SystemExit(f"恢复失败：bin_path 文件名不一致（存档={old_bin!r}, 当前={new_bin!r}）")
        old_bs = int(old_args.get("batch_size") or 0)
        old_accum = int(old_args.get("accumulation_steps") or 0)
        if old_bs <= 0 or old_accum <= 0 or old_bs * old_accum != args.batch_size * args.accumulation_steps:
            raise SystemExit(
                f"恢复失败：有效 batch 大小不一致（存档={old_bs}x{old_accum}, "
                f"当前={args.batch_size}x{args.accumulation_steps}）"
            )

    if ckpt is not None:
        cfg = ScutieConfig(**ckpt["config"])
    elif os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = ScutieConfig(**json.load(f))
    else:
        cfg = ScutieConfig()
    cfg_dict = cfg_to_dict(cfg)

    model = ScutieForCausalLM(cfg).to(device).train()
    n_params = sum(p.numel() for p in model.parameters())
    opt = build_optimizer(model, args, peak_lr)

    start_micro, global_step = 0, 0
    running_loss, running_count = 0.0, 0
    if ckpt is not None:
        model.load_state_dict(ckpt["model"], strict=True)
        opt.load_state_dict(ckpt["optimizer"])
        opt.zero_grad(set_to_none=True)
        old_micro = int(ckpt["micro_step"])
        if old_micro % old_accum != 0:
            raise SystemExit(f"checkpoint 损坏：micro_step={old_micro} 不是存档 accum={old_accum} 的整数倍")
        start_micro = (old_micro * old_bs) // args.batch_size
        global_step = int(ckpt["global_step"])
        running_loss = float(ckpt.get("running_loss", 0.0))
        running_count = int(ckpt.get("running_count", 0))
        if start_micro % args.accumulation_steps != 0:
            raise SystemExit(f"checkpoint 损坏：micro_step={start_micro} 不是 accum={args.accumulation_steps} 的整数倍")
        if start_micro > n_micro_total:
            raise SystemExit(f"checkpoint 损坏：micro_step={start_micro} 超出上限 {n_micro_total}")
        if global_step != start_micro // args.accumulation_steps:
            raise SystemExit(f"checkpoint 不一致：global_step={global_step}, start_micro={start_micro}")
    else:
        if not os.path.exists(args.init_weight):
            raise SystemExit(f"找不到初始权重：{args.init_weight}")
        state = torch.load(args.init_weight, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state, strict=True)

    train_model = torch.compile(model) if args.compile else model
    ds = PackedPretrainDataset(args.bin_path, seq_len=args.seq_len)

    log("=" * 78)
    log(f"# scutie-v7 pretrain-1024 (context extension) | {datetime.now():%Y-%m-%d %H:%M:%S}")
    log(f"# data         : {args.bin_path}")
    log(f"#   blocks {n_blocks:,} | tokens {n_tokens:,} | full_steps {full_steps:,}")
    log(f"# init_weight  : {args.init_weight if ckpt is None else '(resumed from ' + resume_path + ')'}")
    log(f"# arch         : {cfg.num_hidden_layers} layers | hidden {cfg.hidden_size} "
        f"| {cfg.num_attention_heads}Q/{cfg.num_key_value_heads}KV | inter {cfg.intermediate_size} "
        f"| compile {'on' if args.compile else 'off'}")
    log(f"# batch        : {args.batch_size} x accum {args.accumulation_steps} "
        f"= {args.batch_size * args.accumulation_steps} samples/step")
    log(f"# tokens/step  : {args.batch_size * args.accumulation_steps * args.seq_len:,}")
    log(f"# total_steps  : {total_steps:,}")
    log(f"# lr           : peak {peak_lr:.2e} | warmup {warmup_steps:,} steps | min_ratio {min_lr_ratio}")
    log(f"# save         : resume every {args.save_interval} | snapshot every {args.snapshot_interval}")
    log(f"# device       : {device} | dtype bfloat16 | params {n_params / 1e6:.2f}M")
    if ckpt is not None:
        log(f"# resumed      : step {global_step:,}/{total_steps:,}, micro {start_micro:,}/{n_micro_total:,}")
    log("=" * 78)

    free = shutil.disk_usage(args.save_dir).free
    if free < 3 * 1024 ** 3:
        log(f"# 警告：{args.save_dir} 剩余空间 {free / 1024 ** 3:.1f} GB < 3 GB")

    t_start = time.time()
    last_log_time = t_start
    last_loss = float("nan")
    last_lr = lr_at(global_step, total_steps, peak_lr, warmup_steps, min_lr_ratio)
    steps_at_start = global_step

    gen = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(n_blocks, generator=gen)[: n_micro_total * args.batch_size]
    prefetcher = DataPrefetcher(
        ds, perm, args.batch_size, args.seq_len, device,
        start_idx=start_micro, end_idx=n_micro_total,
    )

    micro_step = start_micro
    try:
        while micro_step < n_micro_total and global_step < total_steps:
            if STOP and (micro_step % args.accumulation_steps == 0):
                break
            input_ids, labels = prefetcher.next()
            if input_ids is None:
                break

            lr = lr_at(global_step, total_steps, peak_lr, warmup_steps, min_lr_ratio)
            last_lr = lr
            for group in opt.param_groups:
                group["lr"] = lr

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = train_model(input_ids, labels=labels)
                loss = out.loss

            if not torch.isfinite(loss):
                log(f"!! loss 非有限值（global_step={global_step}, micro={micro_step}）：{loss.item()}")
                opt.zero_grad(set_to_none=True)
                sync_device(device)
                save_resume(
                    resume_path, model, opt, 0,
                    micro_step - (micro_step % args.accumulation_steps),
                    global_step, total_steps, args, cfg_dict,
                    running_loss=running_loss, running_count=running_count,
                )
                raise SystemExit(1)

            (loss / args.accumulation_steps).backward()
            micro_step += 1
            lv = loss.item()
            running_loss += lv
            running_count += 1
            last_loss = lv

            if micro_step % args.accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

                if args.snapshot_interval > 0 and global_step % args.snapshot_interval == 0:
                    sync_device(device)
                    snap = os.path.join(args.save_dir, f"{args.prefix}_step{global_step:06d}.pth")
                    save_snapshot(snap, model)
                    log(f"# saved snapshot {snap}")

                if global_step == 1 or global_step % args.log_interval == 0:
                    now = time.time()
                    avg = running_loss / max(running_count, 1)
                    log(
                        f"Step {global_step}/{total_steps}, loss: {avg:.4f}, "
                        f"lr: {lr:.2e}, {now - last_log_time:.0f}s/{fmt_n(args.log_interval)}, "
                        f"ext1024: {global_step / total_steps * 100:.1f}%"
                    )
                    running_loss = 0.0
                    running_count = 0
                    last_log_time = now

                if args.save_interval > 0 and global_step % args.save_interval == 0:
                    sync_device(device)
                    save_resume(
                        resume_path, model, opt, 0, micro_step,
                        global_step, total_steps, args, cfg_dict,
                        running_loss=running_loss, running_count=running_count,
                    )
                    log(f"# saved resume @ step {global_step:,}")

                if STOP or global_step >= total_steps:
                    break
    except KeyboardInterrupt:
        log("收到 KeyboardInterrupt（兜底路径），回退到最近累积窗口边界后保存")
        if micro_step % args.accumulation_steps != 0:
            micro_step -= micro_step % args.accumulation_steps
        opt.zero_grad(set_to_none=True)

    sync_device(device)
    save_resume(
        resume_path, model, opt, 0, micro_step,
        global_step, total_steps, args, cfg_dict,
        running_loss=running_loss, running_count=running_count,
    )
    save_final(weight_path, config_path, model, cfg_dict)

    elapsed = time.time() - t_start
    session_steps = global_step - steps_at_start
    trained_tokens = global_step * args.batch_size * args.accumulation_steps * args.seq_len
    log("=" * 78)
    log(f"# done | global_step {global_step:,}/{total_steps:,} | last_loss {last_loss:.4f} | lr {last_lr:.2e}")
    log(f"# tokens       : {trained_tokens:,} ({trained_tokens / 1e6:.2f}M)")
    log(f"# time         : {elapsed / 60:.1f} min | {elapsed / max(session_steps, 1):.2f} s/step")
    log(f"# weight       : {weight_path}")
    log(f"# resume       : {resume_path}")
    log("=" * 78)


def main():
    args = parse_args()
    args.bin_path = os.path.abspath(args.bin_path)
    args.init_weight = os.path.abspath(args.init_weight)
    args.save_dir = os.path.abspath(args.save_dir)
    args.log_dir = os.path.abspath(args.log_dir)
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    global LOGGER
    log_path = os.path.join(args.log_dir, args.log_name)
    new_file = (not os.path.exists(log_path)) or os.path.getsize(log_path) == 0
    LOGGER = Logger(log_path)
    if new_file:
        log("# Pretrain 1024 Extension Loss Log")

    signal.signal(signal.SIGINT, _on_sigint)
    try:
        train(args)
    finally:
        if LOGGER is not None:
            LOGGER.close()
            LOGGER = None


if __name__ == "__main__":
    main()
