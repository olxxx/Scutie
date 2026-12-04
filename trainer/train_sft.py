import os
import sys
import json
import time
import signal
import shutil
import argparse
from datetime import datetime

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.model_scutie import ScutieConfig, ScutieForCausalLM
from dataset.lm_dataset import SFTDataset
from trainer.train_utils import (
    Logger,
    setup_seed,
    fmt_n,
    sync_device,
    lr_at,
    cfg_to_dict,
    build_optimizer,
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
    p = argparse.ArgumentParser(description="scutie-v7 SFT 指令微调")
    p.add_argument("--model_path", type=str, default=os.path.join(ROOT, "model"),
                   help="tokenizer 目录")
    p.add_argument("--data_path", type=str, default=os.path.join(ROOT, "dataset", "sft", "sft.jsonl"),
                   help="SFT 训练数据")
    p.add_argument("--val_path", type=str, default=os.path.join(ROOT, "dataset", "sft", "sft_val.jsonl"),
                   help="SFT 验证数据（留空则不评估）")
    p.add_argument("--val_path_extra", type=str, default="",
                   help="可选第二验证集（如 1024 阶段同时评估 sft_val_1024.jsonl）")
    p.add_argument("--pretrain_path", type=str,
                   default=os.path.join(ROOT, "weight", "scutie_pretrain_1024.pth"),
                   help="预训练纯权重（默认 Stage 2 的 1024 底座）")
    p.add_argument("--save_dir", type=str, default=os.path.join(ROOT, "weight"),
                   help="权重 / 快照目录")
    p.add_argument("--log_dir", type=str, default=os.path.join(ROOT, "log"),
                   help="日志目录")
    p.add_argument("--log_name", type=str, default="sft_log.txt",
                   help="日志文件名（默认 sft_log.txt）")
    p.add_argument("--prefix", type=str, default="scutie_sft", help="文件名前缀")
    p.add_argument("--seq_len", type=int, default=512, help="每条样本长度")
    p.add_argument("--epochs", type=int, default=2, help="训练轮数")
    p.add_argument("--batch_size", type=int, default=4, help="micro batch size（768d 8G 卡甜点）")
    p.add_argument("--accumulation_steps", type=int, default=16, help="梯度累积步数（4×16=64 条/步）")
    p.add_argument("--learning_rate", type=float, default=1e-4, help="峰值学习率")
    p.add_argument("--min_lr_ratio", type=float, default=0.1, help="cosine 最低比例")
    p.add_argument("--warmup_ratio", type=float, default=0.02, help="warmup 占总步数比例")
    p.add_argument("--warmup_steps", type=int, default=0, help=">0 时覆盖 warmup_ratio")
    p.add_argument("--weight_decay", type=float, default=0.01, help="只作用于 2D 参数")
    p.add_argument("--beta2", type=float, default=0.95, help="AdamW beta2")
    p.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    p.add_argument("--compile", action="store_true",
                   help="开启 torch.compile 加速（推荐云端 Linux GPU 开启）")
    p.add_argument("--log_interval", type=int, default=150,
                   help="日志间隔（优化器 step）")
    # v7 复用 v6 SFT（464,756 条 / 64 = 7,261 step/epoch，2 epoch 共 14,522 step）。
    # 908 ≈ 1/8 epoch，3632 = 908×4 ≈ 半个 epoch（7264 紧贴第 1 epoch 末），验证与快照点严格对齐。
    p.add_argument("--snapshot_interval", type=int, default=3632,
                   help="快照间隔（优化器 step，仅模型，0 关闭）")
    p.add_argument("--eval_interval", type=int, default=908,
                   help="验证间隔（优化器 step，0 只在 epoch 末尾评估）")
    p.add_argument("--eval_samples", type=int, default=0,
                   help="每次验证最多用多少条（0 = 全量）")
    p.add_argument("--max_steps", type=int, default=0,
                   help=">0 时只训练这么多步（smoke test，LR 调度按它退火）")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--device", type=str, default=None, help="cuda / cpu，默认自动")
    return p.parse_args()


class SFTDataPrefetcher:
    def __init__(self, ds, indices, batch_size, device, start_idx=0, end_idx=None):
        self.ds = ds
        self.indices = indices
        self.batch_size = batch_size
        self.device = device
        self.current_i = start_idx
        self.end_i = end_idx if end_idx is not None else len(indices) // batch_size
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self.next_input_ids = None
        self.next_labels = None
        self._preload()

    def _preload(self):
        if self.current_i >= self.end_i:
            self.next_input_ids = None
            self.next_labels = None
            return
        sub = self.indices[self.current_i * self.batch_size:(self.current_i + 1) * self.batch_size]
        if isinstance(sub, torch.Tensor):
            sub = sub.tolist()

        pairs = [self.ds[int(j)] for j in sub]
        cpu_x = torch.stack([p[0] for p in pairs]).pin_memory()
        cpu_y = torch.stack([p[1] for p in pairs]).pin_memory()

        if self.stream is not None:
            with torch.cuda.stream(self.stream):
                self.next_input_ids = cpu_x.to(self.device, non_blocking=True)
                self.next_labels = cpu_y.to(self.device, non_blocking=True)
        else:
            self.next_input_ids = cpu_x.to(self.device)
            self.next_labels = cpu_y.to(self.device)
        self.current_i += 1

    def next(self):
        if self.next_input_ids is None:
            return None, None
        if self.stream is not None:
            torch.cuda.current_stream().wait_stream(self.stream)
        input_ids = self.next_input_ids
        labels = self.next_labels
        self._preload()
        return input_ids, labels


@torch.no_grad()
def evaluate(model, ds, device, batch_size, max_samples=0):
    device = torch.device(device)
    was_training = model.training
    model.eval()
    limit = len(ds) if max_samples <= 0 else min(len(ds), max_samples)
    stats = {}
    t0 = time.time()
    i = 0
    while i < limit:
        idxs = list(range(i, min(i + batch_size, limit)))
        pairs = [ds[j] for j in idxs]
        input_ids = torch.stack([p[0] for p in pairs]).to(device)
        labels = torch.stack([p[1] for p in pairs]).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(device.type == "cuda")):
            logits = model(input_ids).logits

        logits = logits[:, :-1, :].float()
        targets = labels[:, 1:]
        flat = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(logits.size(0), -1)
        valid = (targets != -100).view(logits.size(0), -1)

        for b, j in enumerate(idxs):
            source = ds.samples[j].get("source", "unknown")
            item = stats.setdefault(source, [0.0, 0])
            item[0] += float(flat[b].sum())
            item[1] += int(valid[b].sum())
        i += batch_size

    if was_training:
        model.train()

    total_loss = sum(v[0] for v in stats.values())
    total_cnt = sum(v[1] for v in stats.values())
    return stats, total_loss, total_cnt, time.time() - t0


def log_eval(tag, stats, total_loss, total_cnt, cost):
    log(f"# eval {tag} | samples-tokens {total_cnt:,} | loss {total_loss / max(total_cnt, 1):.4f} "
        f"| {cost:.1f}s")
    for source in sorted(stats):
        s, c = stats[source]
        log(f"#   {source:<18} tokens {c:>9,} | loss {s / max(c, 1):.4f}")


def train(args):
    setup_seed(args.seed)
    device = torch.device(args.device)

    if args.batch_size <= 0 or args.accumulation_steps <= 0 or args.seq_len <= 0 or args.epochs <= 0:
        raise SystemExit("batch_size / accumulation_steps / seq_len / epochs 必须为正整数")
    if args.log_interval <= 0:
        raise SystemExit("--log_interval 必须 > 0")

    tok = AutoTokenizer.from_pretrained(args.model_path)
    ds = SFTDataset(args.data_path, tok, max_length=args.seq_len)
    val_ds = None
    if args.val_path and os.path.exists(args.val_path):
        val_ds = SFTDataset(args.val_path, tok, max_length=args.seq_len)
    val_ds_extra = None
    if args.val_path_extra and os.path.exists(args.val_path_extra):
        val_ds_extra = SFTDataset(args.val_path_extra, tok, max_length=args.seq_len)
    n_samples = len(ds)
    n_batches = n_samples // args.batch_size
    steps_per_epoch = n_batches // args.accumulation_steps
    n_micro_epoch = steps_per_epoch * args.accumulation_steps
    if steps_per_epoch <= 0:
        raise SystemExit(
            f"数据太少：n_samples={n_samples}, batch={args.batch_size}, accum={args.accumulation_steps}"
        )

    full_steps = steps_per_epoch * args.epochs
    total_steps = min(full_steps, args.max_steps) if args.max_steps > 0 else full_steps
    if total_steps <= 0:
        raise SystemExit("total_steps <= 0")

    if args.warmup_steps > 0:
        warmup_steps = args.warmup_steps
    else:
        warmup_steps = int(round(total_steps * args.warmup_ratio))
    warmup_steps = max(0, min(warmup_steps, total_steps))

    peak_lr = args.learning_rate
    min_lr_ratio = args.min_lr_ratio

    weight_path = os.path.join(args.save_dir, f"{args.prefix}.pth")
    config_path = os.path.join(args.save_dir, "scutie_config.json")

    cfg = ScutieConfig()
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = ScutieConfig(**json.load(f))
    cfg_dict = cfg_to_dict(cfg)

    model = ScutieForCausalLM(cfg).to(device).train()
    n_params = sum(p.numel() for p in model.parameters())
    opt = build_optimizer(model, args, peak_lr)

    if not os.path.exists(args.pretrain_path):
        raise SystemExit(f"找不到预训练权重：{args.pretrain_path}")
    state = torch.load(args.pretrain_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)
    train_model = torch.compile(model) if args.compile else model

    log("=" * 78)
    log(f"# scutie-v7 sft | {datetime.now():%Y-%m-%d %H:%M:%S}")
    log(f"# data         : {args.data_path}")
    log(f"# samples      : {n_samples:,} | seq_len {args.seq_len}")
    log(f"# arch         : {cfg.num_hidden_layers} layers | hidden {cfg.hidden_size} "
        f"| {cfg.num_attention_heads}Q/{cfg.num_key_value_heads}KV | inter {cfg.intermediate_size} "
        f"| compile {'on' if args.compile else 'off'}")
    log(f"# batch        : {args.batch_size} x accum {args.accumulation_steps} "
        f"= {args.batch_size * args.accumulation_steps} samples/step")
    log(f"# tokens/step  : {args.batch_size * args.accumulation_steps * args.seq_len:,}")
    log(f"# steps/epoch  : {steps_per_epoch:,} | epochs {args.epochs} | total_steps {total_steps:,}")
    log(f"# lr           : peak {peak_lr:.2e} | warmup {warmup_steps:,} steps | min_ratio {min_lr_ratio}")
    log(f"# eval         : "
        + (f"every {args.eval_interval} steps" if args.eval_interval > 0 else "epoch-end")
        + f" | samples {args.eval_samples or 'all'}")
    log(f"# log          : every {args.log_interval} steps | snapshot every {args.snapshot_interval}")
    log(f"# device       : {device} | dtype bfloat16 | params {n_params / 1e6:.2f}M")
    log(f"# pretrain     : {args.pretrain_path}")
    log("=" * 78)

    free = shutil.disk_usage(args.save_dir).free
    if free < 3 * 1024 ** 3:
        log(f"# 警告：{args.save_dir} 剩余空间 {free / 1024 ** 3:.1f} GB < 3 GB")

    t_start = time.time()
    last_log_time = t_start
    running_loss = 0.0
    running_count = 0
    last_loss = float("nan")
    last_lr = peak_lr

    epoch = 0
    micro_step = 0
    global_step = 0
    last_eval_step = -1

    try:
        for epoch in range(args.epochs):
            if STOP or global_step >= total_steps:
                break

            gen = torch.Generator().manual_seed(args.seed + epoch)
            perm = torch.randperm(n_samples, generator=gen)
            perm = perm[: n_micro_epoch * args.batch_size]
            prefetcher = SFTDataPrefetcher(
                ds, perm, args.batch_size, device,
                start_idx=0, end_idx=n_micro_epoch
            )

            i = 0
            while i < n_micro_epoch:
                if STOP and (i % args.accumulation_steps == 0):
                    break
                if global_step >= total_steps:
                    break

                input_ids, labels = prefetcher.next()
                if input_ids is None:
                    break

                lr = lr_at(global_step, total_steps, peak_lr, warmup_steps, min_lr_ratio)
                last_lr = lr
                for group in opt.param_groups:
                    group["lr"] = lr

                with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                        enabled=(device.type == "cuda")):
                    out = train_model(input_ids, labels=labels)
                    loss = out.loss

                if not torch.isfinite(loss):
                    log(f"!! loss 非有限值（global_step={global_step}, micro={i}）：{loss.item()}")
                    opt.zero_grad(set_to_none=True)
                    sync_device(device)
                    save_final(weight_path, config_path, model, cfg_dict)
                    raise SystemExit(1)

                (loss / args.accumulation_steps).backward()
                i += 1
                micro_step = i
                lv = loss.item()
                running_loss += lv
                running_count += 1
                last_loss = lv

                if i % args.accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    global_step += 1

                    if args.snapshot_interval > 0 and global_step % args.snapshot_interval == 0:
                        sync_device(device)
                        snap = os.path.join(args.save_dir,
                                            f"{args.prefix}_step{global_step:06d}.pth")
                        save_snapshot(snap, model)
                        log(f"# saved snapshot {snap}")

                    if global_step == 1 or global_step % args.log_interval == 0:
                        now = time.time()
                        avg = running_loss / max(running_count, 1)
                        log(
                            f"Step {global_step}/{total_steps}, loss: {avg:.4f}, "
                            f"lr: {lr:.2e}, {now - last_log_time:.0f}s/{fmt_n(args.log_interval)}, "
                            f"epoch: {global_step / steps_per_epoch:.2f}"
                        )
                        running_loss = 0.0
                        running_count = 0
                        last_log_time = now

                    if args.eval_interval > 0 and global_step % args.eval_interval == 0:
                        if val_ds is not None:
                            stats, tl, tc, cost = evaluate(
                                model, val_ds, device, args.batch_size, args.eval_samples
                            )
                            log_eval(f"@ step {global_step}", stats, tl, tc, cost)
                            last_eval_step = global_step
                        if val_ds_extra is not None:
                            stats2, tl2, tc2, cost2 = evaluate(
                                model, val_ds_extra, device, args.batch_size, args.eval_samples
                            )
                            log_eval(f"@ step {global_step} [extra]", stats2, tl2, tc2, cost2)
                            last_eval_step = global_step

                    if STOP:
                        break
                    if global_step >= total_steps:
                        break

            if STOP or global_step >= total_steps:
                break
    except KeyboardInterrupt:
        log("收到 KeyboardInterrupt（兜底路径），回退到最近窗口边界后保存")
        if micro_step % args.accumulation_steps != 0:
            micro_step -= micro_step % args.accumulation_steps
        opt.zero_grad(set_to_none=True)

    sync_device(device)
    if val_ds is not None and last_eval_step != global_step:
        stats, tl, tc, cost = evaluate(model, val_ds, device, args.batch_size, args.eval_samples)
        log_eval("final", stats, tl, tc, cost)
    if val_ds_extra is not None and last_eval_step != global_step:
        stats2, tl2, tc2, cost2 = evaluate(model, val_ds_extra, device, args.batch_size, args.eval_samples)
        log_eval("final [extra]", stats2, tl2, tc2, cost2)

    save_final(weight_path, config_path, model, cfg_dict)

    elapsed = time.time() - t_start
    trained_tokens = global_step * args.batch_size * args.accumulation_steps * args.seq_len

    log("=" * 78)
    log(f"# done | global_step {global_step:,}/{total_steps:,} | last_loss {last_loss:.4f} | lr {last_lr:.2e}")
    log(f"# tokens       : {trained_tokens:,}（{global_step:,} step × "
        f"{args.batch_size * args.accumulation_steps * args.seq_len:,} tokens）")
    log(f"# time         : {elapsed / 60:.1f} min | {elapsed / max(global_step, 1):.2f} s/step")
    log(f"# weight       : {weight_path}")
    log(f"# config       : {config_path}")
    log("=" * 78)


def main():
    args = parse_args()
    args.model_path = os.path.abspath(args.model_path)
    args.data_path = os.path.abspath(args.data_path)
    args.val_path = os.path.abspath(args.val_path) if args.val_path else ""
    args.val_path_extra = os.path.abspath(args.val_path_extra) if args.val_path_extra else ""
    args.pretrain_path = os.path.abspath(args.pretrain_path)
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
        log("# SFT Loss Log")

    signal.signal(signal.SIGINT, _on_sigint)
    try:
        train(args)
    finally:
        if LOGGER is not None:
            LOGGER.close()
            LOGGER = None


if __name__ == "__main__":
    main()
