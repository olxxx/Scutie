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

PHASE_NAMES = ("main", "anneal")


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
    p = argparse.ArgumentParser(description="scutie-v7 预训练（固定单遍：main -> anneal 两阶段）")
    p.add_argument("--main_bin", type=str,
                   default=os.path.join(ROOT, "dataset", "packed", "train_main.bin"),
                   help="主预训练 uint16 token 流")
    p.add_argument("--anneal_bin", type=str,
                   default=os.path.join(ROOT, "dataset", "packed", "train_anneal.bin"),
                   help="退火 uint16 token 流（固定接在 main 之后）")
    p.add_argument("--save_dir", type=str, default=os.path.join(ROOT, "weight"),
                   help="权重 / resume / 快照目录")
    p.add_argument("--log_dir", type=str, default=os.path.join(ROOT, "log"),
                   help="日志目录")
    p.add_argument("--prefix", type=str, default="scutie_pretrain", help="文件名前缀")
    p.add_argument("--seq_len", type=int, default=512, help="每条样本长度")
    p.add_argument("--batch_size", type=int, default=4, help="micro batch size（768d 8G 卡避开 WDDM 换页甜点）")
    p.add_argument("--accumulation_steps", type=int, default=32, help="梯度累积步数（4×32=128 条/步，65,536 tok/step）")
    p.add_argument("--learning_rate", type=float, default=5e-4, help="峰值学习率")
    p.add_argument("--min_lr_ratio", type=float, default=0.1, help="cosine 最低比例")
    p.add_argument("--warmup_ratio", type=float, default=0.02, help="warmup 占总步数比例")
    p.add_argument("--warmup_steps", type=int, default=0, help=">0 时覆盖 warmup_ratio")
    p.add_argument("--weight_decay", type=float, default=0.1, help="只作用于 2D 参数")
    p.add_argument("--beta2", type=float, default=0.95, help="AdamW beta2")
    p.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    p.add_argument("--compile", action="store_true",
                   help="开启 torch.compile 加速（默认关闭；推荐云端 Linux GPU 开启）")
    p.add_argument("--log_interval", type=int, default=100,
                   help="日志间隔（优化器 step，约 6 分钟，整除 save/snapshot）")
    p.add_argument("--save_interval", type=int, default=1000, help="resume 间隔（优化器 step，约 1 小时）")
    p.add_argument("--snapshot_interval", type=int, default=5000,
                   help="快照间隔（优化器 step，仅模型；main 结束另存 {prefix}_main_done.pth）")
    p.add_argument("--max_steps", type=int, default=0,
                   help=">0 时只训练这么多步（smoke test，LR 调度按它退火，可能进不了退火段）")
    p.add_argument("--resume", action="store_true", help="从 resume 文件续训")
    p.add_argument("--seed", type=int, default=42, help="随机种子（阶段 p 的乱序用 seed+p）")
    p.add_argument("--device", type=str, default=None, help="cuda / cpu，默认自动")
    return p.parse_args()


def train(args):
    setup_seed(args.seed)
    device = torch.device(args.device)

    if args.batch_size <= 0 or args.accumulation_steps <= 0 or args.seq_len <= 0:
        raise SystemExit("batch_size / accumulation_steps / seq_len 必须为正整数")
    if args.log_interval <= 0:
        raise SystemExit("--log_interval 必须 > 0")

    # ---------- 两阶段数据统计 ----------
    phases = []
    for name, path in zip(PHASE_NAMES, (args.main_bin, args.anneal_bin)):
        if not os.path.exists(path):
            raise SystemExit(f"找不到数据文件：{path}")
        size = os.path.getsize(path)
        if size % 2 != 0:
            raise SystemExit(f"bin 文件字节数不是偶数：{path} ({size})")
        n_tokens = size // 2
        n_blocks = n_tokens // args.seq_len
        n_batches = n_blocks // args.batch_size
        steps = n_batches // args.accumulation_steps
        if steps <= 0:
            raise SystemExit(
                f"数据太少：{name} n_blocks={n_blocks}, batch={args.batch_size}, accum={args.accumulation_steps}"
            )
        phases.append({
            "name": name, "path": path, "n_tokens": n_tokens, "n_blocks": n_blocks,
            "steps": steps, "n_micro": steps * args.accumulation_steps,
        })
    main_steps = phases[0]["steps"]
    full_steps = phases[0]["steps"] + phases[1]["steps"]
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

    resume_path = os.path.join(args.save_dir, f"{args.prefix}_resume.pth")
    weight_path = os.path.join(args.save_dir, f"{args.prefix}.pth")
    config_path = os.path.join(args.save_dir, "scutie_config.json")
    boundary_snap = os.path.join(args.save_dir, f"{args.prefix}_main_done.pth")

    # ---------- 读 checkpoint（先读，才能用存档 config 建模型）----------
    ckpt = None
    if args.resume:
        if not os.path.exists(resume_path):
            raise SystemExit(f"--resume 但找不到 {resume_path}；要从头训练请去掉 --resume")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        if ckpt.get("format_version") != 1:
            raise SystemExit(f"不支持的 checkpoint 格式：{ckpt.get('format_version')}")

        old_args = ckpt.get("args", {})
        for key in ("seq_len", "seed"):
            old = old_args.get(key)
            new = getattr(args, key)
            if old != new:
                raise SystemExit(
                    f"恢复失败：{key} 不一致（存档={old!r}, 当前={new!r}）。\n"
                    f"请保持这些参数一致，或去掉 --resume 重新开始。"
                )
        for key in ("main_bin", "anneal_bin"):
            old = str(old_args.get(key) or "").replace("\\", "/").rsplit("/", 1)[-1]
            new = os.path.basename(getattr(args, key))
            if old != new:
                raise SystemExit(
                    f"恢复失败：{key} 文件名不一致（存档={old!r}, 当前={new!r}）。\n"
                    f"请确认数据文件一致，或去掉 --resume 重新开始。"
                )
        old_bs = int(old_args.get("batch_size") or 0)
        old_accum = int(old_args.get("accumulation_steps") or 0)
        if old_bs <= 0 or old_accum <= 0 or old_bs * old_accum != args.batch_size * args.accumulation_steps:
            raise SystemExit(
                f"恢复失败：有效 batch 大小不一致（存档={old_bs}x{old_accum}, "
                f"当前={args.batch_size}x{args.accumulation_steps}）。\n"
                f"请保持 batch_size * accumulation_steps 一致，或去掉 --resume 重新开始。"
            )

    # ---------- 模型 ----------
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

    # ---------- 恢复状态（epoch 字段复用为阶段号：0=main, 1=anneal）----------
    start_phase, start_micro, global_step = 0, 0, 0
    running_loss, running_count = 0.0, 0
    if ckpt is not None:
        model.load_state_dict(ckpt["model"], strict=True)
        opt.load_state_dict(ckpt["optimizer"])
        opt.zero_grad(set_to_none=True)
        start_phase = int(ckpt["epoch"])
        old_micro = int(ckpt["micro_step"])
        if old_micro % old_accum != 0:
            raise SystemExit(
                f"checkpoint 损坏：micro_step={old_micro} 不是存档 accum={old_accum} 的整数倍"
            )
        start_micro = (old_micro * old_bs) // args.batch_size
        global_step = int(ckpt["global_step"])
        running_loss = float(ckpt.get("running_loss", 0.0))
        running_count = int(ckpt.get("running_count", 0))

        if start_phase not in (0, 1):
            raise SystemExit(f"checkpoint 损坏：阶段号={start_phase}（应为 0=main / 1=anneal）")
        if start_micro % args.accumulation_steps != 0:
            raise SystemExit(
                f"checkpoint 损坏：micro_step={start_micro} 不是 accum={args.accumulation_steps} 的整数倍"
            )
        if start_micro > phases[start_phase]["n_micro"]:
            raise SystemExit(
                f"checkpoint 损坏：micro_step={start_micro} 超出 {PHASE_NAMES[start_phase]} 阶段上限 "
                f"{phases[start_phase]['n_micro']}"
            )
        expect_global = (main_steps if start_phase == 1 else 0) + start_micro // args.accumulation_steps
        if global_step != expect_global:
            raise SystemExit(
                f"checkpoint 不一致：global_step={global_step}, "
                f"但 phase={PHASE_NAMES[start_phase]} / micro_step={start_micro} 推出 {expect_global}"
            )
        if int(ckpt.get("total_steps", total_steps)) != total_steps:
            log(f"# 警告：存档 total_steps={ckpt.get('total_steps')}，当前={total_steps}，"
                f"LR 调度按当前值重算")

    train_model = torch.compile(model) if args.compile else model
    datasets = [PackedPretrainDataset(p["path"], seq_len=args.seq_len) for p in phases]

    # ---------- 启动信息 ----------
    log("=" * 78)
    log(f"# scutie-v7 pretrain (single pass: main -> anneal) | {datetime.now():%Y-%m-%d %H:%M:%S}")
    for p in phases:
        log(f"# {p['name']:<6}      : {p['path']}")
        log(f"#   blocks {p['n_blocks']:,} | tokens {p['n_tokens']:,} | steps {p['steps']:,}")
    log(f"# arch         : {cfg.num_hidden_layers} layers | hidden {cfg.hidden_size} "
        f"| {cfg.num_attention_heads}Q/{cfg.num_key_value_heads}KV | inter {cfg.intermediate_size} "
        f"| compile {'on' if args.compile else 'off'}")
    log(f"# batch        : {args.batch_size} x accum {args.accumulation_steps} "
        f"= {args.batch_size * args.accumulation_steps} samples/step")
    log(f"# tokens/step  : {args.batch_size * args.accumulation_steps * args.seq_len:,}")
    log(f"# total_steps  : {total_steps:,} (main {main_steps:,} + anneal {phases[1]['steps']:,})")
    log(f"# anneal start : step {main_steps:,} | boundary snapshot -> {boundary_snap}")
    if total_steps <= main_steps:
        log(f"# 注意：total_steps <= main 步数，本次不会进入退火段（smoke test 预期行为）")
    log(f"# lr           : peak {peak_lr:.2e} | warmup {warmup_steps:,} steps | min_ratio {min_lr_ratio}")
    log(f"# save         : resume every {args.save_interval} | snapshot every {args.snapshot_interval}")
    log(f"# log          : every {args.log_interval} steps")
    log(f"# device       : {device} | dtype bfloat16 | params {n_params / 1e6:.2f}M")
    if ckpt is not None:
        log(f"# resume       : phase {PHASE_NAMES[start_phase]} | micro_step {start_micro:,} "
            f"| global_step {global_step:,}")
    log("=" * 78)

    free = shutil.disk_usage(args.save_dir).free
    if free < 3 * 1024 ** 3:
        log(f"# 警告：{args.save_dir} 剩余空间 {free / 1024 ** 3:.1f} GB < 3 GB")

    # ---------- 训练循环 ----------
    t_start = time.time()
    last_log_time = t_start
    window_loss = 0.0
    last_loss = float("nan")
    last_lr = peak_lr

    phase = start_phase
    micro = start_micro

    def enter_anneal():
        """main 自然结束：写阶段 1 起点的 resume + 纯权重边界快照。"""
        sync_device(device)
        save_resume(resume_path, model, opt, 1, 0, global_step, total_steps,
                    args, cfg_dict, running_loss, running_count)
        save_snapshot(boundary_snap, model)
        log(f"# phase main done @ step {global_step:,} | boundary snapshot saved: {boundary_snap}")
        log(f"# entering anneal | lr {lr_at(global_step, total_steps, peak_lr, warmup_steps, min_lr_ratio):.2e}")

    try:
        while phase < 2 and not STOP and global_step < total_steps:
            info = phases[phase]
            if micro >= info["n_micro"]:
                if phase == 0:
                    enter_anneal()
                phase += 1
                micro = 0
                continue

            gen = torch.Generator().manual_seed(args.seed + phase)
            perm = torch.randperm(info["n_blocks"], generator=gen)
            perm = perm[: info["n_micro"] * args.batch_size]
            prefetcher = DataPrefetcher(
                datasets[phase], perm, args.batch_size, args.seq_len, device,
                start_idx=micro, end_idx=info["n_micro"]
            )

            i = micro
            window_loss = 0.0
            while i < info["n_micro"]:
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
                    log(f"!! loss 非有限值（global_step={global_step}, phase={info['name']}, micro={i}）：{loss.item()}")
                    if i % args.accumulation_steps != 0:
                        i -= i % args.accumulation_steps
                    micro = i
                    window_loss = 0.0
                    opt.zero_grad(set_to_none=True)
                    sync_device(device)
                    save_resume(resume_path, model, opt, phase, micro,
                                global_step, total_steps, args, cfg_dict,
                                running_loss, running_count)
                    save_final(weight_path, config_path, model, cfg_dict)
                    raise SystemExit(1)

                (loss / args.accumulation_steps).backward()
                i += 1
                micro = i
                lv = loss.item()
                window_loss += lv
                last_loss = lv

                if i % args.accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    global_step += 1
                    running_loss += window_loss / args.accumulation_steps
                    running_count += 1
                    window_loss = 0.0

                    if global_step == 1 or global_step % args.log_interval == 0:
                        now = time.time()
                        avg = running_loss / max(running_count, 1)
                        phase_prog = (micro // args.accumulation_steps) / info["steps"]
                        log(
                            f"Step {global_step}/{total_steps}, loss: {avg:.4f}, "
                            f"lr: {lr:.2e}, {now - last_log_time:.0f}s/{fmt_n(args.log_interval)}, "
                            f"phase: {info['name']} {phase_prog:.1%}"
                        )
                        running_loss = 0.0
                        running_count = 0
                        last_log_time = now

                    if args.save_interval > 0 and global_step % args.save_interval == 0:
                        sync_device(device)
                        save_resume(resume_path, model, opt, phase, micro,
                                    global_step, total_steps, args, cfg_dict,
                                    running_loss, running_count)
                        log(f"# saved resume @ step {global_step} (phase {info['name']})")

                    if args.snapshot_interval > 0 and global_step % args.snapshot_interval == 0:
                        sync_device(device)
                        snap = os.path.join(args.save_dir,
                                            f"{args.prefix}_step{global_step:06d}.pth")
                        save_snapshot(snap, model)
                        log(f"# saved snapshot {snap}")

                    if STOP:
                        break
                    if global_step >= total_steps:
                        break

            if STOP or global_step >= total_steps:
                break

            if phase == 0:
                enter_anneal()
                phase, micro = 1, 0
            else:
                phase = 2
                break
    except KeyboardInterrupt:
        log("收到 KeyboardInterrupt（兜底路径），回退到最近窗口边界后保存")
        if micro % args.accumulation_steps != 0:
            micro -= micro % args.accumulation_steps
        opt.zero_grad(set_to_none=True)

    # ---------- 收尾：resume + 最终权重 + config ----------
    sync_device(device)
    save_phase = min(phase, 1)
    save_resume(resume_path, model, opt, save_phase, micro,
                global_step, total_steps, args, cfg_dict,
                running_loss, running_count)
    save_final(weight_path, config_path, model, cfg_dict)

    log("=" * 78)
    log(f"# done | global_step {global_step:,}/{total_steps:,} | last_loss {last_loss:.4f} | lr {last_lr:.2e}")
    log(f"# resume : {resume_path}")
    log(f"# weight : {weight_path}")
    log(f"# config : {config_path}")
    log(f"# 续训   : python train_pretrain.py --resume")
    log("=" * 78)


def main():
    args = parse_args()
    args.main_bin = os.path.abspath(args.main_bin)
    args.anneal_bin = os.path.abspath(args.anneal_bin)
    args.save_dir = os.path.abspath(args.save_dir)
    args.log_dir = os.path.abspath(args.log_dir)
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    global LOGGER
    log_path = os.path.join(args.log_dir, "pretrain_log.txt")
    new_file = (not os.path.exists(log_path)) or os.path.getsize(log_path) == 0
    LOGGER = Logger(log_path)
    if new_file:
        log("# Pretrain Loss Log")

    signal.signal(signal.SIGINT, _on_sigint)
    try:
        train(args)
    finally:
        if LOGGER is not None:
            LOGGER.close()
            LOGGER = None


if __name__ == "__main__":
    main()
