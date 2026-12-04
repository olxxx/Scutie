"""Plot training and validation loss curves for scutie-v7 (all 4 stages) in a minimalist style."""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

STEP_RE = re.compile(
    r"^Step\s+(\d+)/(\d+),\s+loss:\s+([0-9.eE+-]+),\s+lr:\s+([0-9.eE+-]+)(?:,\s+.*?phase:\s+(main|anneal))?"
)
ANNEAL_START_RE = re.compile(r"#\s*anneal start\s*:\s*step\s+([0-9,]+)")
STEPS_PER_EPOCH_RE = re.compile(r"#\s*steps/epoch\s*:\s*([0-9,]+)")
EVAL_RE = re.compile(r"#\s*eval @ step (\d+)\s+\|\s+.*?\bloss\s+([0-9.]+)")
EVAL_EXTRA_RE = re.compile(r"#\s*eval @ step (\d+)\s+\[extra\]\s+\|\s+.*?\bloss\s+([0-9.]+)")
FINAL_EVAL_RE = re.compile(r"#\s*eval final\s+\|\s+.*?\bloss\s+([0-9.]+)")
FINAL_EVAL_EXTRA_RE = re.compile(r"#\s*eval final\s+\[extra\]\s+\|\s+.*?\bloss\s+([0-9.]+)")


def configure_matplotlib():
    """Configure clean minimalist matplotlib defaults."""
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Microsoft YaHei"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.8,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.color": "#374151",
        "ytick.color": "#374151",
        "legend.fontsize": 9.5,
    })


def style_axes(ax):
    """Apply clean gridless styling to an Axes object."""
    ax.grid(False)
    ax.tick_params(direction="out", length=4, width=0.8, colors="#374151")
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("#374151")


def place_top_legend_and_title(fig, ax, title: str, ncol: int):
    """Place a frameless horizontal legend above the axes and a clean title above it."""
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=ncol,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.8,
    )
    fig.suptitle(title, y=0.975, fontsize=11.5, color="#111827")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.935))


def moving_average(values, window: int = 7):
    """Centered moving average with adaptive edge window to preserve endpoints cleanly."""
    n = len(values)
    if n == 0 or window <= 1:
        return list(values)
    half = window // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(sum(values[lo:hi]) / (hi - lo))
    return out


def parse_pretrain_log(path: Path):
    """Parse pretrain_log.txt or pretrain_1024_log.txt into step, loss, and phase lists."""
    records = {}
    anneal_start = None
    total_steps = None

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            m_anneal = ANNEAL_START_RE.search(stripped)
            if m_anneal:
                anneal_start = int(m_anneal.group(1).replace(",", ""))
                continue

            m_step = STEP_RE.match(stripped)
            if m_step:
                step = int(m_step.group(1))
                total_steps = int(m_step.group(2))
                loss = float(m_step.group(3))
                phase = m_step.group(5) or "main"
                records[step] = (loss, phase)

    ordered = sorted(records.items(), key=lambda x: x[0])
    steps = [s for s, _ in ordered]
    losses = [v[0] for _, v in ordered]
    phases = [v[1] for _, v in ordered]

    return {
        "steps": steps,
        "losses": losses,
        "phases": phases,
        "anneal_start": anneal_start,
        "total_steps": total_steps or (steps[-1] if steps else 0),
    }


def parse_sft_log(path: Path):
    """Parse sft_log.txt or sft_1024_log.txt into train, val(512), and optional extra val(1024) lists."""
    train_records = {}
    eval_records = {}
    extra_eval_records = {}
    steps_per_epoch = None
    total_steps = None

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            m_spe = STEPS_PER_EPOCH_RE.search(stripped)
            if m_spe:
                steps_per_epoch = int(m_spe.group(1).replace(",", ""))
                continue

            m_step = STEP_RE.match(stripped)
            if m_step:
                train_records[int(m_step.group(1))] = float(m_step.group(3))
                total_steps = int(m_step.group(2))
                continue

            m_extra = EVAL_EXTRA_RE.search(stripped)
            if m_extra:
                extra_eval_records[int(m_extra.group(1))] = float(m_extra.group(2))
                continue

            m_eval = EVAL_RE.search(stripped)
            if m_eval:
                eval_records[int(m_eval.group(1))] = float(m_eval.group(2))
                continue

            m_final_extra = FINAL_EVAL_EXTRA_RE.search(stripped)
            if m_final_extra and train_records:
                end_step = total_steps or max(train_records)
                extra_eval_records[end_step] = float(m_final_extra.group(1))
                continue

            m_final = FINAL_EVAL_RE.search(stripped)
            if m_final and train_records:
                end_step = total_steps or max(train_records)
                eval_records[end_step] = float(m_final.group(1))

    steps = sorted(train_records)
    losses = [train_records[s] for s in steps]
    eval_steps = sorted(eval_records)
    eval_losses = [eval_records[s] for s in eval_steps]
    extra_steps = sorted(extra_eval_records)
    extra_losses = [extra_eval_records[s] for s in extra_steps]

    return {
        "steps": steps,
        "losses": losses,
        "eval_steps": eval_steps,
        "eval_losses": eval_losses,
        "extra_steps": extra_steps,
        "extra_losses": extra_losses,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps or (steps[-1] if steps else 0),
    }


def plot_pretrain_512(data, out_path: Path, logy: bool = False):
    """Plot Stage 1 (512) two-phase pretrain loss curve in the original minimalist style."""
    steps = data["steps"]
    losses = data["losses"]
    phases = data["phases"]
    anneal_start = data["anneal_start"]

    main_pts = [(s, l) for s, l, p in zip(steps, losses, phases) if p == "main"]
    anneal_pts = [(s, l) for s, l, p in zip(steps, losses, phases) if p == "anneal"]
    if not main_pts:
        raise ValueError("No main phase points found in pretrain log.")

    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    style_axes(ax)

    main_s, main_l = zip(*main_pts)
    ax.plot(main_s, main_l, color="#1f77b4", lw=1.6, label="Main phase")

    ncol = 1
    if anneal_pts:
        bridge_s = [main_s[-1]] + [s for s, _ in anneal_pts]
        bridge_l = [main_l[-1]] + [l for _, l in anneal_pts]
        ax.plot(bridge_s, bridge_l, color="#d62728", lw=1.8, label="Anneal phase")

        boundary = anneal_start if anneal_start is not None else anneal_pts[0][0]
        ax.axvline(
            boundary,
            color="#6b7280",
            linestyle="--",
            lw=1.0,
            alpha=0.75,
            label=f"Anneal start (step {boundary:,})",
        )
        ncol = 3

    if logy:
        ax.set_yscale("log")
        ax.set_yticks([2.0, 2.2, 2.5, 3.0, 4.0, 6.0, 10.0])
        ax.yaxis.set_major_formatter(ScalarFormatter())

    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")

    main_end = main_l[-1]
    final_loss = losses[-1]
    min_loss = min(losses)
    title = (
        f"Scutie-v7 Pretrain 512 Loss ({len(losses)} points)  |  "
        f"Main end: {main_end:.4f}  |  Min: {min_loss:.4f}  |  Final: {final_loss:.4f}"
    )
    place_top_legend_and_title(fig, ax, title, ncol=ncol)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path} ({len(losses)} points, main_end={main_end:.4f}, min={min_loss:.4f}, final={final_loss:.4f})")


def plot_pretrain_1024(data, out_path: Path):
    """Plot Stage 2 (1024 context extension) pretrain loss curve with raw + smoothed trend."""
    steps = data["steps"]
    losses = data["losses"]
    if not steps:
        raise ValueError("No points found in pretrain_1024 log.")

    # Step 1 is a single-step sample while subsequent points are 100-step averages; skip Step 1 for clean scale.
    if len(steps) > 1 and steps[0] == 1:
        steps = steps[1:]
        losses = losses[1:]

    smooth = moving_average(losses, window=7)

    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    style_axes(ax)

    ax.plot(steps, losses, color="#1f77b4", lw=1.1, alpha=0.32, label="Train loss (raw)")
    ax.plot(steps, smooth, color="#1f77b4", lw=2.0, label="Train loss (MA-7)")

    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")

    start_loss = losses[0]
    min_loss = min(losses)
    final_ma = smooth[-1]
    title = (
        f"Scutie-v7 Pretrain 1024 Loss ({len(losses)} points)  |  "
        f"Start: {start_loss:.4f}  |  Min: {min_loss:.4f}  |  Final (MA): {final_ma:.4f}"
    )
    place_top_legend_and_title(fig, ax, title, ncol=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path} ({len(losses)} points, start={start_loss:.4f}, min={min_loss:.4f}, final_ma={final_ma:.4f})")


def plot_sft_512(data, out_path: Path):
    """Plot Stage 3A (512) SFT training and validation loss curves."""
    steps = data["steps"]
    losses = data["losses"]
    eval_steps = data["eval_steps"]
    eval_losses = data["eval_losses"]
    spe = data["steps_per_epoch"]

    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    style_axes(ax)

    ax.plot(steps, losses, color="#1f77b4", lw=1.5, alpha=0.9, label="Train loss")
    ncol = 1

    if eval_steps:
        ax.plot(
            eval_steps,
            eval_losses,
            color="#d62728",
            lw=1.8,
            marker="o",
            markersize=4.2,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label="Val loss (512)",
        )
        ncol += 1

    if spe is not None and steps and spe < steps[-1]:
        ax.axvline(
            spe,
            color="#6b7280",
            linestyle="--",
            lw=1.0,
            alpha=0.7,
            label=f"Epoch 1 / 2 (step {spe:,})",
        )
        ncol += 1

    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    eval_tail = f"  |  Final val: {eval_losses[-1]:.4f}" if eval_losses else ""
    title = (
        f"Scutie-v7 SFT 512 Loss ({len(losses)} train, {len(eval_losses)} eval)  |  "
        f"Min train: {min(losses):.4f}{eval_tail}"
    )
    place_top_legend_and_title(fig, ax, title, ncol=ncol)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path} ({len(losses)} train, {len(eval_losses)} val points)")


def plot_sft_1024(data, out_path: Path):
    """Plot Stage 3B (1024 mix) SFT train, 512-val, and 1024-val loss curves."""
    steps = data["steps"]
    losses = data["losses"]
    eval_steps = data["eval_steps"]
    eval_losses = data["eval_losses"]
    extra_steps = data["extra_steps"]
    extra_losses = data["extra_losses"]

    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    style_axes(ax)

    ax.plot(steps, losses, color="#1f77b4", lw=1.5, alpha=0.9, label="Train loss")
    ncol = 1

    if eval_steps:
        ax.plot(
            eval_steps,
            eval_losses,
            color="#d62728",
            lw=1.8,
            marker="o",
            markersize=4.8,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label="Val 512 loss",
        )
        ncol += 1

    if extra_steps:
        ax.plot(
            extra_steps,
            extra_losses,
            color="#2ca02c",
            lw=1.8,
            marker="s",
            markersize=4.5,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label="Val 1024 loss",
        )
        ncol += 1

    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")

    parts = [f"Scutie-v7 SFT 1024 Loss"]
    if eval_losses:
        parts.append(f"Val 512: {eval_losses[-1]:.4f}")
    if extra_losses:
        parts.append(f"Val 1024: {extra_losses[-1]:.4f}")
    title = "  |  ".join(parts)
    place_top_legend_and_title(fig, ax, title, ncol=ncol)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(
        f"Saved {out_path} ({len(losses)} train, {len(eval_losses)} val512, {len(extra_losses)} val1024 points)"
    )


def main():
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Plot scutie-v7 4-stage pretrain and SFT loss curves")
    parser.add_argument("--pretrain-log", type=Path, default=base_dir / "pretrain_log.txt")
    parser.add_argument("--pretrain-1024-log", type=Path, default=base_dir / "pretrain_1024_log.txt")
    parser.add_argument("--sft-log", type=Path, default=base_dir / "sft_log.txt")
    parser.add_argument("--sft-1024-log", type=Path, default=base_dir / "sft_1024_log.txt")
    parser.add_argument("--out-dir", type=Path, default=base_dir.parent / "images")
    parser.add_argument("--logy", action="store_true", help="Use log scale y-axis for 512 pretrain loss")
    args = parser.parse_args()

    configure_matplotlib()

    if args.pretrain_log.exists():
        pt512 = parse_pretrain_log(args.pretrain_log)
        if pt512["losses"]:
            plot_pretrain_512(pt512, args.out_dir / "pretrain_loss.png", logy=args.logy)

    if args.pretrain_1024_log.exists():
        pt1024 = parse_pretrain_log(args.pretrain_1024_log)
        if pt1024["losses"]:
            plot_pretrain_1024(pt1024, args.out_dir / "pretrain_1024_loss.png")

    if args.sft_log.exists():
        sft512 = parse_sft_log(args.sft_log)
        if sft512["losses"]:
            plot_sft_512(sft512, args.out_dir / "sft_loss.png")

    if args.sft_1024_log.exists():
        sft1024 = parse_sft_log(args.sft_1024_log)
        if sft1024["losses"]:
            plot_sft_1024(sft1024, args.out_dir / "sft_1024_loss.png")


if __name__ == "__main__":
    main()
