import os
import json
import math
import random

import numpy as np
import torch


def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fmt_n(n: int) -> str:
    """2000 -> '2k'，20 -> '20'。"""
    if n >= 1000 and n % 1000 == 0:
        return f"{n // 1000}k"
    return str(n)


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def lr_at(step, total, peak, warmup, min_ratio):
    """线性 warmup + cosine 衰减到 peak*min_ratio；step 为优化器 step。"""
    if warmup > 0 and step < warmup:
        return peak * (step + 1) / warmup
    if step >= total:
        return peak * min_ratio
    denom = max(1, total - warmup)
    progress = (step - warmup) / denom
    return peak * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def cfg_to_dict(cfg):
    keys = (
        "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "head_dim", "intermediate_size", "vocab_size", "max_position_embeddings",
        "rms_norm_eps", "rope_theta", "tie_word_embeddings", "hidden_act", "flash_attn",
        "bos_token_id", "eos_token_id", "pad_token_id",
    )
    return {k: getattr(cfg, k) for k in keys}


def build_optimizer(model, args, peak_lr):
    """2D 权重做 weight decay，1D RMSNorm 不做。"""
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=peak_lr,
        betas=(0.9, args.beta2),
        eps=1e-8,
    )


def build_batch(ds, indices, device):
    pairs = [ds[j] for j in indices]
    input_ids = torch.stack([p[0] for p in pairs]).to(device)
    labels = torch.stack([p[1] for p in pairs]).to(device)
    return input_ids, labels


class DataPrefetcher:
    """单进程异步 CUDA 数据预取器（带锁页内存与后台 DMA 传输，无多进程风险）。"""

    def __init__(self, ds, perm, batch_size, seq_len, device, start_idx=0, end_idx=None):
        self.ds = ds
        self.perm = perm
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.current_i = start_idx
        self.end_i = end_idx if end_idx is not None else len(perm) // batch_size
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self.next_input_ids = None
        self.next_labels = None
        self._preload()

    def _preload(self):
        if self.current_i >= self.end_i:
            self.next_input_ids = None
            self.next_labels = None
            return
        sub_indices = self.perm[self.current_i * self.batch_size : (self.current_i + 1) * self.batch_size]
        if isinstance(sub_indices, torch.Tensor):
            sub_indices = sub_indices.tolist()

        chunks = [self.ds.data[j * self.seq_len : (j + 1) * self.seq_len] for j in sub_indices]
        arr = np.stack(chunks).astype(np.int64, copy=False)
        cpu_x = torch.from_numpy(arr).pin_memory()
        cpu_y = cpu_x.clone().pin_memory()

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


def save_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def save_resume(path, model, opt, epoch, micro_step, global_step,
                total_steps, args, cfg_dict, running_loss=0.0, running_count=0):
    payload = {
        "format_version": 1,
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer": opt.state_dict(),
        "epoch": int(epoch),
        "micro_step": int(micro_step),
        "global_step": int(global_step),
        "total_steps": int(total_steps),
        "running_loss": float(running_loss),
        "running_count": int(running_count),
        "args": vars(args),
        "config": cfg_dict,
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_snapshot(path, model):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def save_final(weight_path, config_path, model, cfg_dict):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    tmp = weight_path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, weight_path)
    save_json_atomic(config_path, cfg_dict)


class Logger:
    """控制台 + 文件双写，每条 flush，Ctrl+C 不丢日志。"""

    def __init__(self, path):
        self.path = path
        self.file = open(path, "a", encoding="utf-8")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.file.write(str(msg) + "\n")
        self.file.flush()

    def close(self):
        try:
            self.file.close()
        except Exception:
            pass
