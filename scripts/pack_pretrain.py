# -*- coding: utf-8 -*-
"""
Pack pretrain_main.jsonl and pretrain_anneal.jsonl into binary token streams (uint16).

Usage:
  python scripts/pack_pretrain.py --target anneal
  python scripts/pack_pretrain.py --target all
"""
import argparse
import json
import os
import time
import numpy as np
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

TOK_PATH = os.path.join(ROOT, "model", "tokenizer.json")
DATA_DIR = os.path.join(ROOT, "dataset")
PRETRAIN_DIR = os.path.join(DATA_DIR, "pretrain")
PACKED_DIR = os.path.join(DATA_DIR, "packed")

DEFAULT_CONFIGS = {
    "main": {
        "src": os.path.join(PRETRAIN_DIR, "pretrain_main.jsonl"),
        "bin_name": "train_main.bin",
        "meta_name": "meta_main.json",
        "seq_len": 512,
    },
    "anneal": {
        "src": os.path.join(PRETRAIN_DIR, "pretrain_anneal.jsonl"),
        "bin_name": "train_anneal.bin",
        "meta_name": "meta_anneal.json",
        "seq_len": 512,
    },
    "ext1024": {
        "src": os.path.join(PRETRAIN_DIR, "pretrain_ext1024.jsonl"),
        "bin_name": "train_ext1024.bin",
        "meta_name": "meta_ext1024.json",
        "seq_len": 1024,
    },
}


def parse_args():
    p = argparse.ArgumentParser(description="Pack Scutie pretrain JSONL datasets into uint16 bin files.")
    p.add_argument("--target", type=str, default="all", choices=["all", "main", "anneal", "ext1024"],
                   help="Which dataset to pack (all, main, anneal, or ext1024). Default: all")
    p.add_argument("--seq_len", type=int, default=0,
                   help="Override sequence block length (0 = auto: 512 for main/anneal, 1024 for ext1024)")
    p.add_argument("--out_dir", type=str, default=PACKED_DIR, help="Output directory for packed files")
    p.add_argument("--batch_size", type=int, default=40000, help="Batch size of docs for fast encoding")
    p.add_argument("--limit_docs", type=int, default=0, help="For quick trial run (0 = unlimited)")
    return p.parse_args()


def pack_single_dataset(name: str, src_path: str, bin_name: str, meta_name: str,
                        tok: Tokenizer, out_dir: str, seq_len: int = 512,
                        batch_size: int = 40000, limit_docs: int = 0):
    t0 = time.time()
    bos_id = tok.token_to_id("<|im_start|>")
    eos_id = tok.token_to_id("<|im_end|>")
    pad_id = tok.token_to_id("<|endoftext|>")
    vocab_size = tok.get_vocab_size()

    print("=" * 80)
    print(f"Packing target [{name.upper()}]: {src_path}")
    print(f"  Tokenizer vocab: {vocab_size} | BOS (id={bos_id}) | EOS (id={eos_id}) | PAD (id={pad_id})")
    print(f"  Seq len block  : {seq_len} uint16")
    print(f"  Output binary  : {os.path.join(out_dir, bin_name)}")
    print("=" * 80)

    if not os.path.exists(src_path):
        raise FileNotFoundError(f"Source file not found: {src_path}")

    os.makedirs(out_dir, exist_ok=True)
    tmp_bin = os.path.join(out_dir, bin_name + ".part")
    final_bin = os.path.join(out_dir, bin_name)
    final_meta = os.path.join(out_dir, meta_name)

    per_source_tokens = {}
    per_source_docs = {}
    n_docs = 0
    written_tokens = 0
    buf = []

    def flush_buffer(fo):
        nonlocal buf, written_tokens
        n_blocks = len(buf) // seq_len
        n_tokens = n_blocks * seq_len
        if n_tokens > 0:
            arr = np.asarray(buf[:n_tokens], dtype=np.uint16)
            arr.tofile(fo)
            written_tokens += n_tokens
            buf = buf[n_tokens:]

    with open(tmp_bin, "wb") as fo:
        with open(src_path, "r", encoding="utf-8") as fi:
            batch_texts = []
            batch_sources = []
            for line in fi:
                try:
                    obj = json.loads(line)
                    text = obj["text"]
                    src = obj.get("source", "unknown")
                except Exception:
                    continue
                batch_texts.append(text)
                batch_sources.append(src)

                if len(batch_texts) >= batch_size:
                    encs = tok.encode_batch(batch_texts, add_special_tokens=False)
                    for src, enc in zip(batch_sources, encs):
                        ids = enc.ids
                        if len(ids) > seq_len - 2:
                            ids = ids[:seq_len - 2]
                        doc_toks = [bos_id] + ids + [eos_id]
                        buf.extend(doc_toks)

                        tok_len = len(doc_toks)
                        per_source_tokens[src] = per_source_tokens.get(src, 0) + tok_len
                        per_source_docs[src] = per_source_docs.get(src, 0) + 1
                        n_docs += 1

                    flush_buffer(fo)
                    batch_texts.clear()
                    batch_sources.clear()

                    elapsed = time.time() - t0
                    print(f"  [{name}] docs: {n_docs:7,d} | tokens: {written_tokens/1e6:7.2f}M | "
                          f"rate: {written_tokens / max(elapsed, 0.1) / 1e3:6.1f} k tok/s", flush=True)

                    if limit_docs and n_docs >= limit_docs:
                        break

            if batch_texts and not (limit_docs and n_docs >= limit_docs):
                encs = tok.encode_batch(batch_texts, add_special_tokens=False)
                for src, enc in zip(batch_sources, encs):
                    ids = enc.ids
                    if len(ids) > seq_len - 2:
                        ids = ids[:seq_len - 2]
                    doc_toks = [bos_id] + ids + [eos_id]
                    buf.extend(doc_toks)

                    tok_len = len(doc_toks)
                    per_source_tokens[src] = per_source_tokens.get(src, 0) + tok_len
                    per_source_docs[src] = per_source_docs.get(src, 0) + 1
                    n_docs += 1

                flush_buffer(fo)

    if os.path.exists(final_bin):
        os.remove(final_bin)
    os.replace(tmp_bin, final_bin)

    elapsed = time.time() - t0
    n_blocks = written_tokens // seq_len
    file_bytes = os.path.getsize(final_bin)

    meta = {
        "name": name,
        "bin_file": bin_name,
        "src_file": os.path.basename(src_path),
        "seq_len": seq_len,
        "dtype": "uint16",
        "n_blocks": n_blocks,
        "total_tokens": written_tokens,
        "total_tokens_M": round(written_tokens / 1e6, 3),
        "file_size_MB": round(file_bytes / 1e6, 2),
        "vocab_size": vocab_size,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "pad_id": pad_id,
        "n_docs": n_docs,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(elapsed, 1),
        "version": "scutie-v7",
        "sources_docs": per_source_docs,
        "sources_tokens": per_source_tokens,
    }

    with open(final_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n[{name.upper()}] Done in {elapsed:.1f}s ({written_tokens / max(elapsed, 0.1) / 1e3:.1f} k tok/s)!")
    print(f"  Binary file: {final_bin} ({meta['file_size_MB']} MB, {written_tokens:,} tokens, {n_blocks:,} blocks)")
    print(f"  Metadata   : {final_meta}")
    print()
    return meta


def main():
    args = parse_args()
    tok = Tokenizer.from_file(TOK_PATH)

    targets_to_run = ["main", "anneal", "ext1024"] if args.target == "all" else [args.target]
    for target in targets_to_run:
        cfg = DEFAULT_CONFIGS[target]
        if not os.path.exists(cfg["src"]) and args.target == "all":
            print(f"[Skip] Source JSONL not found: {cfg['src']}")
            continue
        pack_single_dataset(
            name=target,
            src_path=cfg["src"],
            bin_name=cfg["bin_name"],
            meta_name=cfg["meta_name"],
            tok=tok,
            out_dir=args.out_dir,
            seq_len=args.seq_len or cfg["seq_len"],
            batch_size=args.batch_size,
            limit_docs=args.limit_docs,
        )


if __name__ == "__main__":
    main()
