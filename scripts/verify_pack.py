# -*- coding: utf-8 -*-
"""Verify packed binary files (train_main.bin and train_anneal.bin) for scutie-v7."""
import argparse
import json
import os
import numpy as np
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PACK = os.path.join(ROOT, "dataset", "packed")
TOK = os.path.join(ROOT, "model", "tokenizer.json")


def verify_target(target: str):
    bin_path = os.path.join(PACK, f"train_{target}.bin")
    meta_path = os.path.join(PACK, f"meta_{target}.json")

    if not os.path.exists(bin_path) or not os.path.exists(meta_path):
        print(f"[{target.upper()}] Files not found: {bin_path} or {meta_path}")
        return

    meta = json.load(open(meta_path, encoding="utf-8"))
    tok = Tokenizer.from_file(TOK)

    print("=" * 70)
    print(f"Verifying target [{target.upper()}]: {bin_path}")
    print("=" * 70)

    size = os.path.getsize(bin_path)
    expect_bytes = meta["total_tokens"] * 2
    print(f"File size on disk : {size:,} bytes")
    print(f"Expected (tok * 2): {expect_bytes:,} bytes -> {'PASS (Exact match)' if size == expect_bytes else 'FAIL'}")
    print(f"Blocks (seq={meta.get('seq_len', 512)}) : {meta['n_blocks']:,} blocks")
    print(f"Docs count        : {meta['n_docs']:,}")

    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    print(f"Memmap length     : {len(data):,} tokens")
    print(f"Max token id      : {int(data.max())} (< vocab {meta['vocab_size']})")
    print(f"Min token id      : {int(data.min())}")

    bos_id = meta["bos_id"]
    eos_id = meta["eos_id"]
    n_bos = int((data == bos_id).sum())
    n_eos = int((data == eos_id).sum())
    print(f"\nBOS (id={bos_id}) count: {n_bos:,} (diff from docs: {n_bos - meta['n_docs']:+d})")
    print(f"EOS (id={eos_id}) count: {n_eos:,} (diff from docs: {n_eos - meta['n_docs']:+d})")

    print("\nDecode 5 random sample windows:")
    for off in (0, len(data) // 5, len(data) // 2, (len(data) * 4) // 5, len(data) - 100):
        chunk = np.asarray(data[off:off + 50], dtype=np.int64).tolist()
        decoded = tok.decode(chunk).replace("\n", "\\n")
        print(f"  @{off:>12,}: {decoded[:90]!r}")

    print("\nPer-source token share:")
    st = meta["sources_tokens"]
    for k, v in sorted(st.items(), key=lambda x: -x[1]):
        print(f"  {k:16s} : {v/1e6:7.2f}M  ({v / meta['total_tokens'] * 100:5.2f}%)")
    print("=" * 70 + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=str, default="all", choices=["all", "main", "anneal", "ext1024"])
    args = p.parse_args()

    targets = ["main", "anneal", "ext1024"] if args.target == "all" else [args.target]
    for t in targets:
        verify_target(t)


if __name__ == "__main__":
    main()
