"""TrenetPlus sentetik eğitim hızı ve VRAM ölçer (gerçek veri kullanmaz).

Kullanım:
  python bench_train.py
  python bench_train.py --batch 4 --seq-len 2048 --steps 20
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from trenet import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="TrenetPlus sentetik forward+backward hız ölçer")
    ap.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=15)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = json.load(open(args.config, encoding="utf-8"))
    model = build_model(cfg).to(dev)
    n_params = model.num_params()
    vocab = cfg["model"]["vocab_size"]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=(dev == "cuda"))

    x = torch.randint(0, vocab, (args.batch, args.seq_len), device=dev)
    y = torch.randint(0, vocab, (args.batch, args.seq_len), device=dev)
    use_bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()

    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(dev, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, vocab), y.view(-1))
        loss.backward()
        opt.step()

    model.train()
    for _ in range(args.warmup):
        step()
    if dev == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(args.steps):
        step()
    if dev == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    tok_total = args.steps * args.batch * args.seq_len
    tok_s = tok_total / dt
    tflops = (6.0 * n_params * tok_s) / 1e12
    dev_name = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
    vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if dev == "cuda" else 0.0

    print(f"Cihaz   : {dev_name} ({'bf16' if use_bf16 else 'fp32'})")
    print(f"Model   : {cfg.get('name', 'trenet+')} ({n_params / 1e6:.2f}M param)")
    print(f"Batch   : {args.batch} x {args.seq_len} ({args.batch * args.seq_len:,} tok/adım)")
    print(f"Hız     : {tok_s:,.0f} tok/s (~{tflops:.1f} TFLOPS)")
    if dev == "cuda":
        print(f"VRAM    : {vram_gb:.2f} GB peak")


if __name__ == "__main__":
    main()
