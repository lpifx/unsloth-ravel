#!/usr/bin/env python3
"""Standalone, platform-independent RAVEL-Blackboard Base Trainer & Parity Bench.

Zero dependency on Unsloth Studio or any web UI.
Works on any machine with PyTorch (CUDA / CPU / Linux / Windows).

Examples:
  # 1. Create & pretrain a fresh RAVEL-35M base model on your own folder/file:
  python3 scripts/train_ravel_parity.py \
      --preset 35m --data /path/to/your/corpus --steps 150 --out models/ravel_base_35m

  # 2. Continue training (mid-train / SFT) from the base checkpoint:
  python3 scripts/train_ravel_parity.py \
      --base models/ravel_base_35m/model.pt --data /path/to/sft_data --steps 80 --lr 5e-4 --out models/ravel_sft_35m

  # 3. Test-generate immediately from any checkpoint:
  python3 scripts/train_ravel_parity.py \
      --base models/ravel_base_35m/model.pt --prompt "def quicksort(" --max-new-tokens 128

  # 4. Measure 1B Train-vs-Infer VRAM & Compute parity directly:
  python3 scripts/train_ravel_parity.py --preset 1b_physical --data /path/to/corpus --steps 5 --opt lomo_sgd
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "unsloth"))

from unsloth.ravel.model import RavelBlackboardConfig, RavelBlackboardForCausalLM
from unsloth.ravel.parity_trainer import ParityTrainConfig, TrainInferParityOptimizer, measure_vram_mb
from unsloth.ravel.gguf_export import export_ravel_checkpoint_gguf


class ByteTokenizer:
    """Zero-dependency UTF-8 byte-level tokenizer (works for Chinese, English, and Code)."""

    offset = 3  # 0=<unk>, 1=<s>, 2=</s>, 3..258=bytes 0..255

    def encode(self, text: str) -> List[int]:
        return [b + self.offset for b in text.encode("utf-8", errors="ignore")]

    def decode(self, ids: List[int]) -> str:
        raw = bytes(i - self.offset for i in ids if self.offset <= i < self.offset + 256)
        return raw.decode("utf-8", errors="replace")


def load_corpus(data_path: str) -> Tuple[List[int], str]:
    tok = ByteTokenizer()
    p = Path(data_path).expanduser()
    exts = {".txt", ".md", ".py", ".c", ".cpp", ".h", ".rs", ".js", ".ts", ".json", ".jsonl", ".typ"}
    texts: List[str] = []
    if p.is_file():
        texts.append(p.read_text(encoding="utf-8", errors="ignore"))
        desc = f"file:{p}"
    elif p.is_dir():
        files = [f for f in sorted(p.rglob("*")) if f.is_file() and f.suffix.lower() in exts][:120]
        for f in files:
            try:
                texts.append(f.read_text(encoding="utf-8", errors="ignore")[:30000])
            except Exception:
                pass
        desc = f"dir:{p} ({len(files)} files)"
    else:
        raise FileNotFoundError(f"Corpus path not found: {p}")
    full = "\n\n".join(texts)
    ids = [1] + tok.encode(full) + [2]
    return ids, desc


def build_model(preset: str, vocab_size: int = 512, seq_len: int = 256) -> RavelBlackboardForCausalLM:
    if preset == "1b_physical":
        cfg = RavelBlackboardConfig.preset_1b_physical()
    elif preset == "1b_effective":
        cfg = RavelBlackboardConfig.preset_1b_effective()
    else:
        cfg = RavelBlackboardConfig.preset_35m_falsification()
        cfg.vocab_size = vocab_size
    cfg.max_seq_len = max(cfg.max_seq_len, seq_len)
    return RavelBlackboardForCausalLM(cfg)


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone RAVEL-Blackboard Base Trainer & Parity Benchmark")
    ap.add_argument("--preset", choices=["35m", "1b_effective", "1b_physical"], default="35m")
    ap.add_argument("--base", type=str, default="", help="Load existing .pt checkpoint (for resume/SFT/gen)")
    ap.add_argument("--data", type=str, default="", help="Real corpus file or directory path")
    ap.add_argument("--out", type=str, default=str(ROOT / "models" / "ravel_base_35m"))
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--seq-len", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--opt", choices=["lomo_cpu_adamw", "fused_lomo_sgd"], default="lomo_cpu_adamw")
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--export-gguf", action="store_true")
    ap.add_argument("--prompt", type=str, default="", help="If set, generate text from --base checkpoint and exit")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.5)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    tok = ByteTokenizer()

    # Load or create model
    if args.base:
        ckpt = torch.load(args.base, map_location="cpu", weights_only=False)
        cfg = RavelBlackboardConfig(**ckpt["config"])
        model = RavelBlackboardForCausalLM(cfg).to(device=device, dtype=dtype)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        print(f"[loaded] {args.base} | params={sum(p.numel() for p in model.parameters()):,}")
    else:
        model = build_model(args.preset, vocab_size=512, seq_len=args.seq_len).to(device=device, dtype=dtype)
        cfg = model.cfg
        print(f"[fresh] preset={args.preset} | params={sum(p.numel() for p in model.parameters()):,} | loop_steps={cfg.loop_steps} | d_model={cfg.d_model}")

    # Pure generation mode
    if args.prompt:
        in_ids = [1] + tok.encode(args.prompt)
        x = torch.tensor([in_ids], dtype=torch.long, device=device)
        t0 = time.perf_counter()
        out_ids = model.generate_simple(x, max_new_tokens=args.max_new_tokens, temperature=args.temperature)[0].tolist()
        dt = time.perf_counter() - t0
        gen = tok.decode(out_ids[len(in_ids):])
        print(f"\n=== GENERATED ({args.max_new_tokens} tok in {dt:.2f}s, {args.max_new_tokens/max(dt,1e-6):.1f} tok/s) ===")
        print(args.prompt + gen)
        return

    if not args.data:
        ap.error("--data <file_or_dir> is required for training")

    ids, data_desc = load_corpus(args.data)
    print(f"[corpus] {data_desc} | {len(ids):,} byte tokens")
    if len(ids) < args.seq_len + 2:
        ids = (ids * ((args.seq_len + 2) // len(ids) + 1))

    # --- 1. Measure Inference Baseline (VRAM + Compute Latency) ---
    model.eval()
    x0 = torch.tensor([ids[: args.seq_len]], dtype=torch.long, device=device)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = model(x0, chunk_size=args.chunk_size)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t_i = time.perf_counter()
        for _ in range(3):
            _ = model(x0, chunk_size=args.chunk_size)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t_i) * 1000.0 / 3.0
    infer_vram = measure_vram_mb()["peak_allocated_mb"]
    print(f"[infer parity baseline] peak_vram={infer_vram:.2f} MB | forward_ms={infer_ms:.2f} ms | {args.seq_len/(infer_ms/1000.0):.1f} tok/s")

    # --- 2. Training Loop with TrainInferParityOptimizer ---
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    opt = TrainInferParityOptimizer(model, ParityTrainConfig(lr=args.lr, mode=args.opt))
    model.train()
    losses: List[float] = []
    step_ms_list: List[float] = []
    stride = max(1, args.seq_len // 2)
    max_start = len(ids) - args.seq_len - 1

    print(f"[train] steps={args.steps} seq_len={args.seq_len} opt={args.opt} lr={args.lr}")
    t_all = time.perf_counter()
    for step in range(args.steps):
        start = (step * stride) % max(1, max_start)
        chunk = ids[start : start + args.seq_len]
        x = torch.tensor([chunk], dtype=torch.long, device=device)

        ts = time.perf_counter()
        out = model(x, labels=x, chunk_size=args.chunk_size)
        loss = out["loss"]
        opt.backward_and_step(loss)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - ts) * 1000.0
        lv = float(loss.detach())
        losses.append(round(lv, 4))
        step_ms_list.append(dt_ms)

        if step == 0 or (step + 1) % max(1, args.steps // 10) == 0 or step == args.steps - 1:
            vram_now = measure_vram_mb()["peak_allocated_mb"]
            print(f"  step {step+1:4d}/{args.steps} | loss={lv:.4f} | {dt_ms:6.1f} ms | peak_vram={vram_now:.1f} MB")

    total_sec = time.perf_counter() - t_all
    train_vram = measure_vram_mb()["peak_allocated_mb"]
    mean_train_ms = sum(step_ms_list[1:]) / max(1, len(step_ms_list) - 1) if len(step_ms_list) > 1 else step_ms_list[0]
    vram_ratio = train_vram / max(1.0, infer_vram)
    compute_ratio = mean_train_ms / max(0.01, infer_ms)
    opt.close()

    # --- 3. Save Standalone Base Checkpoint + Parity Report + Optional GGUF ---
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "model.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, str(ckpt_path))
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    gguf_path = None
    if args.export_gguf:
        gguf_path = export_ravel_checkpoint_gguf(
            model, str(out_dir / "model.gguf"), model_name=f"ravel-{args.preset}-base"
        )

    report = {
        "preset": args.preset,
        "physical_params": sum(p.numel() for p in model.parameters()),
        "loop_steps": cfg.loop_steps,
        "optimizer": args.opt,
        "corpus": data_desc,
        "corpus_tokens": len(ids),
        "steps": args.steps,
        "seq_len": args.seq_len,
        "lr": args.lr,
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "infer_vram_mb": round(infer_vram, 2),
        "train_vram_mb": round(train_vram, 2),
        "vram_parity_ratio": round(vram_ratio, 3),
        "infer_ms": round(infer_ms, 2),
        "train_step_ms": round(mean_train_ms, 2),
        "compute_parity_ratio": round(compute_ratio, 2),
        "train_tok_per_s": round(args.seq_len / (mean_train_ms / 1000.0), 1),
        "total_sec": round(total_sec, 2),
        "checkpoint": str(ckpt_path),
        "gguf": gguf_path,
    }
    (out_dir / "parity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== PARITY SUMMARY ===")
    print(f"  Loss:          {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"  VRAM Parity:   train {train_vram:.1f} MB vs infer {infer_vram:.1f} MB ({vram_ratio:.3f}x)")
    print(f"  Compute Ratio: train {mean_train_ms:.1f} ms vs infer {infer_ms:.1f} ms ({compute_ratio:.2f}x)")
    print(f"  Saved Base:    {ckpt_path}")
    if gguf_path:
        print(f"  Saved GGUF:    {gguf_path}")

    # Quick sample generation
    model.eval()
    sample_prompt = "def "
    in_ids = [1] + tok.encode(sample_prompt)
    gx = torch.tensor([in_ids], dtype=torch.long, device=device)
    out_ids = model.generate_simple(gx, max_new_tokens=80, temperature=0.5)[0].tolist()
    print(f"\n=== SAMPLE ('{sample_prompt}') ===\n{sample_prompt + tok.decode(out_ids[len(in_ids):])}")


if __name__ == "__main__":
    main()
