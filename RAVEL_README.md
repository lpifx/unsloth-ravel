# unsloth-ravel — Research Prototype: 4 GB 1.033B Train≈Infer Parity + RAVEL-Blackboard + Top-K SAE Uncapped Steering Studio

> **Status: Research Prototype (Phase 1–2 Verified).** Demonstrates 1.101× VRAM parity (`2,196 MB` for 1.033B physical params) with honest `6.7×` step-latency trade-off and LOMO-SGD vs. AdamW limits; not yet a turnkey production pretraining replacement (see `paper/RAVEL_Preprint_v1.pdf` Section 4).

Companion training, research, and Unsloth Studio repository for the **RAVEL-Blackboard + RMR-0.4** preprint (`paper/RAVEL_Preprint_v1.pdf`).
Native C++ inference runtime: https://github.com/lpifx/llama.cpp-ravel

## Headline Measured Results (RTX 3050 Ti 4 GB Laptop GPU)

| Metric | Result | Verified Snapshot |
|---|---|---|
| **1.033B Physical-Param Full Training VRAM** (2.057B eff., 44 looped layers) | **2,196.52 MB** vs. **1,994.55 MB** infer (**1.101×**, 7.8× smaller than BF16+AdamW) | `paper/data/exp_1b_vram_parity.json` |
| **64k Real Code-Stream KV Footprint** | Full `3,072 MB` → Ledger `106.3 MB` (**28.91×**) → Folio GPU `15.0 MB` (**204.8×**) | `paper/data/exp_kv_scaling_64k.csv` |
| **Honest Uncapped Top-K SAE Steering** (`d=4096, K=32, R²=0.9995`, zero `tanh` cap) | Dual-Stream doubles `α_collapse` (`0.5 → 1.0`) & cuts PPL **132×–252×** at `α ∈ [2, 16]` | `paper/data/exp_sae_uncapped_steering.csv` |
| **Qwen3.5-0.8B Grafted Full-Vocab Training** (`V=248,320`, Chunked CE) | **1,971 MB** peak VRAM (vs. >3.5 GB OOM without chunked CE) | `paper/data/exp_native_gguf_e2e.json` |

## Modules Added (`unsloth/ravel/` & `studio/backend/routes/ravel_rmr.py`)

- `unsloth/ravel/reversible.py` — **Zero-Grad In-Backward Reversible Coupling**: reconstructs inputs, steps weights inside `backward()`, and immediately frees per-block gradients (no global gradient copy).
- `unsloth/ravel/model.py` — `RavelBlackboardForCausalLM`, `RmrSentinelBridge`, `KvmAdaptiveCompressor`, `chunked_cross_entropy`, Ledger Triton Split-Horizon attention, EMA Slot Encoding.
- `unsloth/ravel/parity_trainer.py` — Fused LOMO-SGD and CPU-Offloaded Hooked AdamW trainers.
- `unsloth/ravel/ledger_folio_kv.py` & `ema_slot_encoder.py` — Real Ledger/Folio SSD paging & $O(1)$ transcendental EMA encoder (`0.00e+00` batch-vs-stream discrepancy).
- `unsloth/ravel/feature_steering.py`, `symbolic_verifier.py`, `gguf_export.py`, `pipeline.py` — Native GGUF `LLM_ARCH_RAVEL` exporter, L0 Python/SymPy verifier, and 4-stage pipeline.
- `studio/backend/routes/ravel_rmr.py` — Interactive Studio `/ravel` workbench with zero-hardcoding uncapped steering (`dual_stream_uncapped` / `spherical_uncapped` / `naive_linear`), live online custom contrastive probe extractor (`POST /api/ravel/probe_extract`), RMR-0.4 VSA+CBR panel, and 4GB parity trainer.

## Reproducing Paper Checks

```bash
python3 paper/data/check.py
```
