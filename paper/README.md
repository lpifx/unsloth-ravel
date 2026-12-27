# RAVEL-Blackboard: Achieving 1.10× Train-to-Inference GPU Memory Parity, 204× KV Reduction, and Dual-Stream Anti-Collapse Feature Steering on Consumer 4 GB Hardware

lpifx · Preprint 1.0.0 · December 27, 2026

This Zenodo-ready archive contains the manuscript (`RAVEL_Preprint_v1.pdf`, `main.typ`, `main.tex`), reproducible 300-DPI figures, raw experimental CSV/JSON snapshots, and zero-dependency numerical/checksum checks.

- **Inference Runtime (Modded `llama.cpp`)**: https://github.com/lpifx/llama.cpp-ravel
- **Training & Studio Engine (Modded `unsloth`)**: https://github.com/lpifx/unsloth-ravel

## Verification & Reproducibility

Run the stdlib-only verifier to check every SHA-256 checksum in `data/SHA256SUMS` and validate all headline metrics reported in the paper:

```bash
python3 data/check.py
```

Regenerate all four publication figures (requires `matplotlib` and `numpy`):

```bash
python3 figures/plots.py
```

Recompile `RAVEL_Preprint_v1.pdf` directly with Typst (`pip install typst`):

```bash
python3 -c "import typst; typst.compile('main.typ', output='RAVEL_Preprint_v1.pdf')"
```

## Reading the Data Snapshots

- `data/exp_1b_vram_parity.json` — Table 1 & Figure 1: 1.033B physical-parameter (2.057B effective, 44 looped layers) inference vs. full-parameter training peak VRAM (`1,994.55 MB` vs. `2,196.52 MB`, `1.101×`) on an RTX 3050 Ti 4 GB Laptop GPU.
- `data/exp_5way_ablation.csv` — Figure 2b: 5-way controlled architecture ablation on real corpus (`372,978` train / `41,442` val tokens).
- `data/exp_kv_scaling_64k.csv` — Table 2 & Figure 2a: 2k → 64k real code-stream KV cache scaling comparing Full KV (`3,072 MB`), Ledger (`106.27 MB`, `28.91×`), and Folio SSD-backed GPU pool (`15.0 MB`, `204.8×`).
- `data/exp_sae_uncapped_steering.csv` & `.json` — Table 3 & Figure 3: Zero-hardcoding Top-K SAE (`d=4096, K=32, R²=0.9995`) uncapped steering breakdown sweep (`α ∈ [0, 16]`, ZERO `tanh` ceiling) across Naive Linear, Uncapped Spherical, Orthogonal Spherical, and RAVEL Dual-Stream.
- `data/exp_native_gguf_e2e.json` — Table 4: Native `LLM_ARCH_RAVEL` GGUF inference speeds (`79.8–1,650 t/s`), 1.5B/0.8B deployment metrics, and C++17 `librmr` verification tests.
