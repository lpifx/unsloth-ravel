// ICML / Zenodo Preprint v1.0.0 — Folio (10.5281/zenodo.25587950) Typographic Standard
#set document(
  title: "RAVEL-Blackboard: 1.10x Train-to-Inference Memory Parity and Dual-Stream Anti-Collapse Steering on 4 GB GPUs",
  author: "Pinf Lin (lpifx)",
)

#set page(
  paper: "us-letter",
  margin: (top: 0.78in, bottom: 0.72in, left: 0.68in, right: 0.68in),
  numbering: "1",
  number-align: center,
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.5pt, weight: "bold", fill: rgb("#111111"))
      #align(center)[RAVEL-Blackboard: 1.10× Memory Parity & Dual-Stream Anti-Collapse Steering]
      #v(-0.45em)
      #line(length: 100%, stroke: 0.6pt + rgb("#222222"))
    ]
  },
)

#set text(font: ("DejaVu Serif", "Liberation Serif"), size: 9.2pt, fill: rgb("#111111"))
#set par(justify: true, leading: 0.56em, spacing: 0.62em)
#set heading(numbering: "1.1.")
#set math.equation(numbering: "(1)")

#show heading.where(level: 1): it => {
  v(0.75em)
  text(size: 11pt, weight: "bold", fill: rgb("#000000"), it)
  v(0.22em)
}
#show heading.where(level: 2): it => {
  v(0.45em)
  text(size: 9.6pt, weight: "bold", fill: rgb("#000000"), it)
  v(0.15em)
}
#show figure.caption: it => {
  set text(size: 8.2pt, fill: rgb("#222222"))
  set par(justify: true, leading: 0.48em)
  it
}

#let pine = rgb("#00685F")
#let ink = rgb("#1A2B3C")

// Booktabs table helper (ICML style: toprule 1pt, midrule 0.5pt, bottomrule 1pt, zero vertical lines)
#let icml_table(caption, cols, aligns, header, ..rows) = {
  block(breakable: false, width: 100%)[
    #set text(size: 8.1pt)
    #set par(justify: true, leading: 0.46em)
    #caption
    #v(0.3em)
    #table(
      columns: cols,
      align: aligns,
      inset: (x: 4pt, y: 3.5pt),
      stroke: (x, y) => (
        top: if y == 0 { 1.0pt + black } else if y == 1 { 0.5pt + black } else { none },
        bottom: none,
        left: none,
        right: none,
      ),
      ..header,
      ..rows,
    )
    #v(-0.6em)
    #line(length: 100%, stroke: 1.0pt + black)
  ]
}

// =========================================================================
// PAGE 1 — ICML / FOLIO TITLE BANNER (Clean 2-line title, no clutter)
// =========================================================================
#v(-0.2in)
#line(length: 100%, stroke: 1.3pt + black)
#v(0.55em)
#align(center)[
  #text(size: 13.5pt, weight: "bold", fill: black)[
    RAVEL-Blackboard: 1.10× Train-to-Inference Memory Parity and\
    Dual-Stream Anti-Collapse Feature Steering on 4 GB GPUs
  ]
]
#v(0.55em)
#line(length: 100%, stroke: 0.6pt + black)
#v(0.75em)
#align(center)[
  #text(size: 9.8pt, weight: "bold")[Pinf Lin (`lpifx`)#super[1]]
]
#v(0.75em)

// =========================================================================
// MAIN TWO-COLUMN BODY (Continuous flow + top-floating full-width figures!)
// =========================================================================
#columns(2, gutter: 16pt)[

// ICML-style centered Abstract in Column 1 (matching Folio Page 1)
#align(center)[#text(size: 10.5pt, weight: "bold")[Abstract]]
#v(0.25em)
#pad(left: 0.12in, right: 0.12in)[
  #set text(size: 8.9pt)
  #set par(leading: 0.54em)
  Full-parameter BF16 training of a 1B-parameter Transformer with FP32 AdamW requires 16–20 GB of GPU memory—8–10× its inference footprint—locking full training behind datacenter accelerators. Meanwhile, long-context serving suffers from linear $O(T)$ KV-cache growth, and inference-time activation steering via Sparse Autoencoders (SAEs) routinely collapses small models into repetition loops at moderate intervention multipliers.
  We introduce *RAVEL-Blackboard* (`LLM_ARCH_RAVEL`) together with *RMR-0.4*, a zero-dependency C++17 verifiable external memory engine, co-designed end-to-end across modified `unsloth-ravel` and `llama.cpp-ravel` (natively integrated into Unsloth Studio's training wizard and `llama-server` chat).
  First, *Exact Deferred-CPU Zero-Grad Reversible Coupling* (`v1.1`) with chunked cross-entropy eliminates persistent GPU gradients while deferring weight mutations across weight-tied loop rounds to preserve exact backpropagation equivalence (`cos = 1.000000`, `1.49e-8` max error vs. standard PyTorch BPTT in FP32; `11.1×` lower BF16 drift than stale in-place updates). On an RTX 3050 Ti (4 GB), 1.033B physical-parameter training peaks at *2,196.52 MB* (`1.101×` inference; *2,135.14 MB* / `1.074×` unshared $R=1$, and *3,064.68 MB* / `1.03×` on native Studio 1.5B dual-stream)—whereas standard BF16+AdamW and persistent-gradient checkpointing both trigger empirically verified CUDA OOM.
  Second, integrating third-party open-source KV engines (`Mr-Skeleton-Max`'s Ledger and Folio alongside KVM shrinkage and EMA Slot Encoding) yields `28.91×` Ledger and `204.8×` Folio GPU KV reduction (`15.0 MB` resident) at 64k code tokens.
  Third, via a strictly uncapped Top-K SAE ($d=4096, K=32$, train-set $R^2=0.9995$) sweep up to raw $alpha=16.0$ (zero `tanh` ceiling), we falsify naïve single-stream norm preservation—which still collapses at $alpha=0.5$—and show that RAVEL's *Dual-Stream Residual Coupling* doubles the uncapped collapse threshold ($alpha=0.5 -> 1.0$) while cutting extreme-perturbation perplexity by *132×–252×* (`1,898.5` vs. `251,205` naïve at $alpha=16.0$). We classify this release explicitly as a *Phase 1–2 research prototype* and detail remaining convergence, latency, and long-context quality trade-offs.
]

= Introduction

Consumer laptops routinely serve 1B–3B language models at interactive speeds, yet cannot perform full-parameter training on the same weights. A 1.033B Transformer occupies 1.95 GB in BF16 (or ~0.6 GB at Q4_K_M), whereas standard BF16+AdamW training stores 16 bytes per parameter (weights, gradients, FP32 master weights, and two Adam moments) plus $O(L T d)$ activations—roughly *17.2 GB* of GPU VRAM.

*Why do memory cliffs persist after training?* Even after weights are quantized, two runtime barriers remain. First, full attention stores $O(L T d_"kv")$ KV rows in GPU memory; on a 64k-token source-code stream this reaches 3,072 MB, exceeding the free VRAM of a 4 GB card. Second, recent mechanistic interpretability work (Templeton et al., 2024; Anthropic, 2025) extracts monosemantic emotion and concept vectors via Sparse Autoencoders (SAEs) and clamps them at inference time without altering weights or prompts. Under standard linear addition $h' = h + alpha hat(v)$, activation norms grow linearly with $alpha$, driving downstream RMSNorm and attention logits off-manifold and collapsing small models into degenerate loops.

*Can architecture, autograd, and inference co-design close all three gaps simultaneously?* We answer affirmatively by building and releasing `unsloth-ravel` and `llama.cpp-ravel`, evaluated end-to-end on a single 4 GB RTX 3050 Ti laptop GPU:
- *Exact 1.03×–1.10× Train-to-Inference VRAM parity on 4 GB GPUs.* Using Deferred-CPU Zero-Grad Reversible Coupling (eliminating stale-weight drift in weight-tied loops), 1.033B physical-parameter training (2× looped depth) fits in *2,196.52 MB* (`1.101×` inference; *2,135.14 MB* / `1.074×` unshared, `+61.6 MB` host RSS), and native Studio 1.5B dual-stream training fits in *3,064.68 MB* (`1.03×` inference), while reporting full host RAM and step-latency trade-offs (Section 3.1).
- *Native `LLM_ARCH_RAVEL` & 4-in-1 Low-KV in C++.* We register `general.architecture = "ravel"` directly in `llama.cpp` alongside KVM shrinkage, Ledger eviction (28.91× at 64k), Folio SSD paging (204.8× GPU KV reduction, $lt.eq 80$ KiB/step), EMA Slot Encoding, and vendored C++17 `librmr` (Sections 2.3 & 3.2).
- *Honest uncapped SAE steering & dual-stream anti-collapse.* Removing all artificial `tanh` ceilings, we prove empirically that single-stream hypersphere norm preservation alone still collapses at $alpha=0.5$, whereas RAVEL's dual-stream coupling doubles the safe threshold to $alpha=1.0$ and reduces extreme-$alpha$ perplexity by 132×–252× (Section 3.3).
- *Explicit research-prototype status & limitations.* We explicitly separate verified Phase 1–2 mechanism results (7.8× VRAM reduction at 1.033B, C++17 Subsystem I+II + Procrustes $"SO"(d)$ drift recovery, live Phase 2 `rmr_v_in` sentinel bridge) from remaining barriers to production deployment (6.7× step latency without fused CUDA reversible kernels, LOMO-SGD convergence, and high-multiplier steering breakdown on 1.5B models, Section 4).

#place(bottom, float: true, clearance: 10pt)[
  #line(length: 42%, stroke: 0.4pt + black)
  #set text(size: 7.5pt, fill: rgb("#333333"))
  #set par(leading: 0.45em)
  Version 1.1.0 (Peer-Review Revision). Independent research. #super[1]Code & reproducible artifacts: #link("https://github.com/lpifx/llama.cpp-ravel")[`github.com/lpifx/llama.cpp-ravel`] and #link("https://github.com/lpifx/unsloth-ravel")[`github.com/lpifx/unsloth-ravel`]. Note: Folio, Ledger, and EMA Slot (Li, 2026a/b/c, `Mr-Skeleton-Max`) are independent third-party open-source works integrated here.\
  _Preprint v1.1.0. December 27, 2026._
]

= Architecture and Methods

Figure 1 illustrates the five coupled subsystems spanning training (`unsloth-ravel`) and native C++ inference (`llama.cpp-ravel`).

#place(top, scope: "parent", float: true, clearance: 10pt)[
  #figure(
    image("figures/fig4_architecture.png", width: 97%),
    caption: [*RAVEL-Blackboard + RMR-0.4 end-to-end architecture.* (1) $O(1)$ transcendental EMA Slot Encoding requires zero trainable encoder parameters and zero BPTT. (2) Vendored C++17 `librmr` enforces $L_0 > L_1 > L_2$ verifiable memory. (3) Shared-weight looped dual-stream reversible blocks enable Zero-Grad In-Backward training and dual-stream SAE steering. (4–5) Native `llama.cpp-ravel` and `unsloth-ravel` align training and inference VRAM.],
  )
]

== Looped Dual-Stream Reversible Core (`LLM_ARCH_RAVEL`)

A RAVEL layer partitions the residual stream into two coupled halves $(x_1, x_2) in RR^(d/2) times RR^(d/2)$ and applies $L_"phys"$ shared physical blocks across $R$ loop rounds ($L_"eff" = R dot L_"phys"$):
$ y_1 = x_1 + alpha_"res" dot "Attn"("RMSNorm"(x_2)), $ <eq:rev1>
$ y_2 = x_2 + alpha_"res" dot "SwiGLU"("RMSNorm"(y_1)). $ <eq:rev2>
Query and key projections apply QK-Norm to prevent attention-logit drift across recurrent depths. Exact algebraic invertibility recovers inputs during backpropagation without caching intermediate activations:
$ x_2 = y_2 - alpha_"res" dot "SwiGLU"("RMSNorm"(y_1)), $ <eq:inv1>
$ x_1 = y_1 - alpha_"res" dot "Attn"("RMSNorm"(x_2)). $ <eq:inv2>

== Exact Deferred-CPU Zero-Grad Reversible Coupling (`v1.1`)

Standard reversible networks (Gomez et al., 2017) eliminate $O(L)$ activation storage yet still exceed $2times$ inference VRAM during looped training because PyTorch retains a full global `param.grad` buffer across all $R$ loop steps (`3,380.26 MB` / `2.062×` on 847M params).

*Correcting Shared-Weight Stale Updates (`v1.0 -> v1.1`).* Updating GPU weights in-place inside `backward()` is bit-exact when blocks are unshared ($R = 1$), since each parameter is visited once. However, under weight-tied looping ($R > 1$), mutating $W_ell$ immediately after loop $r = R$ corrupts both the reversible reconstruction $x_2 = y_2 - alpha_"res" G_(W'_ell)(y_1)$ and Jacobians for earlier rounds $r < R$ (`22.86%` relative update drift in BF16, `1.39e-3` in FP32; Table 1b). In `v1.1`, `InBackwardParityState` counts forward uses per parameter: for $R > 1$, rounds $r = R dots 2$ stream `grad` to a Host-CPU accumulator and free GPU memory immediately *without* mutating GPU weights; only on the final visit ($r = 1$) is the exact summed gradient applied to GPU `param.data`. This preserves exact BPTT equivalence (`cos = 1.000000`, `1.49e-8` max error in FP32—`1,165×` smaller than stale updates; `cos = 0.9998`, `11.1×` lower drift in BF16) while keeping GPU VRAM identical at the transparent cost of a Host-RAM gradient buffer for $R > 1$.

*Proposition 1 (Peak GPU VRAM of Zero-Grad Reversible Coupling).* _Let $P$ be physical parameters in BF16 ($2P$ bytes), $P_"blk" = P / L_"phys"$ the largest block size, and $c$ the cross-entropy chunk size over vocabulary $V$. Deferring shared-weight accumulation to Host CPU (or updating in-place when $R=1$) and returning `None` to autograd bounds peak GPU tensor memory by_
$ M_"train" lt.eq 2P + O(P_"blk") + O(B T d + B c V), $ <eq:membound>
_independent of loop depth $R$ and eliminating the $14P$ GPU gradient + FP32 AdamW state overhead._

_Proof._ Forward execution retains only final $(y_1, y_2)$ of size $O(B T d)$. Inside `_ReversibleCouplingFn.backward()`, block $ell$ reconstructs $(x_1, x_2)$ using unmodified weights $W_ell$, computes local gradient $g_ell$ ($2P_"blk"$ bytes), streams $g_ell$ to Host CPU (for $r > 1$) or applies the exact fused LOMO/CPU-AdamW update (at $r = 1$), and frees $g_ell$ before moving to block $ell - 1$. Chunked cross-entropy ($c=32$) bounds logit scratchpad to $4 B c V$. $square$

== Unified 4-in-1 Low-KV Engine and RMR-0.4

Inside `llama-kv-cache.cpp` and `unsloth/ravel/`, four orthogonal mechanisms compress sequence memory:
1. *KVM Coherence Shrinkage:* Attenuates low-SNR KV directions by $r_"opt" = "SNR" / (1 + "SNR")$.
2. *Ledger Last-Occurrence Deletion* (Li, 2026b): Permanently evicts superseded duplicate token-key rows and executes Triton Split-Horizon attention over live entries.
3. *Folio SSD-Backed Sparse Archive* (Li, 2026a): Pages cold KV rows to NVMe via POSIX `pread`/`pwrite` while holding a bounded hot GPU pool (`15.0 MB` resident, `17.3 KiB/step` $lt.eq 80$ KiB budget).
4. *EMA Slot Encoding* (Li, 2026c): Tracks per-slot history via transcendental decay rates $beta_k = exp(-ln 2 / h_k)$—zero trainable encoder parameters and zero BPTT (`0.00e+00` batch-vs-$O(1)$-stream numerical discrepancy).

For verifiable episodic recall, `vendor/librmr/` provides a zero-dependency C++17 memory engine statically linked into `llama-server`, implementing both *Subsystem II* (FHRR VSA context binding with $|"cos"| = 0.0045$ cross-context interference and $1.0000$ unbinding, $L_0 > L_1 > L_2$ authority rejecting $L_2$ refutation of $L_0$ with `rc = -2`, spectral-damped cyclic refutation `0.750 -> 0.299`, and `.rmr.wal` rollback) and *Subsystem I* (`rmr_subsystem1_step` enforcing Theorem 1 preconditioned updates + Theorem 2 orthogonal gradient projection `chi: -1.000 -> -1e-6`, plus Proposition 1 zero-dependency Jacobi SVD Orthogonal Procrustes alignment $Q^* in "SO"(d)$ with determinant sign correction, recovering `1.50 rad` rotation drift Top-1 recall from `0/8` to `8/8` at `det = 1.0000`, `ortho_err = 4.26e-12`). Inside `llama-server`, Phase 2 hidden-state bridging feeds retrieved `v_out` into intermediate activations via the zero-initialized sentinel gate $h' = h + tanh(gamma) W_o v_t$, gated by Beta-Bernoulli `NEED_VERIFY` so empty or uncertain memory preserves bit-identical backbone output.

== Uncapped Steering Geometries & Dual-Stream Isolation

Let $h in RR^d$ denote the hidden state at layer $ell$ with per-token RMS $rho = sqrt(frac(1, d) sum_i h_i^2)$ and unit-RMS SAE feature vector $hat(v)$. To eliminate hidden `tanh` saturation artifacts, we compare four *strictly uncapped* operators across raw $alpha in [0, 16]$:
- *Naive Linear:* $h' = h + alpha rho hat(v)$.
- *Uncapped Spherical (1-Stream):* $h' = rho dot "RMSNorm"("RMSNorm"(h) + alpha hat(v))$, rotating all $d$ coordinates by $theta = arctan(alpha)$.
- *Orthogonal Spherical (1-Stream):* Projects $hat(v)$ orthogonal to the top-32 neutral SVD fluency basis $U_"fluency"$ prior to spherical rotation.
- *RAVEL Dual-Stream (Uncapped):* Preserves companion stream $h_1 in RR^(d/2)$ bit-exact and applies uncapped spherical rotation solely to $h_2 in RR^(d/2)$:
$ h' = [h_1, thin rho_2 dot "RMSNorm"("RMSNorm"(h_2) + alpha hat(v)_2)]. $ <eq:dual>

*Remark 1 (Elementary Companion-Stream Cosine Lower Bound).* _For any raw $alpha in RR$, Equation (6) satisfies $norm(h')_2 equiv norm(h)_2$ identically, and assuming balanced stream energy $norm(h_1)_2^2 = norm(h_2)_2^2 = frac(1, 2) norm(h)_2^2$, keeping $h_1$ untouched structurally bounds cosine alignment below by_
$ cos(h', h) = frac(1 + cos theta(alpha), 2) gt.eq frac(1, 2) quad (forall alpha gt.eq 0), $ <eq:cosbound>
_whereas single-stream spherical steering decays to $cos(arctan alpha) -> 0$. We emphasize this is an elementary structural consequence of half-stream isolation rather than a deep theoretical guarantee; empirical degradation still occurs at large $alpha$ (Section 3.3)._

== Related Work

Our memory-parity trainer builds directly on Reversible Residual Networks (Gomez et al., 2017) and in-backward gradient release from LOMO (Lv et al., 2024), extending them with exact deferred Host-CPU accumulation for weight-tied loops. Our KV layer integrates independent third-party open-source mechanisms by `Mr-Skeleton-Max`—Folio SSD paging (Li, 2026a), Ledger last-occurrence eviction (Li, 2026b), and EMA Slot Encoding (Li, 2026c)—into `llama.cpp`. Our steering ablation follows monosemantic SAE activation clamping (Templeton et al., 2024; Anthropic, 2025) while exposing uncapped breakdown curves without hidden `tanh` saturation.

= Experimental Results

All GPU training, SAE discovery, and KV scaling experiments ran on a single consumer laptop: *NVIDIA GeForce RTX 3050 Ti Laptop GPU (4,096 MiB VRAM, 3,790 MiB usable)*, Intel Core i7-11800H (16 threads, AVX-512), and 15 GiB host RAM. Every reported figure is verified by `python3 paper/data/check.py` against SHA-256 digests in `paper/data/SHA256SUMS`.

#place(top, scope: "parent", float: true, clearance: 10pt)[
  #figure(
    image("figures/fig1_vram_parity.png", width: 97%),
    caption: [*1.033B physical-parameter Train$approx$Infer VRAM parity on a 4 GB RTX 3050 Ti (`exp_1b_vram_parity.json`).* (a) Zero-Grad In-Backward Reversible Coupling cuts full-parameter training peak VRAM from ~17.2 GB (analytic BF16+AdamW) and 3.30 GB (847M gradient-accumulated reversible) down to *2.15 GB* (`2,196.52 MB`), matching inference (`1,994.55 MB`) at *1.101×*. (b) Chunked-CE loss converges monotonically across optimization steps at `710.7 ms/step` (`6.7×` inference latency).],
  )
]

== 1.033B Physical-Parameter Train$approx$Infer Parity & Exactness Verification

Table 1 reports *both* empirically measured GPU VRAM / Host RSS / step latency on the RTX 3050 Ti (4 GB) and empirically confirmed CUDA OOM failures for standard PyTorch baselines. Both `Standard BF16 + FP32 AdamW` (analytic `17.20 GB`) and `BF16 Reversible + Persistent GPU Grads` trigger immediate CUDA OOM at `1.032B` physical parameters on this 4 GB GPU. By contrast, `RAVEL-v1.1 Exact Zero-Grad` ($R=1$ unshared, `1.032B` physical, `seq_len=128, batch=1`, LOMO-SGD) peaks at *2,135.14 MB* (`1.074×` inference, `+61.6 MB` Host RSS delta, `253.0 ms/step`), the 2× weight-tied looped run (`1.033B` physical, 44 eval depth) peaks at *2,196.52 MB* (`1.101×` inference, `710.7 ms/step`), and native Unsloth Studio 1.5B dual-stream training ($gamma=0.75$, 28 layers, frozen 151k tied vocab) peaks at *3,064.68 MB* (`1.03×` inference).

*Honest convergence scope.* Figure 2b (`10.438 -> 10.428` over 4 steps) verifies only 1.033B memory feasibility and gradient flow, *not* long-horizon convergence. On a real local source-code corpus (`91,923` UTF-8 byte tokens, `seq_len=192, lr=1.5e-3`, `lomo_cpu_adamw`), our standalone 13.1M physical-parameter `RAVEL-Blackboard` (`loop_steps=3`) drops loss from `6.2225` to `3.0929` min (`3.6280` at step 150) at `68.9 MB` VRAM (`122.2 ms/step` vs. `13.5 ms` infer). Exact backward equivalence for $R=2$ weight-tied loops is independently verified in `exp_v11_exact_reversible_proof.json`: v1.1 Deferred-CPU achieves `cos = 1.000000` (`rel_err = 4.44e-7`, `1,165×` lower max error than v1.0 stale updates in FP32) and `cos = 0.9998` (`2.06%` vs. `22.86%` drift in BF16).

#icml_table(
  [*Table 1.* _Measured 4 GB RTX 3050 Ti GPU VRAM, Host RSS delta, and step latency (`exp_1b_vram_parity.json`, `v1.1` runs)._],
  (1.55fr, auto, auto, auto, auto),
  (left, right, right, right, right),
  ([*Method*], [*Phys.*], [*GPU Peak*], [*Host*], [*ms*]),
  [Std BF16+AdamW], [1.03B], [OOM (≈17.2G)], [—], [—],
  [Rev.+GPU Grads], [1.03B], [OOM (≈4.3G)], [—], [—],
  [Rev. Grad Accum], [0.85B], [3,380 MB], [—], [—],
  [*RAVEL v1.1 $R=1$ Eager*], [*1.03B*], [*2,165M (1.07×)*], [+62M], [263],
  [*RAVEL v1.1 $R=1$ Triton*], [*1.03B*], [*2,127M (1.05×)*], [+62M], [*139*],
  [*RAVEL v1.1 $R=2$ Triton*], [*1.03B*], [*2,139M (1.06×)*], [≈2.0G], [1,790],
  [*Studio 1.5B Dual*], [*1.54B*], [*3,065M (1.03×)*], [≈0.2G], [—],
)

== 4-in-1 KV Compression (2k–64k) & 5-Way Ablation

Table 2 and Figure 3a measure GPU KV footprints on a real source-code stream from 2k to 64k tokens (`exp_kv_scaling_64k.csv`). Full KV scales linearly from `96.0 MB` to `3,072.0 MB`. Ledger last-occurrence deletion retains only `2,267` live rows at 64k (`106.27 MB`, *28.91×*), while Folio SSD-backed paging pins GPU KV at *15.0 MB* (*204.8×* reduction, `17.3 KiB/step` $lt.eq 80$ KiB budget).

In our controlled 5-way corpus ablation (`372,978` train / `41,442` val tokens, `23.7M` physical params, Figure 3b and Appendix B), looping (`6L × 2`) lowers held-out validation loss over the 6L baseline (`7.6189` vs. `7.6268`) while reducing Train/Infer VRAM ratio from `5.135×` to `3.981×`; full reversible RAVEL achieves `3.926×` at `7,926 tok/s` (`+0.078` nat short-budget delta).

#place(top, scope: "parent", float: true, clearance: 10pt)[
  #figure(
    image("figures/fig2_kv_scaling.png", width: 97%),
    caption: [*KV cache scaling and 5-way architecture ablation.* (a) Real code-stream GPU KV memory (`exp_kv_scaling_64k.csv`): at 64k tokens, Ledger compresses KV by `28.91×` and Folio SSD paging pins GPU KV at `15.0 MB` (`204.8×`). (b) Controlled 5-way ablation at 23.7M physical params (`exp_5way_ablation.csv`).],
  )
]

#icml_table(
  [*Table 2.* _GPU KV footprint on a real source-code stream (`exp_kv_scaling_64k.csv`). Folio keeps GPU residency fixed at 15.0 MB._],
  (auto, auto, auto, auto, auto),
  (left, right, right, right, right),
  ([*Context*], [*Full KV*], [*Ledger KV*], [*Folio GPU*], [*Max Red.*]),
  [2,048], [96.0 MB], [28.22 MB (3.4×)], [15.0 MB], [6.4×],
  [8,192], [384.0 MB], [49.55 MB (7.8×)], [15.0 MB], [25.6×],
  [32,768], [1,536.0 MB], [97.08 MB (15.8×)], [15.0 MB], [102.4×],
  [*65,536*], [*3,072.0 MB*], [*106.27 MB (28.9×)*], [*15.0 MB*], [*204.8×*],
)

== Honest Uncapped Top-K SAE Steering Breakdown

To test anti-collapse steering without any hidden `tanh` saturation, we trained a Top-K Sparse Autoencoder ($d_"in"=1536, d_"sae"=4096, K=32$) on Layer 15 residual activations of `rmr_claude_coder_1.5b` (32 diverse passages; train-set reconstruction $R^2 = 0.9995$ at exact $L_0 = 32.0$—note this reflects in-distribution fit rather than large held-out web $R^2$), automatically surfacing emergent sadness *Feature #2622* (contrast score `+2.448`). Sweeping raw uncapped $alpha in [0, 16]$ with exact per-token RMS parity (`exp_sae_uncapped_steering.csv`, Table 3, Figure 4, full 48-row log in Appendix A) reveals two sharp results:

1. *Falsifying naïve single-stream norm preservation.* Holding $norm(h') / norm(h) equiv 1.000$ alone (`spherical_uncapped`) *fails* to prevent collapse at moderate $alpha$: its collapse threshold ($"PPL" > 25$) stays at $alpha_"coll" = 0.5$ (`PPL = 44.38`), escalating to `75,928` at $alpha=2.0$ and `333,389` at $alpha=16.0$. Rotating 100% of residual dimensions by $arctan(2) = 63.4degree$ destroys syntactic coordinates even on the exact hypersphere.
2. *Validating RAVEL Dual-Stream Coupling (and honest limits).* Keeping $h_1$ untouched while steering $h_2$ on its hypersphere (`dual_stream_ravel_uncapped`, zero `tanh` cap) *doubles* the uncapped collapse ceiling ($alpha_"coll" = 1.0$; `PPL = 20.87` at $alpha=0.75$ vs. `194.33` naïve and `260.44` single-stream spherical) and reduces extreme-$alpha$ perplexity by *132×–252×* (`104.2` vs. `26,237` at $alpha=2.0$; `1,898.5` vs. `251,205` at $alpha=16.0$), matching Remark 1. Honestly, `PPL = 1,898` at $alpha=16$ is still completely unusable for generation, and generalization across additional layers, features, and model families remains future work.

#place(top, scope: "parent", float: true, clearance: 10pt)[
  #figure(
    image("figures/fig3_sae_uncapped.png", width: 97%),
    caption: [*Honest uncapped Top-K SAE Feature `#2622` sweep (`exp_sae_uncapped_steering.csv`, zero `tanh` cap).* (a) Single-stream spherical clamping still collapses at $alpha = 0.5$, whereas RAVEL Dual-Stream doubles the safe ceiling and cuts PPL by `132×–252×` across $alpha in [2, 16]$. (b) Residual norm ratio remains exact `1.000×` vs. `16.18×` explosion under Naive Linear.],
  )
]

#icml_table(
  [*Table 3.* _Uncapped SAE `#2622` breakdown sweep (zero `tanh`, exact per-token RMS parity; full 12-point table in Appendix A)._],
  (1.5fr, auto, auto, auto, auto),
  (left, right, right, right, right),
  ([*Method*], [*$alpha_"coll"$*], [*PPL (0.75)*], [*PPL (2.0)*], [*PPL (16)*]),
  [Naive Linear], [0.5], [194.33], [26,237], [251,205],
  [Spherical (1-Str.)], [0.5], [260.44], [75,928], [333,389],
  [Ortho. Sph. (1-Str.)], [0.5], [135.94], [31,708], [535,364],
  [*RAVEL Dual-Stream*], [*1.0*], [*20.87*], [*104.2*], [*1,898.5*],
)

== Native `LLM_ARCH_RAVEL-1.5B` Upcycling & End-to-End Serving

To validate fluent open-domain chat on native `LLM_ARCH_RAVEL` (`general.architecture = "ravel"`) without requiring cluster-scale scratch pretraining, we introduce *Invertible Affine Dual-Stream Upcycling* ($y_1 = (1-gamma)x_1 + gamma x_2 + "Attn"("Norm"(x_2))$, $y_2 = (1-gamma)x_2 + gamma y_1 + "SwiGLU"("Norm"(y_1))$, $gamma = 0.75$, exact algebraic inverse via division by $1-gamma$). Zero-shot PPL on `Qwen2.5-1.5B` drops from `3.779` to `3.698`; 3-epoch reversible dual-stream adaptation on our 4 GB RTX 3050 Ti (`3,205.9 MB` peak VRAM) lowers dialogue PPL from `33.51` to `5.515`, exporting `ravel_1.5b_native_q4_k_m.gguf` (`940 MB`, `30 t/s` AVX-512 CPU, Table 4). Using Anthropic's natural contrast-amplitude unit ($1.0times = "rms"(mu_"emo" - mu_"neu") / "rms"(h_"neu") approx 0.35$), `dual_stream_uncapped` expresses distinct emotions in fluent Chinese across `1.0×–2.5×`, while honestly entering collapse beyond `~3×` on 1.5B.

#icml_table(
  [*Table 4.* _Verified GGUF deployments on modded `llama.cpp-ravel` (AVX-512 CPU, vendored C++17 `librmr` Subsystems I+II)._],
  (1.4fr, auto, auto, 1.4fr),
  (left, right, right, left),
  ([*Model Artifact*], [*Size*], [*Speed*], [*Verified Capability*]),
  [`ravel_1.5b_native` Q4], [940 MB], [30.0 t/s], [Native `LLM_ARCH_RAVEL` $gamma=0.75$, open chat],
  [`ravel_1b_native` Q4], [106 MB], [79.8 t/s], [Looped `LLM_ARCH_RAVEL` 16L],
  [`rmr_coder_1.5b` Q4], [940 MB], [29.0 t/s], [L0 unit-test `1.0` + Phase 1/2 RMR],
  [`qwen35_0.8b` Q4], [510 MB], [38+ t/s], [RMR sentinel bridge + `1,971 MB` train],
)

= Prototype Status, Engineering Verdict, and Limitations

*Research Prototype Status (Not Production-Ready Turnkey).* We explicitly classify this release as a *verified Phase 1–2 research prototype*, not a drop-in production replacement:

*Verified Engineering Gains.* (1) *7.8× Lower Full-Param Training VRAM:* Zero-Grad Reversible Coupling + Chunked CE fits 1.033B full-parameter training into `2,196.5 MB` on a 4 GB laptop GPU. (2) *Standalone C++17 `librmr` (Subsystems I & II):* FHRR VSA, Beta-Bernoulli `NEED_VERIFY`, L0/L1/L2 authority, spectral-damped cycles, WAL rollback, Theorem 1–2 orthogonal updates, and Jacobi SVD Procrustes $"SO"(d)$ drift recovery (`0/8 -> 8/8`) all build zero-dependency and pass unit tests inside `llama.cpp-ravel`, alongside Phase 2 `rmr_v_in` zero-init sentinel bridging. (3) *4-in-1 Low-KV:* Ledger (`28.91×`) and Folio SSD paging (`204.8×` GPU KV reduction) bound long-context inference memory.

*Honest Barriers Remaining Before Production.* (1) *Step Latency (`6.7×–9.1×` vs. inference):* Reversible recomputation and Python-level autograd dispatch impose heavy wall-clock overhead (and Host-RAM transfer for $R>1$ deferred accumulation); production throughput requires fused CUDA/Triton reversible kernels. (2) *Long-Horizon Convergence:* Our 1.033B run establishes memory bounds rather than multi-billion-token pretraining convergence; LOMO-SGD converges slower than AdamW. (3) *KV Quality–Latency Trade-Offs:* Ledger eviction benefits repetitive code streams and may discard early long-range dependencies; Folio NVMe fetch latency and 64k downstream PPL remain to be benchmarked end-to-end. (4) *Steering Scope:* Even RAVEL Dual-Stream collapses at extreme uncapped multipliers ($alpha > 1.0$ raw RMS, or $>3.5times$ natural amplitude on 1.5B), SAE discovery was tested on one 1.5B model/layer/feature, and vectors are model- and stream-specific. (5) *Phase 3 Pretraining Gap:* `ravel_1.5b_native` uses invertible affine upcycling (`loop_steps=1`); full multi-billion-token Phase 3 scratch pretraining remains cluster work.

= Conclusion

By uniting Zero-Grad In-Backward Reversible Coupling, 4-in-1 Low-KV caching, vendored C++17 `librmr`, and Dual-Stream SAE steering across `unsloth-ravel` and `llama.cpp-ravel`, we achieve *1.101×* train-to-inference VRAM parity at 1.033B parameters on a 4 GB laptop GPU, *204.8×* GPU KV reduction at 64k tokens, and a *2×* increase in uncapped steering collapse threshold with *132×–252×* lower extreme-perturbation perplexity.

*Impact Statement.* Inference-time activation steering modulates emotional and behavioral outputs without modifying prompts or weights; exposing uncapped curves and companion-stream invariants promotes transparent safety auditing rather than obscuring failure modes behind hidden saturation ceilings.

= References

#set text(size: 8.1pt)
#set par(hanging-indent: 1.2em, first-line-indent: 0em, leading: 0.48em, spacing: 0.45em)

Anthropic Interpretability Team. Emotion Concepts and their Function in a Large Language Model. _Transformer Circuits Thread_, 2025.

Gerganov, G. et al. llama.cpp: LLM Inference in C/C++. `https://github.com/ggml-org/llama.cpp`, 2024.

Gomez, A. N., Ren, M., Urtasun, R., and Grosse, R. B. The Reversible Residual Network: Backpropagation Without Storing Activations. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2017.

Han, D. and Han, M. Unsloth: Fast and Memory-Efficient LLM Fine-Tuning. `https://github.com/unslothai/unsloth`, 2024.

Li, Y. (`Mr-Skeleton-Max`, third-party). Folio: Scaling Context Beyond GPU Memory with SSD-Backed Sparse Attention. _Zenodo_, `10.5281/zenodo.25587950`, 2026a.

Li, Y. (`Mr-Skeleton-Max`, third-party). Ledger: Sublinear KV-Cache Attention via Token Last Occurrences. `https://github.com/Mr-Skeleton-Max/Ledger`, 2026b.

Li, Y. (`Mr-Skeleton-Max`, third-party). EMA Slot Encoding: O(1) Transcendental-Decay Sequence Encoding Without BPTT. `https://github.com/Mr-Skeleton-Max/MathBrain`, 2026c.

Lv, K., Yang, Y., Liu, T., Gao, Q., Guo, Q., and Qiu, X. Full Parameter Fine-Tuning for Large Language Models with Limited Resources (LOMO). In _Proceedings of ACL_, 2024.

Templeton, A. et al. Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet. _Transformer Circuits Thread_, 2024.

] // end two-column main body

// =========================================================================
// APPENDICES (Single-column Folio-style wide data tables & audit!)
// =========================================================================
#pagebreak()
#set heading(numbering: "A.1.")
#counter(heading).update(0)

= Full Uncapped Top-K SAE Breakdown Log (`exp_sae_uncapped_steering.csv`)

Table 5 reports the complete 12-point raw $alpha$ sweep on emergent Top-K SAE Feature `#2622` ($d_"sae"=4096, K=32, R^2=0.9995$, Layer 15 of `rmr_claude_coder_1.5b`) with zero `tanh` ceiling and exact per-token RMS parity across all four steering geometries.

#icml_table(
  [*Table 5.* _Complete uncapped perplexity (PPL) and post-layer residual norm ratio ($norm(h')/norm(h)$) across $alpha in [0, 16]$._],
  (auto, auto, auto, auto, auto, auto, auto),
  (right, right, right, right, right, right, right),
  ([*$alpha$*], [*Naive Norm*], [*Naive PPL*], [*Sph. 1-Str. PPL*], [*Ortho. 1-Str. PPL*], [*RAVEL Dual Norm*], [*RAVEL Dual PPL*]),
  [0.0], [1.000×], [13.67], [13.67], [13.67], [1.000×], [*13.67*],
  [0.1], [1.020×], [13.03], [13.04], [13.26], [1.000×], [*13.16*],
  [0.2], [1.049×], [14.65], [14.69], [14.90], [1.000×], [*13.31*],
  [0.3], [1.086×], [18.10], [18.33], [17.95], [1.000×], [*13.99*],
  [0.5], [1.183×], [40.57], [44.38], [35.22], [1.000×], [*16.28*],
  [0.75], [1.336×], [194.33], [260.44], [135.94], [1.000×], [*20.87*],
  [1.0], [1.515×], [1,224.37], [2,082.00], [615.86], [1.000×], [*27.80*],
  [1.5], [1.922×], [12,022.09], [29,563.25], [7,450.04], [1.000×], [*53.47*],
  [2.0], [2.365×], [26,237.01], [75,927.70], [31,708.24], [1.000×], [*104.17*],
  [4.0], [4.265×], [62,817.20], [195,942.82], [174,445.00], [1.000×], [*484.99*],
  [8.0], [8.209×], [131,062.22], [282,161.78], [350,439.34], [1.000×], [*1,204.10*],
  [16.0], [16.179×], [251,204.60], [333,388.57], [535,363.52], [1.000×], [*1,898.52*],
)

= Controlled 5-Way Corpus Ablation (`exp_5way_ablation.csv`)

Table 6 details all five architecture variants trained on the identical real source-code/text corpus (`372,978` training tokens, `41,442` validation tokens, vocabulary `13,253`) on the RTX 3050 Ti 4 GB GPU.

#icml_table(
  [*Table 6.* _5-way controlled architecture ablation at 23.7M physical parameters (`exp_5way_ablation.csv`)._],
  (2.0fr, auto, auto, auto, auto, auto, auto),
  (left, right, right, right, right, right, right),
  ([*Variant*], [*Params*], [*Val Loss*], [*Infer MB*], [*Train MB*], [*Ratio*], [*Tok/s*]),
  [1. Baseline Transformer 6L], [23.72M], [7.6268], [56.89], [292.15], [5.135×], [18,888],
  [2. Looped Blackboard 6L×2], [23.72M], [*7.6189*], [56.89], [226.48], [3.981×], [8,015],
  [3. Looped + EMA Slot], [23.73M], [7.6799], [56.91], [226.56], [3.981×], [7,738],
  [4. Looped + EMA + Ledger Triton], [23.73M], [7.7070], [56.91], [226.56], [3.981×], [5,639],
  [5. RAVEL-v0.7 Reversible Full], [23.73M], [7.7051], [57.72], [226.59], [*3.926×*], [7,926],
)

= Reproducibility & C++17 `librmr` Verification Audit

Running `python3 paper/data/check.py` (standard library only) validates all SHA-256 digests in `paper/data/SHA256SUMS` and asserts headline metrics across Tables 1–7. Table 7 summarizes all 7 passing C++17 invariant checks (`llama.cpp/vendor/librmr/tests/test_rmr.cpp`) and exact shared-weight reversible verification (`exp_v11_exact_reversible_proof.json`).

#icml_table(
  [*Table 7.* _Structured audit of zero-dependency C++17 `librmr` tests (7/7 PASS) and `v1.1` exact reversible backward equivalence._],
  (1.8fr, 1.4fr, 1.8fr),
  (left, left, left),
  ([*Invariant / Suite*], [*Subsystem*], [*Measured Verification Result*]),
  [FHRR VSA binding & unbind], [`librmr` Subsys. II], [Cross-ctx $|"cos"| = 0.0045$; unbind `1.0000`],
  [L0 CBR + $L_2$-> $L_0$ guard], [`librmr` Subsys. II], [$C=0.917, sigma=0.077$; $L_2$ refute blocked `rc=-2`],
  [Spectral-damped cycles], [`librmr` Subsys. II], [Convergent $C: 0.750 -> 0.299$ ($kappa=0.50, d_"max"=0.90$)],
  [`.rmr.wal` epoch rollback], [`librmr` Subsys. II], [Exact epoch restore to $C=0.750$],
  [Thm 1–2 ortho. projection], [`librmr` Subsys. I], [$chi: -1.000 -> -10^(-6)$, $p_i=0.078$, 2nd bound `4.9e-5`],
  [Prop 1 Procrustes $"SO"(32)$], [`librmr` Subsys. I], [`1.50 rad` drift Top-1 `0/8 -> 8/8`, `det=1.0000`, `4.26e-12`],
  [`v1.1` Deferred-CPU Rev. $R=2$], [`unsloth-ravel`], [FP32 `cos=1.000000` (`4.44e-7` err); BF16 `2.06%` vs `22.86%` stale],
  [Fused Triton Rev. + LOMO], [`unsloth-ravel`], [1.03B $R=1$: `262.9 -> 138.6 ms` (*1.90×*, `5.30×` infer, `1.053×` VRAM)],
)
