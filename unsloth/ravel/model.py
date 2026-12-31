"""Native RAVEL-Blackboard architecture (v0.6):
- Gated Multiplicative Looped Depth (SwiGLU / FiLM blackboard modulation, Sec 3.1)
- Reversible-compatible residual checkpointing (O(1) activation depth, Sec 3.1)
- Factorized Tied Vocabulary Embedding (Sec 3.2)
- Zero-Initialized Sentinel RMR Bridge (Sec 3.2)
- Sublinear KVM + Coherence-Adaptive Shrinkage Radius r_opt KV Cache (Sec 3.3)
- Chunked Cross-Entropy so logits [B, T, V] never spike VRAM
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class RavelBlackboardConfig:
    vocab_size: int = 32000
    d_model: int = 1536
    embed_factor_dim: int = 256      # Factorized tied vocab E << d_model (Sec 3.2)
    n_phys_layers: int = 4           # Physical blocks reused across loop_steps
    loop_steps: int = 4              # R rounds -> effective depth = n_phys_layers * loop_steps = 16
    n_heads: int = 12
    n_kv_heads: int = 4              # GQA
    d_ff: int = 4096
    blackboard_dim: int = 256        # Shared causal per-token blackboard b_t conditioning
    rmr_dim: int = 128               # librmr vector dimension
    rmr_bridge_layer: int = 2        # Physical block index where RMR bridge mounts
    max_seq_len: int = 4096
    rev_gamma: float = 0.75          # Invertible affine dual-stream gamma in [0, 1); >=1.0 => standard residual
    rev_alpha: float = 1.0           # Residual branch scaling alpha
    use_reversible: bool = True      # Use exact O(1)-activation reversible backward from reversible.py
    use_kq_norm: bool = True         # Learned per-head QK RMSNorm (matches llama.cpp attn_q_norm/attn_k_norm)
    kvm_window_size: int = 256
    kvm_sink_tokens: int = 4
    kvm_max_clusters: int = 64
    use_ledger_split_horizon: bool = False  # Opt-in Ledger Triton Split-Horizon (False => exact standard RoPE parity with C++)
    ledger_window: int = 128               # Local sliding window W for Ledger Last-Occurrence rule
    ledger_n_ref: float = 512.0            # Query-side LogN reference count N_ref
    use_folio_ssd_archive: bool = True     # Mount Folio SSD-backed sparse KV page archive
    use_ema_slot_encoding: bool = True     # Mount EMA Slot Encoding (transcendental beta, 0 encoder params, 0 BPTT)
    ema_num_scales: int = 16               # Multi-timescale EMA channels N
    ema_h_min: float = 2.0                 # Min half-life h_min
    ema_h_max: float = 1000.0              # Max half-life h_max
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    use_checkpointing: bool = True

    @classmethod
    def preset_1b_effective(cls, vocab_size: int = 32000) -> "RavelBlackboardConfig":
        """~260M physical params looped 4x -> ~1.04B effective depth capacity; <2.5GB VRAM train & infer."""
        return cls(
            vocab_size=vocab_size,
            d_model=2048,
            embed_factor_dim=256,
            n_phys_layers=4,
            loop_steps=4,
            n_heads=16,
            n_kv_heads=4,
            d_ff=5632,
            blackboard_dim=256,
            rmr_dim=128,
            rmr_bridge_layer=2,
            max_seq_len=4096,
            kvm_window_size=256,
            kvm_sink_tokens=4,
            kvm_max_clusters=64,
        )

    @classmethod
    def preset_1b_physical(cls, vocab_size: int = 32000) -> "RavelBlackboardConfig":
        """~1.00B physical parameters (BF16 = 2.0GB) with looped depth R=2 -> ~2.0B effective depth!
        Fits inside 4GB RTX 3050 Ti with TrainInferParityOptimizer (zero GPU optimizer states + hooked grad step)."""
        return cls(
            vocab_size=vocab_size,
            d_model=2048,
            embed_factor_dim=256,
            n_phys_layers=18,
            loop_steps=2,
            n_heads=16,
            n_kv_heads=4,
            d_ff=5632,
            blackboard_dim=256,
            rmr_dim=128,
            rmr_bridge_layer=9,
            max_seq_len=2048,
            kvm_window_size=256,
            kvm_sink_tokens=4,
            kvm_max_clusters=64,
        )

    @classmethod
    def preset_35m_falsification(cls, vocab_size: int = 32000) -> "RavelBlackboardConfig":
        """35M fast verification preset matching Section 9.3 Phase 3."""
        return cls(
            vocab_size=vocab_size,
            d_model=512,
            embed_factor_dim=128,
            n_phys_layers=4,
            loop_steps=3,
            n_heads=8,
            n_kv_heads=2,
            d_ff=1536,
            blackboard_dim=128,
            rmr_dim=128,
            rmr_bridge_layer=2,
            max_seq_len=2048,
        )

    def to_dict(self) -> Dict:
        return asdict(self)


try:
    from .triton_kernels import triton_rmsnorm as _triton_rmsnorm
    _HAS_TRITON_RMSNORM = True
except Exception:
    _HAS_TRITON_RMSNORM = False


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _HAS_TRITON_RMSNORM and x.is_cuda:
            return _triton_rmsnorm(x, self.weight, self.eps)
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _precompute_rope(head_dim: int, seq_len: int, theta: float, device: torch.device, dtype: torch.dtype):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos().to(dtype)[None, None, :, :], freqs.sin().to(dtype)[None, None, :, :]


class KvmAdaptiveCompressor:
    """Sublinear KVM + Coherence-Adaptive Shrinkage Radius r_opt (Sec 3.3)."""

    def __init__(self, max_clusters: int = 64, r0: float = 1.0):
        self.max_clusters = max_clusters
        self.r0 = r0

    @staticmethod
    def adaptive_shrink(values: torch.Tensor, r0: float = 1.0, eps: float = 1e-8) -> Tuple[torch.Tensor, float]:
        # values: [m, D]
        m = values.shape[0]
        mean_v = values.mean(dim=0)
        mean_norm = mean_v.norm(p=2)
        if m <= 1:
            r_opt = r0
        else:
            sigma2 = ((values - mean_v.unsqueeze(0)).pow(2).sum(dim=-1)).mean()
            r_opt = float(r0 * (mean_norm / torch.sqrt(mean_norm.pow(2) + sigma2 / m + eps)).item())
        hat_v = r_opt * (mean_v / (mean_norm + eps))
        return hat_v, r_opt


class RmrSentinelBridge(nn.Module):
    """Zero-initialized sentinel residual gate (Sec 3.2):
    h' = h + tanh(gamma) * W_o(v_t), gamma|_{t=0} = 0.
    Strictly equivalent to memory-free backbone when empty or at init.
    """

    def __init__(self, rmr_dim: int, d_model: int):
        super().__init__()
        self.proj = nn.Linear(rmr_dim, d_model, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.proj.weight, std=0.02)

    def forward(self, h: torch.Tensor, rmr_v_in: Optional[torch.Tensor]) -> torch.Tensor:
        if rmr_v_in is None:
            return h
        # rmr_v_in: [B, rmr_dim] or [B, T, rmr_dim]
        if rmr_v_in.dim() == 2:
            rmr_v_in = rmr_v_in.unsqueeze(1)
        gate = torch.tanh(self.gamma).to(h.dtype)
        return h + gate * self.proj(rmr_v_in.to(h.dtype))


class GatedBlackboardAttention(nn.Module):
    """GQA + QK-Norm + Split-Horizon (NoPE content + RoPE position) with REAL Ledger Triton Kernel."""

    def __init__(self, cfg: RavelBlackboardConfig):
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        # Per-head distance damping half-lives tau_h for Ledger Split-Horizon Scoring
        tau_vals = torch.logspace(math.log10(16.0), math.log10(256.0), cfg.n_heads)
        self.register_buffer("ledger_tau", tau_vals.float(), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        ledger_index=None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim)
        if getattr(self.cfg, "use_kq_norm", True):
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Split-Horizon: NoPE content half [0:D/2] stays distance-invariant; RoPE half [D/2:D] gets rotary position
        half = self.head_dim // 2
        if ledger_index is not None and self.cfg.use_ledger_split_horizon and q.is_cuda:
            from .ledger_folio_kv import HAS_LEDGER_TRITON, ledger_split_horizon_attn
            if HAS_LEDGER_TRITON and q.dtype == torch.bfloat16 and (self.head_dim % 2 == 0):
                q_c, q_p = q[..., :half], q[..., half:]
                k_c, k_p = k[..., :half], k[..., half:]
                # Rotate only the positional half (Split-Horizon!)
                cos_h = cos[:, :, :T, : half // 2]
                sin_h = sin[:, :, :T, : half // 2]
                q_p = _apply_rope(q_p, cos_h, sin_h)
                k_p = _apply_rope(k_p, cos_h, sin_h)
                q_sh = torch.cat([q_c, q_p], dim=-1)
                k_sh = torch.cat([k_c, k_p], dim=-1)
                if self.n_rep > 1:
                    k_sh = k_sh.repeat_interleave(self.n_rep, dim=1)
                    v_sh = v.repeat_interleave(self.n_rep, dim=1)
                else:
                    v_sh = v
                # Ledger Triton kernel expects [B, L, H, D]
                out = ledger_split_horizon_attn(
                    q_sh.transpose(1, 2).contiguous(),
                    k_sh.transpose(1, 2).contiguous(),
                    v_sh.transpose(1, 2).contiguous(),
                    1.0 / math.sqrt(self.head_dim),
                    ledger_index,
                    self.ledger_tau,
                    n_ref=self.cfg.ledger_n_ref,
                )
                return self.o_proj(out.reshape(B, T, -1))

        q = _apply_rope(q, cos[:, :, :T, :], sin[:, :, :T, :])
        k = _apply_rope(k, cos[:, :, :T, :], sin[:, :, :T, :])

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, -1))


class GatedMultiplicativeFFN(nn.Module):
    """SwiGLU FFN with optional FiLM/Multiplicative Blackboard Conditioning (Sec 3.1)."""

    def __init__(self, cfg: RavelBlackboardConfig):
        super().__init__()
        self.w_u = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_g = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_bb = nn.Linear(cfg.blackboard_dim, cfg.d_ff, bias=False) if cfg.blackboard_dim > 0 else None
        self.w_o = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        if self.w_bb is not None:
            nn.init.zeros_(self.w_bb.weight)

    def forward(self, x: torch.Tensor, blackboard: Optional[torch.Tensor]) -> torch.Tensor:
        u = self.w_u(x)
        g_in = self.w_g(x)
        if self.w_bb is not None and blackboard is not None:
            g_in = g_in + self.w_bb(blackboard)
        return self.w_o(u * F.silu(g_in))


class RavelPhysicalBlock(nn.Module):
    """Physical transformer block with multiplicative blackboard gating & optional reversible dual-stream."""

    def __init__(self, cfg: RavelBlackboardConfig):
        super().__init__()
        self.cfg = cfg
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = GatedBlackboardAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.ffn = GatedMultiplicativeFFN(cfg)
        from .reversible import ReversibleRavelBlock
        self._rev_block = ReversibleRavelBlock(
            self.norm1,
            self.attn,
            self.norm2,
            self.ffn,
            alpha=getattr(cfg, "rev_alpha", 1.0),
            gamma=getattr(cfg, "rev_gamma", 0.75),
        )

    def forward_dual(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        blackboard: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        ledger_index=None,
        parity_state=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._rev_block(
            x1, x2, blackboard, cos, sin, ledger_index=ledger_index, parity_state=parity_state
        )

    def forward(
        self,
        x: torch.Tensor,
        blackboard: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        ledger_index=None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, ledger_index=ledger_index)
        x = x + self.ffn(self.norm2(x), blackboard)
        return x


def chunked_cross_entropy(
    hidden_states: torch.Tensor,
    embed_up_weight: torch.Tensor,
    embed_tok_weight: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 64,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Memory-optimal chunked factorized Cross-Entropy loss:
    Never materializes full [B, T, V] logits in VRAM!
    hidden: [B, T, d_model] -> proj [B, T, E] -> chunked matmul [chunk, V].
    """
    shift_h = hidden_states[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous().view(-1)
    flat_h = shift_h.view(-1, shift_h.shape[-1])
    total_valid = (shift_labels != ignore_index).sum().clamp(min=1)

    # Project hidden -> low-rank E first (tiny memory!)
    # embed_up_weight is [d_model, E] (from nn.Linear(E, d_model))
    loss_acc = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
    n_tok = flat_h.shape[0]
    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        h_chunk = flat_h[start:end]
        y_chunk = shift_labels[start:end]
        if (y_chunk != ignore_index).any():
            e_chunk = F.linear(h_chunk, embed_up_weight.t())  # [c, E]
            logits_chunk = F.linear(e_chunk, embed_tok_weight)  # [c, V]
            chunk_loss = F.cross_entropy(
                logits_chunk.float(),
                y_chunk,
                ignore_index=ignore_index,
                reduction="sum",
            )
            loss_acc = loss_acc + chunk_loss
    return loss_acc / total_valid.float()


class RavelBlackboardForCausalLM(nn.Module):
    """Full RAVEL-Blackboard v0.6 Causal LM."""

    def __init__(self, cfg: RavelBlackboardConfig):
        super().__init__()
        self.cfg = cfg
        # Factorized Tied Vocabulary (Sec 3.2): V x E -> E x d_model
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.embed_factor_dim)
        self.emb_up = nn.Linear(cfg.embed_factor_dim, cfg.d_model, bias=False)

        # EMA Slot Encoding (MathBrain): zero-param, zero-BPTT multi-timescale transcendental EMA
        if cfg.use_ema_slot_encoding:
            from .ema_slot_encoder import EmaSlotEncoder
            self.ema_encoder = EmaSlotEncoder(
                num_scales=cfg.ema_num_scales,
                h_min=getattr(cfg, "ema_h_min", 2.0),
                h_max=cfg.ema_h_max,
            )
            self.ema_proj = nn.Linear(cfg.ema_num_scales, cfg.d_model, bias=False)
            nn.init.zeros_(self.ema_proj.weight)
        else:
            self.ema_encoder = None
            self.ema_proj = None

        # Shared Blackboard state update across loop rounds R (None when blackboard_dim == 0)
        if cfg.blackboard_dim > 0:
            self.round_emb = nn.Embedding(max(16, cfg.loop_steps), cfg.blackboard_dim)
            self.bb_update = nn.Linear(cfg.d_model, cfg.blackboard_dim, bias=False)
            self.bb_norm = RMSNorm(cfg.blackboard_dim, eps=cfg.rms_norm_eps)
        else:
            self.round_emb = None
            self.bb_update = None
            self.bb_norm = None

        self.blocks = nn.ModuleList([RavelPhysicalBlock(cfg) for _ in range(cfg.n_phys_layers)])
        self.rmr_bridge = RmrSentinelBridge(cfg.rmr_dim, cfg.d_model)
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

        self._init_weights()

    def _init_weights(self):
        std = 0.02
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m is self.rmr_bridge.proj:
                    continue
                nn.init.normal_(m.weight, mean=0.0, std=std)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=std)
        # Re-zero blackboard residual gates so round 0 starts clean
        for blk in self.blocks:
            if blk.ffn.w_bb is not None:
                nn.init.zeros_(blk.ffn.w_bb.weight)

    def parameter_counts(self) -> Dict[str, int]:
        phys_total = sum(p.numel() for p in self.parameters())
        block_params = sum(p.numel() for p in self.blocks.parameters())
        eff_total = phys_total + block_params * max(0, self.cfg.loop_steps - 1)
        return {
            "physical_params": phys_total,
            "effective_looped_params": eff_total,
            "n_phys_layers": self.cfg.n_phys_layers,
            "loop_steps": self.cfg.loop_steps,
            "effective_layers": self.cfg.n_phys_layers * self.cfg.loop_steps,
        }

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        rmr_v_in: Optional[torch.Tensor] = None,
        parity_state=None,
    ) -> torch.Tensor:
        """Exact computation graph unified 1:1 with C++ `llama.cpp/src/models/ravel.cpp`:
        - Factorized tied token embedding + optional causal EMA Slot Encoding
        - Strictly causal per-token Blackboard state across loop rounds r = 0..R-1 (zero future leakage!)
        - True O(1)-activation reversible dual-stream coupling (rev_gamma, rev_alpha) via reversible.py
        - Unified stream merge: 0.5 * (x1 + x2) for rev_gamma < 1.0, x2 for rev_gamma >= 1.0
        """
        B, T = input_ids.shape
        device = input_ids.device
        h = self.emb_up(self.tok_emb(input_ids))
        if self.ema_encoder is not None and self.ema_proj is not None:
            ema_feats = self.ema_encoder.encode_sequence(input_ids).to(dtype=h.dtype)
            h = h + self.ema_proj(ema_feats)
        cos, sin = _precompute_rope(
            self.cfg.d_model // self.cfg.n_heads,
            T,
            self.cfg.rope_theta,
            device=device,
            dtype=h.dtype,
        )

        ledger_index = None
        if self.cfg.use_ledger_split_horizon and input_ids.is_cuda and h.dtype == torch.bfloat16:
            from .ledger_folio_kv import build_ledger_index
            ledger_index = build_ledger_index(input_ids, window=self.cfg.ledger_window)

        rev_gamma = float(getattr(self.cfg, "rev_gamma", 0.75))
        use_rev = bool(getattr(self.cfg, "use_reversible", True)) and (rev_gamma < 1.0)
        x1 = h
        x2 = h
        bb = None

        has_bb = (
            self.cfg.blackboard_dim > 0
            and self.round_emb is not None
            and self.bb_norm is not None
            and self.bb_update is not None
        )

        for r in range(self.cfg.loop_steps):
            if has_bb:
                r_emb = self.round_emb.weight[r].to(dtype=h.dtype).view(1, 1, -1)
                if r == 0:
                    # Round 0: bb = bb_norm(0 + round_emb[0]) -> [1, 1, bb_dim]
                    bb = self.bb_norm(r_emb)
                else:
                    # Strictly causal per-token relay from previous round (matches ravel.cpp bit-for-bit!)
                    h_round = 0.5 * (x1 + x2) if use_rev else x2
                    bb = self.bb_norm(self.bb_update(h_round) + bb)
                    bb = self.bb_norm(bb + r_emb)
            else:
                bb = None

            for idx, blk in enumerate(self.blocks):
                if use_rev:
                    x1, x2 = blk.forward_dual(
                        x1, x2, bb, cos, sin, ledger_index=ledger_index, parity_state=parity_state
                    )
                    if idx == self.cfg.rmr_bridge_layer and rmr_v_in is not None:
                        x2 = self.rmr_bridge(x2, rmr_v_in)
                else:
                    if self.cfg.use_checkpointing and self.training and x2.requires_grad:
                        x2 = checkpoint(
                            lambda _h, _bb, _c, _s, _blk=blk: _blk(_h, _bb, _c, _s, ledger_index=ledger_index),
                            x2, bb, cos, sin, use_reentrant=False,
                        )
                    else:
                        x2 = blk(x2, bb, cos, sin, ledger_index=ledger_index)
                    if idx == self.cfg.rmr_bridge_layer and rmr_v_in is not None:
                        x2 = self.rmr_bridge(x2, rmr_v_in)
                    x1 = x2

        merged = 0.5 * (x1 + x2) if use_rev else x2
        return self.final_norm(merged)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        rmr_v_in: Optional[torch.Tensor] = None,
        chunk_size: int = 64,
        parity_state=None,
    ) -> Dict[str, torch.Tensor]:
        h = self.forward_hidden(input_ids, rmr_v_in=rmr_v_in, parity_state=parity_state)
        out: Dict[str, torch.Tensor] = {"hidden_states": h}
        if labels is not None:
            out["loss"] = chunked_cross_entropy(
                h, self.emb_up.weight, self.tok_emb.weight, labels, chunk_size=chunk_size
            )
        else:
            e = F.linear(h, self.emb_up.weight.t())
            out["logits"] = F.linear(e, self.tok_emb.weight)
        return out

    @torch.no_grad()
    def generate_simple(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.7,
        rmr_v_in: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.eval()
        cur = input_ids
        for _ in range(max_new_tokens):
            ctx = cur[:, -self.cfg.max_seq_len :]
            logits = self.forward(ctx, rmr_v_in=rmr_v_in)["logits"][:, -1, :]
            if temperature <= 1e-4:
                next_tok = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits.float() / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            cur = torch.cat([cur, next_tok], dim=-1)
        return cur
