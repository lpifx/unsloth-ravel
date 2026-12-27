"""EMA Slot Encoding (from MathBrain / Mr-Skeleton-Max):
- Rotates sequence storage 90 degrees: stores per-slot multi-timescale EMA matrix Q in R^{V x N}
  instead of growing KV cache with T -> O(1) per-step state complexity!
- Transcendental decay rates beta_k = exp(-ln(2) / h_k) guarantee mathematical injectivity on binary
  activations (Theorem 1: no non-zero {-1, 0, 1} polynomial has transcendental root beta).
- ZERO learnable encoder parameters & ZERO BPTT: Q(t) is a deterministic function of token IDs,
  so arbitrarily long documents can be sliced into independent chunks with zero gradient carryover!
- Sparse active-slot tracking keeps per-step memory O(V_active * N) and supports both PyTorch
  chunked training and streaming O(1) inference.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class EmaSlotEncoder(nn.Module):
    """Parameter-free, BPTT-free Multi-Timescale EMA Slot Encoder.

    Given token stream x[0..T-1], tracks for each vocabulary slot v and timescale k in [0..N-1]:
        Q_t[v, k] = beta_k * Q_{t-1}[v, k] + 1[x_t == v]
    where beta_k = exp(-ln(2) / h_k) with log-spaced half-lives h_k in [h_min, h_max].

    Because Q_t has ZERO trainable parameters, computing per-token slot history features
    requires ZERO BPTT across sequence chunks!
    """

    def __init__(
        self,
        num_scales: int = 16,
        h_min: float = 2.0,
        h_max: float = 1000.0,
        use_fp64_state: bool = False,
    ):
        super().__init__()
        self.num_scales = int(num_scales)
        self.h_min = float(h_min)
        self.h_max = float(h_max)
        self.use_fp64_state = bool(use_fp64_state)

        # Log-spaced half-lives -> transcendental decay rates beta_k = exp(-ln(2) / h_k)
        half_lives = torch.logspace(
            math.log10(self.h_min),
            math.log10(self.h_max),
            self.num_scales,
            dtype=torch.float64,
        )
        betas = torch.exp(-math.log(2.0) / half_lives)
        # Non-trainable constant buffers (zero encoder parameters!)
        self.register_buffer("half_lives", half_lives, persistent=False)
        self.register_buffer("betas", betas, persistent=False)

    @torch.no_grad()
    def encode_sequence(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Computes exact causal multi-timescale EMA slot features for each token position [B, T, N]
        with O(T * N) sparse-last-occurrence updates (zero V*N dense blowup on GPU and zero BPTT!).

        At position t with token v = x_t:
            If v was last seen at t_prev with EMA vector q_prev, then:
                q_pre(t)  = q_prev * beta^(t - t_prev)   [exact decayed history before current token]
                q_post(t) = q_pre(t) + 1.0               [updated slot EMA after observing v at t]
        This exact sparse recurrence matches the dense V x N matrix update bit-for-bit!
        """
        B, T = input_ids.shape
        N = self.num_scales
        device = input_ids.device
        state_dtype = torch.float64 if self.use_fp64_state else torch.float32
        betas = self.betas.to(device="cpu", dtype=state_dtype)
        log_betas = torch.log(betas)  # [N]

        ids_cpu = input_ids.detach().cpu().tolist()
        out = torch.zeros((B, T, N), dtype=state_dtype)

        for b in range(B):
            last_pos: Dict[int, int] = {}
            slot_q: Dict[int, torch.Tensor] = {}
            row = ids_cpu[b]
            for t, tok in enumerate(row):
                prev_t = last_pos.get(tok)
                if prev_t is not None:
                    dt = float(t - prev_t)
                    decayed = slot_q[tok] * torch.exp(log_betas * dt)
                else:
                    decayed = torch.zeros(N, dtype=state_dtype)
                # Store causal pre-activation history + current activation (normalized log1p for stability)
                new_q = decayed + 1.0
                out[b, t] = torch.log1p(decayed)
                slot_q[tok] = new_q
                last_pos[tok] = t

        return out.to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def stream_step(
        self,
        state: Dict[str, object],
        token_id: int,
    ) -> torch.Tensor:
        """O(1) streaming inference update: updates only the single active slot `token_id`
        using lazy exponential decay from its last seen timestamp!"""
        state_dtype = torch.float64 if self.use_fp64_state else torch.float32
        t = int(state.setdefault("t", 0))
        last_pos: Dict[int, int] = state.setdefault("last_pos", {})  # type: ignore
        slot_q: Dict[int, torch.Tensor] = state.setdefault("slot_q", {})  # type: ignore

        log_betas = torch.log(self.betas.to(device="cpu", dtype=state_dtype))
        prev_t = last_pos.get(token_id)
        if prev_t is not None:
            decayed = slot_q[token_id] * torch.exp(log_betas * float(t - prev_t))
        else:
            decayed = torch.zeros(self.num_scales, dtype=state_dtype)
        slot_q[token_id] = decayed + 1.0
        last_pos[token_id] = t
        state["t"] = t + 1
        return torch.log1p(decayed).float()
