"""True Mathematical Reversible Coupling Block + Zero-Grad In-Backward Parity Engine (RAVEL-v0.8).

Supports general Invertible Affine Dual-Stream Coupling for ANY gamma in [0.0, 1.0) and alpha > 0:
    y1 = (1 - gamma) * x1 + gamma * x2 + alpha * F(x2)
    y2 = (1 - gamma) * x2 + gamma * y1 + alpha * G(y1, bb)

Analytical Exact Inverse (det(J) = (1 - gamma)^2 != 0):
    x2 = (y2 - gamma * y1 - alpha * G(y1, bb)) / (1 - gamma)
    x1 = (y1 - gamma * x2 - alpha * F(x2))     / (1 - gamma)

Used uniformly by:
- `RavelBlackboardForCausalLM` (`unsloth/ravel/model.py`)
- HF Studio RAVEL Trainer (`studio/backend/core/training/ravel_trainer.py`) via `reversible_hf_dual_layer_apply`
- C++ `llama.cpp` native `LLM_ARCH_RAVEL` (`src/models/ravel.cpp`)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Set, Tuple

import torch
import torch.nn as nn

try:
    from .triton_kernels import (
        triton_fused_lomo_sgd_step,
        triton_reversible_fwd,
        triton_reversible_inv,
    )
    HAS_RAVEL_TRITON = True
except Exception:
    HAS_RAVEL_TRITON = False


class InBackwardParityState:
    """Shared lightweight controller passed into reversible blocks during zero-grad parity training.

    Exact Shared-Weight Guarantee (v1.1+):
    - For unshared parameters (loop_steps == 1, single backward visit), updates `param.data`
      immediately on GPU and frees the gradient (0 extra GPU VRAM, 0 Host RAM).
    - For weight-tied looped parameters (loop_steps == R > 1), accumulates each loop's exact
      gradient into a Host-CPU buffer without mutating GPU `param.data` during rounds r=R..2,
      guaranteeing exact unmodified weights for reversible reconstruction and bit-exact
      equivalence to standard BPTT. Only on the final visit (r=1) is the exact summed gradient
      applied to `param.data` and the CPU accumulator freed.
    """

    def __init__(
        self,
        lr: float = 2e-4,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        mode: str = "fused_lomo_sgd",  # "fused_lomo_sgd" | "cpu_adamw"
        exact_shared_weights: bool = True,
        accum_dtype: torch.dtype = torch.float32,
        use_triton: bool = True,
    ):
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm)
        self.mode = mode
        self.exact_shared_weights = bool(exact_shared_weights)
        self.accum_dtype = accum_dtype
        self.use_triton = bool(use_triton) and HAS_RAVEL_TRITON
        self.step = 1
        self.enabled = False
        self._cpu_m: Dict[int, torch.Tensor] = {}
        self._cpu_v: Dict[int, torch.Tensor] = {}
        self._pending_uses: Dict[int, int] = {}
        self._total_uses: Dict[int, int] = {}
        self._cpu_grad_accum: Dict[int, torch.Tensor] = {}

    def begin_step(self) -> None:
        self._pending_uses.clear()
        self._total_uses.clear()
        self._cpu_grad_accum.clear()

    def register_forward_use(self, param: torch.Tensor) -> None:
        if not self.enabled or not param.requires_grad:
            return
        pid = id(param)
        self._pending_uses[pid] = self._pending_uses.get(pid, 0) + 1
        self._total_uses[pid] = self._total_uses.get(pid, 0) + 1

    def finalize_step(self) -> None:
        self._pending_uses.clear()
        self._total_uses.clear()
        self._cpu_grad_accum.clear()

    @torch.no_grad()
    def _apply_final_grad(self, param: torch.Tensor, grad_f32_or_gpu: torch.Tensor) -> None:
        if self.mode == "fused_lomo_sgd" and self.use_triton and param.is_cuda:
            g_dev = (
                grad_f32_or_gpu
                if grad_f32_or_gpu.device == param.device
                else grad_f32_or_gpu.to(device=param.device, dtype=param.dtype, non_blocking=True)
            )
            triton_fused_lomo_sgd_step(
                param, g_dev,
                lr=self.lr,
                weight_decay=self.weight_decay,
                max_grad_norm=self.max_grad_norm,
            )
            return

        gnorm = grad_f32_or_gpu.float().norm(2)
        if not torch.isfinite(gnorm):
            return
        if self.max_grad_norm > 0.0 and gnorm > self.max_grad_norm:
            scale = float(self.max_grad_norm / (gnorm + 1e-6))
            grad_f32_or_gpu = grad_f32_or_gpu * scale

        if self.mode == "fused_lomo_sgd":
            if self.weight_decay > 0.0 and param.ndim >= 2:
                param.data.mul_(1.0 - self.lr * self.weight_decay)
            upd = grad_f32_or_gpu.to(device=param.device, dtype=param.dtype)
            param.data.add_(upd, alpha=-self.lr)
        else:
            pid = id(param)
            if pid not in self._cpu_m:
                self._cpu_m[pid] = torch.zeros(param.shape, dtype=torch.bfloat16, device="cpu")
                self._cpu_v[pid] = torch.zeros(param.shape, dtype=torch.bfloat16, device="cpu")
            g_cpu = grad_f32_or_gpu.detach().float().cpu()
            m = self._cpu_m[pid].float().mul_(0.9).add_(g_cpu, alpha=0.1)
            v = self._cpu_v[pid].float().mul_(0.999).addcmul_(g_cpu, g_cpu, value=0.001)
            self._cpu_m[pid].copy_(m.to(torch.bfloat16))
            self._cpu_v[pid].copy_(v.to(torch.bfloat16))
            t = max(1, self.step)
            step_sz = self.lr / (1.0 - 0.9 ** t)
            denom = (v.sqrt() / math.sqrt(1.0 - 0.999 ** t)).add_(1e-8)
            upd = (m / denom).mul_(-step_sz)
            if self.weight_decay > 0.0 and param.ndim >= 2:
                param.data.mul_(1.0 - self.lr * self.weight_decay)
            param.data.add_(upd.to(device=param.device, dtype=param.dtype))

    @torch.no_grad()
    def apply_param_grad(self, param: torch.Tensor, grad: Optional[torch.Tensor]) -> None:
        if grad is None or not self.enabled:
            return
        pid = id(param)
        total_u = self._total_uses.get(pid, 1)
        if self.exact_shared_weights and total_u > 1:
            rem = self._pending_uses.get(pid, 1) - 1
            self._pending_uses[pid] = rem
            g_cpu = grad.detach().to(device="cpu", dtype=self.accum_dtype)
            if pid in self._cpu_grad_accum:
                self._cpu_grad_accum[pid].add_(g_cpu)
            else:
                self._cpu_grad_accum[pid] = g_cpu
            if rem > 0:
                return
            full_grad = self._cpu_grad_accum.pop(pid)
            self._apply_final_grad(param, full_grad)
            return

        self._apply_final_grad(param, grad)


def _rev_fwd(x_self: torch.Tensor, x_partner: torch.Tensor, delta: torch.Tensor, alpha: float, gamma: float, use_triton: bool) -> torch.Tensor:
    if use_triton:
        return triton_reversible_fwd(x_self, x_partner, delta, alpha=alpha, gamma=gamma)
    if gamma != 0.0:
        return (1.0 - gamma) * x_self + gamma * x_partner + alpha * delta
    return x_self + alpha * delta


def _rev_inv(y_self: torch.Tensor, y_partner: torch.Tensor, delta: torch.Tensor, alpha: float, gamma: float, use_triton: bool) -> torch.Tensor:
    if use_triton:
        return triton_reversible_inv(y_self, y_partner, delta, alpha=alpha, gamma=gamma)
    if gamma != 0.0:
        return (y_self - gamma * y_partner - alpha * delta) / (1.0 - gamma)
    return y_self - alpha * delta


class _ReversibleCouplingFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x1: torch.Tensor,
        x2: torch.Tensor,
        blackboard: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        f_module: nn.Module,
        g_module: nn.Module,
        alpha: float,
        gamma: float,
        ledger_index,
        parity_state: Optional[InBackwardParityState],
        *params,
    ):
        if gamma >= 1.0 or gamma < 0.0:
            raise ValueError(f"Reversible coupling requires 0.0 <= gamma < 1.0, got {gamma}")

        ctx.f_module = f_module
        ctx.g_module = g_module
        ctx.alpha = float(alpha)
        ctx.gamma = float(gamma)
        ctx.ledger_index = ledger_index
        ctx.parity_state = parity_state
        ctx.n_params = len(params)

        if parity_state is not None and parity_state.enabled:
            for p in f_module.parameters():
                parity_state.register_forward_use(p)
            for p in g_module.parameters():
                parity_state.register_forward_use(p)

        use_triton_rev = HAS_RAVEL_TRITON and x1.is_cuda and (parity_state is None or parity_state.use_triton)
        with torch.no_grad():
            f_out = f_module(x2, cos, sin, ledger_index=ledger_index)
            y1 = _rev_fwd(x1, x2, f_out, alpha=ctx.alpha, gamma=ctx.gamma, use_triton=use_triton_rev)
            g_out = g_module(y1, blackboard)
            y2 = _rev_fwd(x2, y1, g_out, alpha=ctx.alpha, gamma=ctx.gamma, use_triton=use_triton_rev)

        # Save ONLY outputs (y1, y2) and lightweight conditioning — NEVER save F/G internal activations!
        bb_save = blackboard.detach() if blackboard is not None else torch.empty(0, device=y1.device, dtype=y1.dtype)
        ctx.has_bb = blackboard is not None
        ctx.save_for_backward(y1.detach(), y2.detach(), bb_save, cos, sin)
        return y1, y2

    @staticmethod
    def backward(ctx, dy1: torch.Tensor, dy2: torch.Tensor):
        y1, y2, bb_saved, cos, sin = ctx.saved_tensors
        blackboard = bb_saved if ctx.has_bb else None
        f_module = ctx.f_module
        g_module = ctx.g_module
        alpha = ctx.alpha
        gamma = ctx.gamma
        ledger_index = ctx.ledger_index
        parity_state = ctx.parity_state
        zero_grad_mode = (parity_state is not None and parity_state.enabled)
        use_triton_rev = HAS_RAVEL_TRITON and y1.is_cuda and (parity_state is None or parity_state.use_triton)

        # 1. Analytically reconstruct x2 from (y2, y1) and compute G grads
        y1_req = y1.detach().requires_grad_(True)
        bb_needs_grad = bool(ctx.has_bb and ctx.needs_input_grad[2])
        bb_req = blackboard.detach().requires_grad_(bb_needs_grad) if ctx.has_bb else None
        with torch.enable_grad():
            g_out = g_module(y1_req, bb_req)
            g_scaled = g_out if alpha == 1.0 else (alpha * g_out)
        with torch.no_grad():
            x2 = _rev_inv(y2, y1, g_out.detach(), alpha=alpha, gamma=gamma, use_triton=use_triton_rev)

        g_all = list(g_module.parameters())
        g_req = [p for p in g_all if p.requires_grad]
        g_targets = [y1_req] + ([bb_req] if bb_needs_grad else []) + g_req
        grads_g = torch.autograd.grad(
            g_scaled,
            g_targets,
            grad_outputs=dy2,
            retain_graph=False,
            allow_unused=True,
        )
        grad_g_y1 = grads_g[0]
        idx_off = 1
        dbb = grads_g[1] if bb_needs_grad else None
        if bb_needs_grad:
            idx_off = 2

        # Exact affine chain rule: y2 = (1-g)*x2 + g*y1 + alpha*G(y1, bb)
        dy1_total = dy1 + (gamma * dy2 if gamma != 0.0 else 0.0)
        if grad_g_y1 is not None:
            dy1_total = dy1_total + grad_g_y1

        g_req_iter = iter(grads_g[idx_off:])
        g_param_grads = tuple(next(g_req_iter) if p.requires_grad else None for p in g_all)

        if zero_grad_mode:
            for p, g in zip(g_all, g_param_grads):
                parity_state.apply_param_grad(p, g)
            g_param_grads = tuple(None for _ in g_all)

        del g_out, g_scaled, y1_req, bb_req, grads_g

        # 2. Analytically reconstruct x1 from (y1, x2) and compute F grads
        x2_req = x2.detach().requires_grad_(True)
        with torch.enable_grad():
            f_out = f_module(x2_req, cos, sin, ledger_index=ledger_index)
            f_scaled = f_out if alpha == 1.0 else (alpha * f_out)

        f_all = list(f_module.parameters())
        f_req = [p for p in f_all if p.requires_grad]
        grads_f = torch.autograd.grad(
            f_scaled,
            [x2_req] + f_req,
            grad_outputs=dy1_total,
            retain_graph=False,
            allow_unused=True,
        )
        grad_f_x2 = grads_f[0]

        # Exact affine chain rule: y1 = (1-g)*x1 + g*x2 + alpha*F(x2)
        dx1 = (1.0 - gamma) * dy1_total if gamma != 0.0 else dy1_total
        dx2 = ((1.0 - gamma) * dy2 if gamma != 0.0 else dy2) + (gamma * dy1_total if gamma != 0.0 else 0.0)
        if grad_f_x2 is not None:
            dx2 = dx2 + grad_f_x2

        f_req_iter = iter(grads_f[1:])
        f_param_grads = tuple(next(f_req_iter) if p.requires_grad else None for p in f_all)

        if zero_grad_mode:
            for p, g in zip(f_all, f_param_grads):
                parity_state.apply_param_grad(p, g)
            f_param_grads = tuple(None for _ in f_all)

        del f_out, f_scaled, x2_req, grads_f

        return (
            dx1,
            dx2,
            dbb,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            *f_param_grads,
            *g_param_grads,
        )


class ReversibleHalfAttention(nn.Module):
    def __init__(self, norm: nn.Module, attn: nn.Module):
        super().__init__()
        self.norm = norm
        self.attn = attn

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ledger_index=None) -> torch.Tensor:
        return self.attn(self.norm(x), cos, sin, ledger_index=ledger_index)


class ReversibleHalfFFN(nn.Module):
    def __init__(self, norm: nn.Module, ffn: nn.Module):
        super().__init__()
        self.norm = norm
        self.ffn = ffn

    def forward(self, x: torch.Tensor, blackboard: torch.Tensor) -> torch.Tensor:
        return self.ffn(self.norm(x), blackboard)


class ReversibleRavelBlock(nn.Module):
    """O(1)-activation mathematically reversible RAVEL block with arbitrary gamma in [0, 1)."""

    def __init__(
        self,
        norm1: nn.Module,
        attn: nn.Module,
        norm2: nn.Module,
        ffn: nn.Module,
        alpha: float = 1.0,
        gamma: float = 0.75,
    ):
        super().__init__()
        self.f_mod = ReversibleHalfAttention(norm1, attn)
        self.g_mod = ReversibleHalfFFN(norm2, ffn)
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        blackboard: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        ledger_index=None,
        parity_state: Optional[InBackwardParityState] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.training or self.gamma >= 1.0:
            use_triton = HAS_RAVEL_TRITON and x1.is_cuda and self.gamma < 1.0
            f_out = self.f_mod(x2, cos, sin, ledger_index=ledger_index)
            if self.gamma >= 1.0:
                y1 = x2 + self.alpha * f_out
                g_out = self.g_mod(y1, blackboard)
                y2 = y1 + self.alpha * g_out
            else:
                y1 = _rev_fwd(x1, x2, f_out, alpha=self.alpha, gamma=self.gamma, use_triton=use_triton)
                g_out = self.g_mod(y1, blackboard)
                y2 = _rev_fwd(x2, y1, g_out, alpha=self.alpha, gamma=self.gamma, use_triton=use_triton)
            return y1, y2
        params = list(self.f_mod.parameters()) + list(self.g_mod.parameters())
        return _ReversibleCouplingFn.apply(
            x1, x2, blackboard, cos, sin, self.f_mod, self.g_mod,
            self.alpha, self.gamma, ledger_index, parity_state, *params
        )


def _call_hf_mixer(
    layer: nn.Module,
    mixer: Optional[nn.Module],
    mixer_params: Set[str],
    x: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    h_in = layer.input_layernorm(x)
    if mixer is None:
        return torch.zeros_like(x)
    kw: Dict[str, Any] = {"hidden_states": h_in}
    if "attention_mask" in mixer_params:
        kw["attention_mask"] = attention_mask
    if "position_ids" in mixer_params:
        kw["position_ids"] = position_ids
    if "position_embeddings" in mixer_params:
        kw["position_embeddings"] = position_embeddings
    if "use_cache" in mixer_params:
        kw["use_cache"] = False
    out = mixer(**kw)
    return out[0] if isinstance(out, tuple) else out


class _ReversibleHfDualLayerFn(torch.autograd.Function):
    """True O(1)-activation reversible backward for HuggingFace decoder layers (Qwen2/3/3.5/Llama/Mistral).

    Replaces generic `grad_checkpoint` in `ravel_trainer.py` Mode A with exact analytical
    invertible affine reconstruction:
        x2 = (y2 - gamma * y1 - alpha * FFN(Norm(y1)))  / (1 - gamma)
        x1 = (y1 - gamma * x2 - alpha * Mixer(Norm(x2))) / (1 - gamma)
    """

    @staticmethod
    def forward(
        ctx,
        x1: torch.Tensor,
        x2: torch.Tensor,
        layer: nn.Module,
        mixer: Optional[nn.Module],
        mixer_params: Set[str],
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
        rev_gamma: float,
        rev_alpha: float,
        parity_state: Optional[InBackwardParityState],
        *params,
    ):
        ctx.layer = layer
        ctx.mixer = mixer
        ctx.mixer_params = mixer_params
        ctx.attention_mask = attention_mask
        ctx.position_ids = position_ids
        ctx.position_embeddings = position_embeddings
        ctx.rev_gamma = float(rev_gamma)
        ctx.rev_alpha = float(rev_alpha)
        ctx.parity_state = parity_state

        if parity_state is not None and parity_state.enabled:
            for p in params:
                parity_state.register_forward_use(p)

        use_triton = HAS_RAVEL_TRITON and x1.is_cuda and (parity_state is None or parity_state.use_triton)
        with torch.no_grad():
            attn_delta = _call_hf_mixer(
                layer, mixer, mixer_params, x2, attention_mask, position_ids, position_embeddings
            )
            y1 = _rev_fwd(x1, x2, attn_delta, alpha=ctx.rev_alpha, gamma=ctx.rev_gamma, use_triton=use_triton)
            ffn_delta = layer.mlp(layer.post_attention_layernorm(y1))
            y2 = _rev_fwd(x2, y1, ffn_delta, alpha=ctx.rev_alpha, gamma=ctx.rev_gamma, use_triton=use_triton)

        ctx.save_for_backward(y1.detach(), y2.detach())
        return y1, y2

    @staticmethod
    def backward(ctx, dy1: torch.Tensor, dy2: torch.Tensor):
        y1, y2 = ctx.saved_tensors
        layer = ctx.layer
        mixer = ctx.mixer
        mixer_params = ctx.mixer_params
        gamma = ctx.rev_gamma
        alpha = ctx.rev_alpha
        parity_state = ctx.parity_state
        zero_grad_mode = (parity_state is not None and parity_state.enabled)
        use_triton = HAS_RAVEL_TRITON and y1.is_cuda and (parity_state is None or parity_state.use_triton)

        # Partition parameters matching forward registration order: [attn_params..., ffn_params...]
        attn_params = list(layer.input_layernorm.parameters()) + (list(mixer.parameters()) if mixer is not None else [])
        ffn_params = list(layer.post_attention_layernorm.parameters()) + list(layer.mlp.parameters())

        # 1. Reconstruct x2 analytically and compute FFN grads
        y1_req = y1.detach().requires_grad_(True)
        with torch.enable_grad():
            ffn_delta = layer.mlp(layer.post_attention_layernorm(y1_req))
            ffn_scaled = ffn_delta if alpha == 1.0 else (alpha * ffn_delta)
        with torch.no_grad():
            x2 = _rev_inv(y2, y1, ffn_delta.detach(), alpha=alpha, gamma=gamma, use_triton=use_triton)

        ffn_req = [p for p in ffn_params if p.requires_grad]
        grads_ffn = torch.autograd.grad(
            ffn_scaled, [y1_req] + ffn_req, grad_outputs=dy2, retain_graph=False, allow_unused=True
        )
        dy1_total = dy1 + (gamma * dy2 if gamma != 0.0 else 0.0)
        if grads_ffn[0] is not None:
            dy1_total = dy1_total + grads_ffn[0]
        ffn_iter = iter(grads_ffn[1:])
        ffn_pgrads = tuple(next(ffn_iter) if p.requires_grad else None for p in ffn_params)

        if zero_grad_mode:
            for p, g in zip(ffn_params, ffn_pgrads):
                parity_state.apply_param_grad(p, g)
            ffn_pgrads = tuple(None for _ in ffn_params)

        del ffn_delta, ffn_scaled, y1_req, grads_ffn

        # 2. Reconstruct x1 analytically and compute Mixer/Attn grads
        x2_req = x2.detach().requires_grad_(True)
        with torch.enable_grad():
            attn_delta = _call_hf_mixer(
                layer, mixer, mixer_params, x2_req,
                ctx.attention_mask, ctx.position_ids, ctx.position_embeddings,
            )
            attn_scaled = attn_delta if alpha == 1.0 else (alpha * attn_delta)

        attn_req = [p for p in attn_params if p.requires_grad]
        grads_attn = torch.autograd.grad(
            attn_scaled, [x2_req] + attn_req, grad_outputs=dy1_total, retain_graph=False, allow_unused=True
        )
        dx1 = (1.0 - gamma) * dy1_total if gamma != 0.0 else dy1_total
        dx2 = ((1.0 - gamma) * dy2 if gamma != 0.0 else dy2) + (gamma * dy1_total if gamma != 0.0 else 0.0)
        if grads_attn[0] is not None:
            dx2 = dx2 + grads_attn[0]
        attn_iter = iter(grads_attn[1:])
        attn_pgrads = tuple(next(attn_iter) if p.requires_grad else None for p in attn_params)

        if zero_grad_mode:
            for p, g in zip(attn_params, attn_pgrads):
                parity_state.apply_param_grad(p, g)
            attn_pgrads = tuple(None for _ in attn_params)

        del attn_delta, attn_scaled, x2_req, grads_attn

        return (
            dx1, dx2,
            None, None, None, None, None, None, None, None, None,
            *attn_pgrads,
            *ffn_pgrads,
        )


def reversible_hf_dual_layer_apply(
    x1: torch.Tensor,
    x2: torch.Tensor,
    layer: nn.Module,
    mixer: Optional[nn.Module],
    mixer_params: Set[str],
    attention_mask: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
    rev_gamma: float = 0.75,
    rev_alpha: float = 1.0,
    parity_state: Optional[InBackwardParityState] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Applies a HuggingFace decoder layer in exact Invertible Affine Dual-Stream coupling.
    In training mode with 0 <= rev_gamma < 1, runs true O(1)-activation analytical reversible backward!
    """
    if not layer.training or rev_gamma >= 1.0:
        attn_delta = _call_hf_mixer(
            layer, mixer, mixer_params, x2, attention_mask, position_ids, position_embeddings
        )
        if rev_gamma >= 1.0:
            y1 = x2 + rev_alpha * attn_delta
            ffn_delta = layer.mlp(layer.post_attention_layernorm(y1))
            y2 = y1 + rev_alpha * ffn_delta
        else:
            use_triton = HAS_RAVEL_TRITON and x1.is_cuda
            y1 = _rev_fwd(x1, x2, attn_delta, alpha=rev_alpha, gamma=rev_gamma, use_triton=use_triton)
            ffn_delta = layer.mlp(layer.post_attention_layernorm(y1))
            y2 = _rev_fwd(x2, y1, ffn_delta, alpha=rev_alpha, gamma=rev_gamma, use_triton=use_triton)
        return y1, y2

    attn_params = list(layer.input_layernorm.parameters()) + (list(mixer.parameters()) if mixer is not None else [])
    ffn_params = list(layer.post_attention_layernorm.parameters()) + list(layer.mlp.parameters())
    return _ReversibleHfDualLayerFn.apply(
        x1, x2, layer, mixer, mixer_params,
        attention_mask, position_ids, position_embeddings,
        rev_gamma, rev_alpha, parity_state,
        *attn_params, *ffn_params,
    )
