"""Fused Triton GPU Kernels for RAVEL-Blackboard Reversible Training & Zero-Sync LOMO Updates.

Eliminates three major eager-PyTorch training bottlenecks on consumer 4 GB GPUs:
1. `triton_reversible_affine_fwd` / `triton_reversible_affine_inv`:
   Fuses invertible affine dual-stream coupling (y1 = (1-g)*x1 + g*x2 + a*delta) and its exact
   algebraic inverse (x1 = (y1 - g*x2 - a*delta) / (1-g)) into ONE coalesced memory pass with
   zero intermediate allocations.
2. `triton_fused_lomo_sgd_step`:
   Eliminates EVERY per-parameter CPU-GPU synchronization stall (`if torch.isfinite(gnorm)`)
   AND eliminates temporary FP32 gradient allocations (`g.float()`). Computes ||g||_2^2 on-device
   into a 1-scalar buffer, checks NaN/Inf and clip factor inside GPU registers, and applies
   decoupled weight decay + in-place parameter update in a single fused Triton pass.
3. `TritonRMSNormFn` / `triton_rmsnorm`:
   Fused forward + backward RMSNorm replacing 6 eager PyTorch kernel launches per norm.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# =============================================================================
# 1. Fused Reversible Coupling Forward & Exact Algebraic Inverse Kernels
# =============================================================================

@triton.jit
def _rev_affine_fwd_kernel(
    x1_ptr, x2_ptr, delta_ptr, out_ptr,
    n_elements,
    one_minus_gamma, gamma, alpha,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x1 = tl.load(x1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(delta_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if gamma != 0.0:
        x2 = tl.load(x2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = one_minus_gamma * x1 + gamma * x2 + alpha * d
    else:
        y = x1 + alpha * d
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _rev_affine_inv_kernel(
    y_ptr, partner_ptr, delta_ptr, out_ptr,
    n_elements,
    inv_one_minus_gamma, gamma, alpha,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(delta_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if gamma != 0.0:
        p = tl.load(partner_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = (y - gamma * p - alpha * d) * inv_one_minus_gamma
    else:
        x = y - alpha * d
    tl.store(out_ptr + offs, x, mask=mask)


def triton_reversible_fwd(
    x_self: torch.Tensor,
    x_partner: torch.Tensor,
    delta: torch.Tensor,
    alpha: float = 0.5,
    gamma: float = 0.0,
) -> torch.Tensor:
    """Fused GPU forward: y = (1 - gamma) * x_self + gamma * x_partner + alpha * delta."""
    if not x_self.is_cuda:
        if gamma != 0.0:
            return (1.0 - gamma) * x_self + gamma * x_partner + alpha * delta
        return x_self + alpha * delta
    x_s = x_self.contiguous()
    x_p = x_partner.contiguous()
    d = delta.contiguous()
    out = torch.empty_like(x_s)
    n = x_s.numel()
    grid = (triton.cdiv(n, 1024),)
    _rev_affine_fwd_kernel[grid](
        x_s, x_p, d, out, n,
        float(1.0 - gamma), float(gamma), float(alpha),
        BLOCK_SIZE=1024,
    )
    return out


def triton_reversible_inv(
    y_self: torch.Tensor,
    y_partner: torch.Tensor,
    delta: torch.Tensor,
    alpha: float = 0.5,
    gamma: float = 0.0,
) -> torch.Tensor:
    """Fused GPU exact inverse: x = (y_self - gamma * y_partner - alpha * delta) / (1 - gamma)."""
    if not y_self.is_cuda:
        if gamma != 0.0:
            return (y_self - gamma * y_partner - alpha * delta) / (1.0 - gamma)
        return y_self - alpha * delta
    y_s = y_self.contiguous()
    y_p = y_partner.contiguous()
    d = delta.contiguous()
    out = torch.empty_like(y_s)
    n = y_s.numel()
    grid = (triton.cdiv(n, 1024),)
    _rev_affine_inv_kernel[grid](
        y_s, y_p, d, out, n,
        float(1.0 / (1.0 - gamma)), float(gamma), float(alpha),
        BLOCK_SIZE=1024,
    )
    return out


# =============================================================================
# 2. Zero-Sync Fused Triton LOMO-SGD Optimizer Step (0 CPU-GPU Syncs!)
# =============================================================================

@triton.jit
def _grad_norm_sq_kernel(
    g_ptr, norm_sq_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    partial = tl.sum(g * g, axis=0)
    tl.atomic_add(norm_sq_ptr, partial)


@triton.jit
def _fused_lomo_sgd_kernel(
    p_ptr, g_ptr, norm_sq_ptr,
    n_elements,
    lr, wd_mult, max_grad_norm,
    USE_CLIP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    if USE_CLIP:
        norm_sq = tl.load(norm_sq_ptr)
        # On-device NaN / Inf guard: ZERO host synchronization!
        is_bad = (norm_sq != norm_sq) | (norm_sq > 3.4e38)
        gnorm = tl.sqrt(tl.where(is_bad, 0.0, norm_sq))
        clip_scale = tl.where(gnorm > max_grad_norm, max_grad_norm / (gnorm + 1e-6), 1.0)
        eff_lr = tl.where(is_bad, 0.0, lr * clip_scale)
        eff_wd = tl.where(is_bad, 1.0, wd_mult)
    else:
        eff_lr = lr
        eff_wd = wd_mult

    p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # Guard individual element NaN/Inf safely on device
    g_bad = (g != g) | (tl.abs(g) > 3.4e38)
    g_clean = tl.where(g_bad, 0.0, g)
    p_new = p * eff_wd - eff_lr * g_clean
    tl.store(p_ptr + offs, p_new, mask=mask)


_NORM_BUF_CACHE: dict[int, torch.Tensor] = {}


def _get_norm_buf(device: torch.device) -> torch.Tensor:
    idx = device.index or 0
    buf = _NORM_BUF_CACHE.get(idx)
    if buf is None or buf.device != device:
        buf = torch.zeros(1, dtype=torch.float32, device=device)
        _NORM_BUF_CACHE[idx] = buf
    return buf


@torch.no_grad()
def triton_fused_lomo_sgd_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    lr: float,
    weight_decay: float = 0.0,
    max_grad_norm: float = 1.0,
) -> None:
    """Zero-sync fused Triton in-place LOMO-SGD step with on-device norm clipping & NaN guard."""
    if not param.is_cuda or not param.is_contiguous():
        # Safe PyTorch fallback for CPU / non-contiguous views
        gnorm = grad.float().norm(2)
        if not torch.isfinite(gnorm):
            return
        if max_grad_norm > 0.0 and gnorm > max_grad_norm:
            grad = grad * (max_grad_norm / (gnorm + 1e-6)).to(grad.dtype)
        if weight_decay > 0.0 and param.ndim >= 2:
            param.data.mul_(1.0 - lr * weight_decay)
        param.data.add_(grad, alpha=-lr)
        return

    g = grad.contiguous()
    n = param.numel()
    BLOCK = 2048
    grid = (triton.cdiv(n, BLOCK),)
    wd_mult = float(1.0 - lr * weight_decay) if (weight_decay > 0.0 and param.ndim >= 2) else 1.0

    use_clip = max_grad_norm > 0.0
    norm_buf = _get_norm_buf(param.device)
    if use_clip:
        norm_buf.zero_()
        _grad_norm_sq_kernel[grid](g, norm_buf, n, BLOCK_SIZE=BLOCK)

    _fused_lomo_sgd_kernel[grid](
        param.data, g, norm_buf, n,
        float(lr), wd_mult, float(max_grad_norm),
        USE_CLIP=use_clip,
        BLOCK_SIZE=BLOCK,
    )


# =============================================================================
# 3. Fused Triton RMSNorm (Forward + Backward)
# =============================================================================

@triton.jit
def _rmsnorm_fwd_kernel(
    x_ptr, w_ptr, y_ptr, rstd_ptr,
    stride_x, n_cols, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / n_cols
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + row, rstd)
    y = x * rstd * w
    tl.store(y_ptr + row * stride_x + cols, y, mask=mask)


@triton.jit
def _rmsnorm_bwd_dx_kernel(
    dy_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dw_partial_ptr,
    stride, n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    dy = tl.load(dy_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)

    x_hat = x * rstd
    dy_w = dy * w
    c = tl.sum(dy_w * x_hat, axis=0) / n_cols
    dx = rstd * (dy_w - x_hat * c)
    tl.store(dx_ptr + row * stride + cols, dx, mask=mask)
    tl.atomic_add(dw_partial_ptr + cols, dy * x_hat, mask=mask)


class _TritonRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        orig_shape = x.shape
        n_cols = orig_shape[-1]
        x_2d = x.contiguous().view(-1, n_cols)
        n_rows = x_2d.shape[0]
        y = torch.empty_like(x_2d)
        rstd = torch.empty(n_rows, dtype=torch.float32, device=x.device)
        BLOCK = triton.next_power_of_2(n_cols)
        _rmsnorm_fwd_kernel[(n_rows,)](
            x_2d, weight, y, rstd,
            x_2d.stride(0), n_cols, float(eps),
            BLOCK_SIZE=BLOCK,
        )
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.n_cols = n_cols
        ctx.BLOCK = BLOCK
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        orig_shape = dy.shape
        n_cols = ctx.n_cols
        dy_2d = dy.contiguous().view(-1, n_cols)
        n_rows = dy_2d.shape[0]
        dx = torch.empty_like(x_2d)
        dw_f32 = torch.zeros(n_cols, dtype=torch.float32, device=x_2d.device)
        _rmsnorm_bwd_dx_kernel[(n_rows,)](
            dy_2d, x_2d, weight, rstd, dx, dw_f32,
            x_2d.stride(0), n_cols,
            BLOCK_SIZE=ctx.BLOCK,
        )
        return dx.view(orig_shape), dw_f32.to(weight.dtype), None


def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.is_cuda and x.shape[-1] <= 8192:
        return _TritonRMSNormFn.apply(x, weight, eps)
    norm = x.float().pow(2).mean(dim=-1, keepdim=True)
    return (x * torch.rsqrt(norm + eps).to(x.dtype)) * weight
