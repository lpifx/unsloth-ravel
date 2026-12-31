"""Strict P0 Numerical Parity & Architecture Correctness Suite for RAVEL-Blackboard (Python <-> C++ llama.cpp).

Tests every P0 audit item rigorously:
1. Reversible dual-stream analytical backward vs explicit PyTorch autograd (gamma=0.75 & gamma=0.0, looped R=3)
2. Reversible HF dual-layer analytical backward vs explicit PyTorch autograd (Qwen2/Llama decoder layer)
3. Strict Blackboard causality across loop rounds (zero future token leakage!)
4. Full Native RAVEL-Blackboard (Looped R=3 + Non-zero Blackboard FiLM + Non-zero EMA Slot + Learned QK-Norm
   + Factorized Tied Embedding + Dual-Stream gamma=0.75): Python FP32 vs C++ llama.cpp (BOTH full prefill AND
   step-by-step incremental KV-cached decode!)
5. HF Dual-Stream RAVEL mode (gamma=0.75, alpha=1.0, loop=1, bb=0, ema=0, kq_norm=False): Python vs C++ llama.cpp
   verifying the unified `0.5 * (x1 + x2)` final stream merge!
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from unsloth.ravel.gguf_export import export_ravel_checkpoint_gguf
from unsloth.ravel.model import RavelBlackboardConfig, RavelBlackboardForCausalLM
from unsloth.ravel.reversible import reversible_hf_dual_layer_apply


def _find_parity_bin() -> Path:
    env_p = os.environ.get("RAVEL_PARITY_BIN")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    cand = Path(__file__).resolve().parents[2] / "llama.cpp" / "build" / "bin" / "ravel-parity-check"
    return cand


def _run_cpp_logits(gguf_path: str, token_ids: list[int], vocab_size: int, incremental: bool = False) -> np.ndarray:
    bin_path = _find_parity_bin()
    assert bin_path.is_file(), f"Missing C++ parity binary: {bin_path}"
    out_bin = str(Path(gguf_path).with_suffix(".inc.f32" if incremental else ".pre.f32"))
    cmd = [str(bin_path), gguf_path, ",".join(str(t) for t in token_ids), out_bin]
    if incremental:
        cmd.append("--incremental")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{bin_path.parent}:{env.get('LD_LIBRARY_PATH', '')}"
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, f"ravel-parity-check failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    arr = np.fromfile(out_bin, dtype=np.float32)
    assert arr.size == len(token_ids) * vocab_size, f"Unexpected logits size {arr.size}"
    return arr.reshape(len(token_ids), vocab_size)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def _make_active_blackboard_model(
    rev_gamma: float = 0.75,
    rev_alpha: float = 1.0,
    loop_steps: int = 3,
    n_phys_layers: int = 2,
    use_ema: bool = True,
    use_kq_norm: bool = True,
    blackboard_dim: int = 32,
    seed: int = 42,
) -> RavelBlackboardForCausalLM:
    torch.manual_seed(seed)
    cfg = RavelBlackboardConfig(
        vocab_size=256,
        d_model=64,
        embed_factor_dim=24,
        n_phys_layers=n_phys_layers,
        loop_steps=loop_steps,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        blackboard_dim=blackboard_dim,
        rmr_dim=32,
        rmr_bridge_layer=0,
        max_seq_len=128,
        rev_gamma=rev_gamma,
        rev_alpha=rev_alpha,
        use_reversible=(rev_gamma < 1.0),
        use_kq_norm=use_kq_norm,
        use_ledger_split_horizon=False,
        use_ema_slot_encoding=use_ema,
        ema_num_scales=8,
        ema_h_min=2.0,
        ema_h_max=100.0,
        use_checkpointing=False,
    )
    model = RavelBlackboardForCausalLM(cfg).float()
    # Explicitly initialize w_bb, ema_proj, q_norm, k_norm, bb_norm to NON-TRIVIAL values
    # so zero-init cannot mask any missing C++ op!
    with torch.no_grad():
        for blk in model.blocks:
            if blackboard_dim > 0:
                nn.init.normal_(blk.ffn.w_bb.weight, mean=0.0, std=0.08)
            nn.init.uniform_(blk.attn.q_norm.weight, 0.7, 1.3)
            nn.init.uniform_(blk.attn.k_norm.weight, 0.7, 1.3)
            nn.init.uniform_(blk.norm1.weight, 0.8, 1.2)
            nn.init.uniform_(blk.norm2.weight, 0.8, 1.2)
        if blackboard_dim > 0:
            nn.init.normal_(model.bb_update.weight, mean=0.0, std=0.08)
            nn.init.uniform_(model.bb_norm.weight, 0.8, 1.2)
            nn.init.normal_(model.round_emb.weight, mean=0.0, std=0.15)
        if model.ema_proj is not None:
            nn.init.normal_(model.ema_proj.weight, mean=0.0, std=0.10)
        nn.init.uniform_(model.final_norm.weight, 0.8, 1.2)
    return model


def test_reversible_coupling_gradient_parity_fp32():
    """Verifies exact analytical reversible backward matches standard PyTorch autograd across looped R=3."""
    for gamma in (0.75, 0.0):
        model_rev = _make_active_blackboard_model(rev_gamma=gamma, loop_steps=3, n_phys_layers=2, seed=101)
        model_ref = _make_active_blackboard_model(rev_gamma=gamma, loop_steps=3, n_phys_layers=2, seed=101)
        model_ref.load_state_dict(model_rev.state_dict())

        ids = torch.tensor([[5, 12, 5, 42, 12, 77, 5, 99, 13, 42]], dtype=torch.long)

        # 1. Custom reversible backward (model_rev.train() uses _ReversibleCouplingFn)
        model_rev.train()
        out_rev = model_rev(ids, labels=ids)
        out_rev["loss"].backward()

        # 2. Plain PyTorch autograd reference (temporarily bypass _ReversibleCouplingFn)
        model_ref.eval()  # eval path runs explicit differentiable ops without custom Function!
        for p in model_ref.parameters():
            p.requires_grad_(True)
        out_ref = model_ref(ids, labels=ids)
        out_ref["loss"].backward()

        loss_diff = abs(float(out_rev["loss"].item()) - float(out_ref["loss"].item()))
        assert loss_diff < 1e-6, f"gamma={gamma}: forward loss mismatch {loss_diff}"

        worst_err = 0.0
        worst_cos = 1.0
        worst_name = ""
        for (n1, p1), (n2, p2) in zip(model_rev.named_parameters(), model_ref.named_parameters()):
            assert n1 == n2
            if p2.grad is None:
                continue
            assert p1.grad is not None, f"Missing grad for {n1}"
            err = float((p1.grad - p2.grad).abs().max().item())
            cos = _cosine(p1.grad.numpy(), p2.grad.numpy())
            if err > worst_err:
                worst_err = err
                worst_name = n1
            if cos < worst_cos:
                worst_cos = cos

        print(f"[PASS] Reversible grad parity (gamma={gamma}, R=3): loss_diff={loss_diff:.2e}, max_grad_err={worst_err:.2e} ({worst_name}), min_cos={worst_cos:.8f}")
        assert worst_err < 1e-4, f"gamma={gamma}: gradient error {worst_err} on {worst_name}"
        assert worst_cos > 0.99999, f"gamma={gamma}: gradient cosine {worst_cos}"


def test_reversible_hf_dual_layer_gradient_parity_fp32():
    """Verifies reversible_hf_dual_layer_apply matches explicit autograd on a real HF Qwen2DecoderLayer."""
    from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding

    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        _attn_implementation="sdpa",
    )
    layer_rev = Qwen2DecoderLayer(cfg, layer_idx=0).float()
    layer_ref = Qwen2DecoderLayer(cfg, layer_idx=0).float()
    layer_ref.load_state_dict(layer_rev.state_dict())
    rotary = Qwen2RotaryEmbedding(cfg)

    x1_0 = torch.randn(1, 10, 64, requires_grad=True)
    x2_0 = torch.randn(1, 10, 64, requires_grad=True)
    x1_r = x1_0.detach().clone().requires_grad_(True)
    x2_r = x2_0.detach().clone().requires_grad_(True)

    pos_ids = torch.arange(10).unsqueeze(0)
    pos_emb = rotary(x1_0, pos_ids)
    import inspect
    mixer_params = set(inspect.signature(layer_rev.self_attn.forward).parameters.keys())

    # Reversible custom backward
    layer_rev.train()
    y1, y2 = reversible_hf_dual_layer_apply(
        x1_0, x2_0, layer_rev, layer_rev.self_attn, mixer_params, None, pos_ids, pos_emb, rev_gamma=0.75, rev_alpha=1.0
    )
    loss_rev = (0.5 * (y1 + y2)).pow(2).mean()
    loss_rev.backward()

    # Reference explicit autograd
    layer_ref.eval()
    attn_out = layer_ref.self_attn(
        hidden_states=layer_ref.input_layernorm(x2_r),
        position_ids=pos_ids,
        position_embeddings=pos_emb,
        attention_mask=None,
    )[0]
    y1_r = 0.25 * x1_r + 0.75 * x2_r + attn_out
    ffn_out = layer_ref.mlp(layer_ref.post_attention_layernorm(y1_r))
    y2_r = 0.25 * x2_r + 0.75 * y1_r + ffn_out
    loss_ref = (0.5 * (y1_r + y2_r)).pow(2).mean()
    loss_ref.backward()

    dx1_err = float((x1_0.grad - x1_r.grad).abs().max().item())
    dx2_err = float((x2_0.grad - x2_r.grad).abs().max().item())
    max_p_err = max(
        float((p1.grad - p2.grad).abs().max().item())
        for p1, p2 in zip(layer_rev.parameters(), layer_ref.parameters())
    )
    print(f"[PASS] HF reversible dual-layer grad parity: dx1_err={dx1_err:.2e}, dx2_err={dx2_err:.2e}, max_param_err={max_p_err:.2e}")
    assert dx1_err < 1e-5 and dx2_err < 1e-5 and max_p_err < 1e-5


def test_blackboard_strict_causality():
    """Ensures Blackboard + EMA + Looped depth R=3 has ZERO future token leakage."""
    model = _make_active_blackboard_model(rev_gamma=0.75, loop_steps=3, n_phys_layers=2, use_ema=True, seed=202)
    model.eval()
    seq_a = torch.tensor([[5, 12, 5, 42, 12, 77]], dtype=torch.long)
    seq_b = torch.tensor([[5, 12, 5, 42, 12, 199]], dtype=torch.long)
    with torch.no_grad():
        la = model(seq_a)["logits"][0, :5]
        lb = model(seq_b)["logits"][0, :5]
    max_leak = float((la - lb).abs().max().item())
    print(f"[PASS] Blackboard strict causality check (R=3, EMA+BB active): prefix_max_diff={max_leak:.2e}")
    assert max_leak < 1e-6, f"Future token leakage detected: {max_leak}"


def test_python_vs_cpp_blackboard_full_logit_parity():
    """End-to-end Python <-> C++ llama.cpp exact logit parity with FULL Blackboard + EMA + QK-Norm + Looped R=3!"""
    model = _make_active_blackboard_model(
        rev_gamma=0.75,
        rev_alpha=1.0,
        loop_steps=3,
        n_phys_layers=2,
        use_ema=True,
        use_kq_norm=True,
        blackboard_dim=32,
        seed=303,
    )
    model.eval()
    # Include repeated tokens (5, 12, 42) specifically to exercise EMA Slot Encoding multi-timescale decay!
    toks = [1, 5, 12, 5, 42, 12, 77, 5, 99, 42, 12]
    ids = torch.tensor([toks], dtype=torch.long)
    with torch.no_grad():
        py_logits = model(ids)["logits"][0].cpu().numpy()

    with tempfile.TemporaryDirectory() as td:
        gguf_path = os.path.join(td, "blackboard_full_f32.gguf")
        export_ravel_checkpoint_gguf(model, gguf_path, model_name="ravel-bb-parity-test", outtype="f32")

        cpp_pre = _run_cpp_logits(gguf_path, toks, model.cfg.vocab_size, incremental=False)
        cpp_inc = _run_cpp_logits(gguf_path, toks, model.cfg.vocab_size, incremental=True)

    pre_diff = float(np.max(np.abs(py_logits - cpp_pre)))
    pre_cos = _cosine(py_logits, cpp_pre)
    pre_top1 = float(np.mean(py_logits.argmax(axis=-1) == cpp_pre.argmax(axis=-1)))

    inc_diff = float(np.max(np.abs(py_logits - cpp_inc)))
    inc_cos = _cosine(py_logits, cpp_inc)
    inc_top1 = float(np.mean(py_logits.argmax(axis=-1) == cpp_inc.argmax(axis=-1)))

    print(
        f"[PASS] Full Blackboard+EMA+QKNorm+Loop(R=3)+Rev(g=0.75) Python vs C++:\n"
        f"  Prefill    : max_abs_diff={pre_diff:.6f}, cos={pre_cos:.8f}, top1_match={pre_top1*100:.1f}%\n"
        f"  Incremental: max_abs_diff={inc_diff:.6f}, cos={inc_cos:.8f}, top1_match={inc_top1*100:.1f}%"
    )
    assert pre_diff < 1e-3 and pre_cos > 0.999999 and pre_top1 == 1.0
    assert inc_diff < 1e-3 and inc_cos > 0.999999 and inc_top1 == 1.0


def test_python_vs_cpp_hf_dual_stream_parity():
    """Verifies HF dual-stream mode (gamma=0.75, alpha=1.0, loop=1, bb=0, ema=0, kq_norm=False)
    matches C++ llama.cpp after unifying final merge to 0.5*(x1+x2)!"""
    model = _make_active_blackboard_model(
        rev_gamma=0.75,
        rev_alpha=1.0,
        loop_steps=1,
        n_phys_layers=3,
        use_ema=False,
        use_kq_norm=False,
        blackboard_dim=0,
        seed=404,
    )
    model.eval()
    toks = [1, 10, 20, 30, 40, 20, 50, 60]
    ids = torch.tensor([toks], dtype=torch.long)
    with torch.no_grad():
        py_logits = model(ids)["logits"][0].cpu().numpy()

    with tempfile.TemporaryDirectory() as td:
        gguf_path = os.path.join(td, "hf_dual_f32.gguf")
        export_ravel_checkpoint_gguf(model, gguf_path, model_name="ravel-hf-dual-parity", outtype="f32")
        cpp_pre = _run_cpp_logits(gguf_path, toks, model.cfg.vocab_size, incremental=False)
        cpp_inc = _run_cpp_logits(gguf_path, toks, model.cfg.vocab_size, incremental=True)

    pre_diff = float(np.max(np.abs(py_logits - cpp_pre)))
    inc_diff = float(np.max(np.abs(py_logits - cpp_inc)))
    pre_cos = _cosine(py_logits, cpp_pre)
    inc_cos = _cosine(py_logits, cpp_inc)
    print(
        f"[PASS] HF Dual-Stream (gamma=0.75, merge=0.5*(x1+x2)) Python vs C++:\n"
        f"  Prefill    : max_abs_diff={pre_diff:.6f}, cos={pre_cos:.8f}\n"
        f"  Incremental: max_abs_diff={inc_diff:.6f}, cos={inc_cos:.8f}"
    )
    assert pre_diff < 1e-3 and pre_cos > 0.999999
    assert inc_diff < 1e-3 and inc_cos > 0.999999


if __name__ == "__main__":
    test_reversible_coupling_gradient_parity_fp32()
    test_reversible_hf_dual_layer_gradient_parity_fp32()
    test_blackboard_strict_causality()
    test_python_vs_cpp_blackboard_full_logit_parity()
    test_python_vs_cpp_hf_dual_stream_parity()
    print("\n=== ALL 5 P0 NUMERICAL PARITY & CORRECTNESS TESTS PASSED 100%! ===")
