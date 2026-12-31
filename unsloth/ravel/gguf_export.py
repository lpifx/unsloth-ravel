"""GGUF Metadata Injector & Complete Native RAVEL-Blackboard GGUF Exporter (v0.8 Exact Parity).

Exports 100% of `RavelBlackboardForCausalLM` state & metadata so C++ `llama.cpp/src/models/ravel.cpp`
executes the EXACT same mathematical computation graph as Python `model.py`:
  - Exact materialized tied embedding `token_embd.weight = tok_emb @ emb_up.T`
  - Exact reversible dual-stream coupling params (`ravel.rev_gamma`, `ravel.rev_alpha`, `ravel.use_kq_norm`)
  - Exact learned QK-Norm tensors (`blk.%d.attn_q_norm.weight`, `blk.%d.attn_k_norm.weight`)
  - Full native causal Blackboard weights (`ravel.round_emb`, `ravel.bb_update`, `ravel.bb_norm`, `blk.%d.ffn_bb`)
  - Full native causal EMA Slot Encoding projection & constants (`ravel.ema_proj`, `ema_num_scales`, `ema_h_min`, `ema_h_max`)
  - Full native RMR-0.4 Sentinel Bridge weights (`ravel.rmr_bridge`, `ravel.rmr_gamma`, `ravel.rmr_dim`)
  - Shared physical blocks (`n_phys_layers` stored; `block_count = n_phys_layers * loop_steps`)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

import gguf
import numpy as np
import torch

from .model import RavelBlackboardForCausalLM


def _to_np(tensor: torch.Tensor, outtype: str) -> np.ndarray:
    t = tensor.detach().cpu()
    if outtype == "f32":
        return t.float().numpy()
    return t.to(torch.float16).numpy()


def export_ravel_checkpoint_gguf(
    model: RavelBlackboardForCausalLM,
    output_path: str,
    model_name: str = "ravel-blackboard-1b-rmr04",
    tokenizer_path: Optional[str] = None,
    outtype: str = "f16",  # "f16" (compact) | "f32" (exact numerical parity testing)
) -> str:
    """Exports a COMPLETE native `general.architecture = 'ravel'` GGUF matching `ravel.cpp` 1:1."""
    if outtype not in ("f16", "f32"):
        raise ValueError(f"Unsupported outtype={outtype!r}; expected 'f16' or 'f32'.")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = model.cfg

    logical_layers = int(cfg.n_phys_layers * cfg.loop_steps)
    rev_gamma = float(getattr(cfg, "rev_gamma", 0.75)) if bool(getattr(cfg, "use_reversible", True)) else 1.0
    rev_alpha = float(getattr(cfg, "rev_alpha", 1.0))
    use_kq_norm = bool(getattr(cfg, "use_kq_norm", True))
    has_ema = bool(getattr(model, "ema_encoder", None) is not None and getattr(model, "ema_proj", None) is not None)
    ema_scales = int(cfg.ema_num_scales) if has_ema else 0
    ema_h_min = float(getattr(cfg, "ema_h_min", 2.0))
    ema_h_max = float(getattr(cfg, "ema_h_max", 1000.0))
    has_rmr = getattr(model, "rmr_bridge", None) is not None
    rmr_dim = int(cfg.rmr_dim) if has_rmr else 0
    has_bb = bool(
        getattr(model, "round_emb", None) is not None
        and getattr(model, "bb_norm", None) is not None
        and getattr(model, "bb_update", None) is not None
        and int(cfg.blackboard_dim) > 0
    )

    writer = gguf.GGUFWriter(str(out), arch="ravel")
    writer.add_name(model_name)
    writer.add_context_length(cfg.max_seq_len)
    writer.add_embedding_length(cfg.d_model)
    writer.add_block_count(logical_layers)
    writer.add_feed_forward_length(cfg.d_ff)
    writer.add_head_count(cfg.n_heads)
    writer.add_head_count_kv(cfg.n_kv_heads)
    writer.add_key_length(cfg.d_model // cfg.n_heads)
    writer.add_value_length(cfg.d_model // cfg.n_heads)
    writer.add_rope_dimension_count(cfg.d_model // cfg.n_heads)
    writer.add_rope_freq_base(cfg.rope_theta)
    writer.add_layer_norm_rms_eps(cfg.rms_norm_eps)

    # Complete RAVEL-Blackboard / EMA / KVM / Ledger / Folio / RMR-0.4 metadata keys
    writer.add_uint32("ravel.loop_steps", int(cfg.loop_steps))
    writer.add_uint32("ravel.blackboard_dim", int(cfg.blackboard_dim) if has_bb else 0)
    writer.add_float32("ravel.rev_alpha", rev_alpha)
    writer.add_float32("ravel.rev_gamma", rev_gamma)
    writer.add_bool("ravel.use_kq_norm", use_kq_norm)
    writer.add_uint32("ravel.ema_num_scales", ema_scales)
    writer.add_float32("ravel.ema_h_min", ema_h_min)
    writer.add_float32("ravel.ema_h_max", ema_h_max)
    writer.add_uint32("ravel.rmr_dim", rmr_dim)
    writer.add_uint32("kvm.window_size", int(cfg.kvm_window_size))
    writer.add_uint32("kvm.sink_tokens", int(cfg.kvm_sink_tokens))
    writer.add_int32("rmr.bridge_layer", int(cfg.rmr_bridge_layer))
    writer.add_uint32("ledger.window_size", int(cfg.ledger_window))
    writer.add_uint32("folio.max_pages", 4)

    # Embed valid tokenizer table matching cfg.vocab_size
    tokens = [f"<tok_{i}>" for i in range(cfg.vocab_size)]
    scores = [0.0] * cfg.vocab_size
    tok_types = [1] * cfg.vocab_size
    if tokenizer_path and Path(tokenizer_path).exists():
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_path)
        id_to_tok = {idx: t for t, idx in tok.get_vocab().items()}
        for i in range(min(cfg.vocab_size, len(id_to_tok))):
            if i in id_to_tok:
                tokens[i] = id_to_tok[i]
    else:
        tokens[0] = "<unk>"
        tokens[1] = "<s>"
        tokens[2] = "</s>"
        tok_types[0] = 2
        tok_types[1] = 3
        tok_types[2] = 3
        for b in range(min(256, max(0, cfg.vocab_size - 3))):
            ch = chr(b) if 32 <= b < 127 else f"<0x{b:02X}>"
            tokens[3 + b] = ch
    writer.add_tokenizer_model("llama")
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(tok_types)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)

    with torch.no_grad():
        # Exact materialized factorized tied embedding: tok_emb [V, E] @ emb_up.weight.T [E, d_model] -> [V, d_model]
        emb_full = model.tok_emb.weight.float() @ model.emb_up.weight.float().t()
        writer.add_tensor("token_embd.weight", _to_np(emb_full, outtype))
        writer.add_tensor("output_norm.weight", model.final_norm.weight.detach().cpu().float().numpy())

        # Native Causal Blackboard tensors
        if has_bb:
            # Slice exactly to [loop_steps, blackboard_dim] matching ravel.cpp {bb_dim, loop_steps}
            round_w = model.round_emb.weight.detach().cpu().float()[: int(cfg.loop_steps)].contiguous().numpy()
            writer.add_tensor("ravel.round_emb.weight", round_w)
            writer.add_tensor("ravel.bb_update.weight", _to_np(model.bb_update.weight, outtype))
            writer.add_tensor("ravel.bb_norm.weight", model.bb_norm.weight.detach().cpu().float().numpy())

        # Native EMA Slot Encoding projection
        if has_ema:
            writer.add_tensor("ravel.ema_proj.weight", _to_np(model.ema_proj.weight, outtype))

        # Native RMR-0.4 Sentinel Bridge weights
        if has_rmr:
            writer.add_tensor("ravel.rmr_bridge.weight", _to_np(model.rmr_bridge.proj.weight, outtype))
            writer.add_tensor("ravel.rmr_gamma.weight", model.rmr_bridge.gamma.detach().cpu().float().numpy())

        # Physical transformer blocks (shared across loop_steps with zero duplication)
        is_rev = hasattr(model, "rev_blocks")
        blocks = model.rev_blocks if is_rev else model.blocks
        for i, blk in enumerate(blocks):
            if is_rev:
                n1, attn, n2, ffn = blk.f_mod.norm, blk.f_mod.attn, blk.g_mod.norm, blk.g_mod.ffn
            else:
                n1, attn, n2, ffn = blk.norm1, blk.attn, blk.norm2, blk.ffn
            writer.add_tensor(f"blk.{i}.attn_norm.weight", n1.weight.detach().cpu().float().numpy())
            writer.add_tensor(f"blk.{i}.attn_q.weight", _to_np(attn.q_proj.weight, outtype))
            writer.add_tensor(f"blk.{i}.attn_k.weight", _to_np(attn.k_proj.weight, outtype))
            writer.add_tensor(f"blk.{i}.attn_v.weight", _to_np(attn.v_proj.weight, outtype))
            writer.add_tensor(f"blk.{i}.attn_output.weight", _to_np(attn.o_proj.weight, outtype))
            if use_kq_norm and hasattr(attn, "q_norm") and hasattr(attn, "k_norm"):
                writer.add_tensor(f"blk.{i}.attn_q_norm.weight", attn.q_norm.weight.detach().cpu().float().numpy())
                writer.add_tensor(f"blk.{i}.attn_k_norm.weight", attn.k_norm.weight.detach().cpu().float().numpy())
            writer.add_tensor(f"blk.{i}.ffn_norm.weight", n2.weight.detach().cpu().float().numpy())
            writer.add_tensor(f"blk.{i}.ffn_gate.weight", _to_np(ffn.w_g.weight, outtype))
            writer.add_tensor(f"blk.{i}.ffn_up.weight", _to_np(ffn.w_u.weight, outtype))
            writer.add_tensor(f"blk.{i}.ffn_down.weight", _to_np(ffn.w_o.weight, outtype))
            if has_bb and hasattr(ffn, "w_bb"):
                writer.add_tensor(f"blk.{i}.ffn_bb.weight", _to_np(ffn.w_bb.weight, outtype))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(out)


def inject_rmr_metadata_into_gguf(
    input_gguf: str,
    output_gguf: str,
    kvm_window_size: int = 512,
    kvm_sink_tokens: int = 4,
    rmr_bridge_layer: int = 12,
    ravel_loop_steps: int = 1,
    ravel_blackboard_dim: int = 256,
) -> Dict[str, object]:
    """Reads an existing standard GGUF (e.g., Qwen2.5-Coder) and injects RAVEL/KVM/RMR
    metadata tags cleanly while preserving all weights and tokenizer entries."""
    reader = gguf.GGUFReader(input_gguf)
    arch_field = reader.fields.get("general.architecture")
    arch = str(bytes(arch_field.parts[arch_field.data[0]]).decode("utf-8")) if arch_field else "qwen2"

    writer = gguf.GGUFWriter(output_gguf, arch=arch)
    skip_keys = {
        "GGUF.version",
        "GGUF.tensor_count",
        "GGUF.kv_count",
        "general.architecture",
        "ravel.loop_steps",
        "ravel.blackboard_dim",
        "kvm.window_size",
        "kvm.sink_tokens",
        "rmr.bridge_layer",
    }

    for key, field in reader.fields.items():
        if key in skip_keys:
            continue
        ftype = field.types[0]
        if ftype == gguf.GGUFValueType.ARRAY:
            elem_type = field.types[1]
            if elem_type == gguf.GGUFValueType.STRING:
                vals = [bytes(field.parts[idx]).decode("utf-8", errors="replace") for idx in field.data]
                writer.add_array(key, vals)
            else:
                vals = [field.parts[idx].tolist()[0] for idx in field.data]
                writer.add_array(key, vals)
        elif ftype == gguf.GGUFValueType.STRING:
            val = bytes(field.parts[field.data[0]]).decode("utf-8", errors="replace")
            writer.add_string(key, val)
        elif ftype == gguf.GGUFValueType.UINT32:
            writer.add_uint32(key, int(field.parts[field.data[0]][0]))
        elif ftype == gguf.GGUFValueType.INT32:
            writer.add_int32(key, int(field.parts[field.data[0]][0]))
        elif ftype == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(key, float(field.parts[field.data[0]][0]))
        elif ftype == gguf.GGUFValueType.BOOL:
            writer.add_bool(key, bool(field.parts[field.data[0]][0]))
        elif ftype == gguf.GGUFValueType.UINT64:
            writer.add_uint64(key, int(field.parts[field.data[0]][0]))
        elif ftype == gguf.GGUFValueType.INT64:
            writer.add_int64(key, int(field.parts[field.data[0]][0]))
        elif ftype == gguf.GGUFValueType.FLOAT64:
            writer.add_float64(key, float(field.parts[field.data[0]][0]))
        elif ftype == gguf.GGUFValueType.UINT16:
            writer.add_uint16(key, int(field.parts[field.data[0]][0]))
        elif ftype == gguf.GGUFValueType.INT16:
            writer.add_int16(key, int(field.parts[field.data[0]][0]))
        elif ftype == gguf.GGUFValueType.UINT8:
            writer.add_uint8(key, int(field.parts[field.data[0]][0]))
        elif ftype == gguf.GGUFValueType.INT8:
            writer.add_int8(key, int(field.parts[field.data[0]][0]))

    writer.add_uint32("ravel.loop_steps", int(ravel_loop_steps))
    writer.add_uint32("ravel.blackboard_dim", int(ravel_blackboard_dim))
    writer.add_uint32("kvm.window_size", int(kvm_window_size))
    writer.add_uint32("kvm.sink_tokens", int(kvm_sink_tokens))
    writer.add_int32("rmr.bridge_layer", int(rmr_bridge_layer))
    writer.add_uint32("ledger.window_size", int(kvm_window_size))
    writer.add_uint32("folio.max_pages", 4)

    for t in reader.tensors:
        writer.add_tensor(t.name, t.data, raw_shape=t.shape[::-1], raw_dtype=t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return {
        "input_gguf": input_gguf,
        "output_gguf": output_gguf,
        "arch": arch,
        "size_mb": round(os.path.getsize(output_gguf) / (1024 * 1024), 2),
        "ravel_metadata": {
            "ravel.loop_steps": ravel_loop_steps,
            "ravel.blackboard_dim": ravel_blackboard_dim,
            "kvm.window_size": kvm_window_size,
            "kvm.sink_tokens": kvm_sink_tokens,
            "rmr.bridge_layer": rmr_bridge_layer,
        },
    }
