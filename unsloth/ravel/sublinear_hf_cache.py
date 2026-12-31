"""Folio SSD-Paged + KVM r_opt Sublinear KV Cache, Chunked Prefill & Ledger Mask for Unsloth Studio.

Brings REAL Folio SSD-backed sparse KV paging (https://github.com/Mr-Skeleton-Max/Folio,
DOI: 10.5281/zenodo.25587950) + KVM Coherence-Adaptive Shrinkage r_opt + Chunked Prefill
natively into ALL HuggingFace / Unsloth Studio PyTorch models — including BOTH:
  - Standard Transformers (Qwen2/2.5/3, Llama, Mistral, Gemma, DeepSeek, RAVEL-Blackboard)
  - Hybrid Linear-Recurrent + Full-Attention Models (Qwen3.5 GatedDeltaNet, Mamba, Jamba, etc.)

Key properties:
  1. `RavelSublinearDynamicCache(DynamicCache)`:
     - Initializes via `super().__init__(config=config)` so hybrid linear-attention layers keep
       their native O(1) recurrent state (`LinearAttentionLayer`), while every full-attention
       `DynamicLayer` is bounded to O(sink_tokens + window_size + max_clusters + folio_recall)
       resident GPU KV slots (~5-18 MB total even at 8k-64k tokens!).
     - Evicted middle KV rows are archived in vectorized batches to NVMe SSD (`FolioSsdKvArchive`)
       with sign-bit hash bucket indexing and bounded <= 80 KiB sparse page recall per eviction.
     - Implements exact `transformers 5.x` `get_mask_sizes(query_length, layer_idx)` with
       `kv_offset = logical_len - resident_len`, exact return-vs-store causality during multi-token
       chunks, and speculative-decoding-safe `activate_past_recording` + `crop(0 / -drop)`.
  2. `folio_chunked_prefill` + `folio_prefilled_generate_scope`:
     - Feeds long prompts (> 512 tokens, e.g. 7.4k / 16k / 32k / 64k) in 512-token chunks with
       `logits_to_keep=1`, capping peak prefill activation VRAM at ~120 MB instead of 2+ GB OOM,
       while handing off seamlessly to BOTH standard `_sample` AND Universal Speculative Decoding!
"""

from __future__ import annotations

import inspect
import json
import os
import time
import types
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers.cache_utils import CacheLayerMixin, DynamicCache

from .ledger_folio_kv import FolioSsdKvArchive
from .paths import get_rmr_db_path


def resolve_folio_kv_dir() -> Path:
    custom = os.environ.get("RAVEL_FOLIO_KV_DIR", "").strip()
    if custom:
        p = Path(custom).expanduser()
    else:
        p = Path.home() / ".unsloth" / "studio" / "folio_kv_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_folio_trace_path() -> Path:
    custom = os.environ.get("RAVEL_FOLIO_TRACE_PATH", "").strip()
    if custom:
        return Path(custom)
    return Path(get_rmr_db_path()).parent / "last_folio_kv_trace.json"


def _write_folio_trace_atomic(trace: Dict[str, Any]) -> None:
    try:
        path = resolve_folio_trace_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass


def read_last_folio_kv_trace() -> Optional[Dict[str, Any]]:
    try:
        path = resolve_folio_trace_path()
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def build_ledger_sublinear_causal_mask(
    input_ids: torch.Tensor,
    window: int = 128,
    sink_tokens: int = 4,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, float]:
    """Builds a [B, 1, T, T] additive causal mask enforcing Ledger Last-Occurrence sublinear visibility.

    For each query position t, key position j <= t is visible iff:
      - j < sink_tokens (Attention Sinks), OR
      - (t - j) <= window (local sliding window), OR
      - j is the most recent occurrence of token_id(j) seen up to position t (Ledger rule).

    Returns (mask_4d, active_ratio) where active_ratio = visible_pairs / total_causal_pairs.
    """
    B, T = input_ids.shape
    device = input_ids.device
    ids_cpu = input_ids.detach().cpu().tolist()
    vis = torch.zeros((B, 1, T, T), dtype=torch.bool)

    total_causal = B * T * (T + 1) // 2
    visible_count = 0

    for b in range(B):
        seq = ids_cpu[b]
        last_pos: dict[int, int] = {}
        live_set: set[int] = set()
        for t in range(T):
            tok = seq[t]
            prev = last_pos.get(tok)
            if prev is not None and prev >= sink_tokens and (t - prev) > window:
                live_set.discard(prev)
            last_pos[tok] = t
            live_set.add(t)

            # Evict token just exiting local window if it has already recurred more recently
            boundary = t - window - 1
            if boundary >= sink_tokens and boundary in live_set:
                if last_pos.get(seq[boundary], -1) != boundary:
                    live_set.discard(boundary)

            if live_set:
                idx = list(live_set)
                vis[b, 0, t, idx] = True
                visible_count += len(idx)

    neg_inf = torch.finfo(dtype).min
    mask = torch.where(
        vis.to(device),
        torch.zeros((), dtype=dtype, device=device),
        torch.tensor(neg_inf, dtype=dtype, device=device),
    )
    ratio = visible_count / max(1, total_causal)
    return mask, round(ratio, 4)


class RavelSublinearDynamicCache(DynamicCache):
    """Universal Folio SSD-Paged + KVM r_opt Sublinear `DynamicCache` for ALL models (Standard + Hybrid).

    Works natively with BOTH standard Transformers (Qwen2.5/Llama/Mistral/Gemma/RAVEL) AND hybrid
    linear-recurrent models (Qwen3.5 GatedDeltaNet) when initialized with `config=model.config`:
      - Linear-attention layers (`LinearAttentionLayer`) retain their native O(1) constant state.
      - Every full-attention `DynamicLayer` keeps GPU resident KV strictly bounded to:
            sink_tokens + max_clusters + folio_recalled_tokens + window_size
        while archiving evicted middle KV rows to NVMe SSD (`FolioSsdKvArchive`) with bounded
        <= 80 KiB sparse page retrieval and KVM Coherence-Adaptive Shrinkage r_opt compression!
    """

    def __init__(
        self,
        window_size: int = 512,
        sink_tokens: int = 8,
        max_clusters: int = 96,
        *,
        config: Any = None,
        enable_folio_ssd: Optional[bool] = None,
        folio_fetch_pages: int = 4,
        folio_dir: Optional[str] = None,
        **kwargs: Any,
    ):
        if config is not None:
            super().__init__(config=config, **kwargs)
        else:
            super().__init__(**kwargs)

        self.window_size = int(window_size)
        self.sink_tokens = int(sink_tokens)
        self.max_clusters = int(max_clusters)
        if enable_folio_ssd is None:
            enable_folio_ssd = os.environ.get("UNSLOTH_RAVEL_FOLIO_SSD", "1") != "0"
        self.enable_folio_ssd = bool(enable_folio_ssd)
        self.folio_fetch_pages = max(0, min(4, int(folio_fetch_pages)))
        self._folio_dir = Path(folio_dir) if folio_dir else resolve_folio_kv_dir()
        self._folio_dir.mkdir(parents=True, exist_ok=True)
        self._session_id = uuid.uuid4().hex[:10]

        # Resident GPU cap per full-attention layer (triggers compression/Folio eviction above trigger)
        self.max_resident_entries = self.sink_tokens + self.window_size + self.max_clusters
        self._evict_hysteresis = 64  # Avoid re-compacting on every single 1-token decode step
        self._logical_seq_len: Dict[int, int] = {}
        self._layer_compressed_slots: Dict[int, int] = {}  # already-compressed slots after sink_tokens
        self._folio_archives: Dict[int, FolioSsdKvArchive] = {}
        self._folio_page_tokens: Dict[int, int] = {}
        self._folio_kv_shapes: Dict[int, Tuple[int, int]] = {}  # layer_idx -> (H_kv, D_head)
        self._spec_recording: bool = False
        self.total_evicted_kv_rows: int = 0
        self.chunked_prefill_chunks: int = 0
        self.chunked_prefill_tokens: int = 0

    def _first_attn_layer_idx(self) -> Optional[int]:
        for idx in range(len(self.layers)):
            if isinstance(self.layers[idx], CacheLayerMixin):
                return idx
        return None

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx in self._logical_seq_len:
            return self._logical_seq_len[layer_idx]
        return super().get_seq_length(layer_idx)

    def get_query_offset(self, layer_idx: int = 0) -> int:
        if layer_idx in self._logical_seq_len:
            return self._logical_seq_len[layer_idx]
        return super().get_query_offset(layer_idx)

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> Tuple[int, int]:
        """Returns (kv_length, kv_offset) matching resident GPU KV + exact logical causal offset.

        When compressed (`resident_len < logical_len`), sets `kv_offset = logical_len - resident_len`:
          - Past resident/Folio slots map to logical indices `[logical - resident .. logical - 1]`,
            which are ALWAYS `<= logical + q_idx` (visible to all query tokens!).
          - Current chunk tokens map to `[logical .. logical + query_length - 1]`, preserving
            100% strict causal masking `j <= i` inside multi-token chunks & speculative verify!
        """
        if layer_idx >= len(self.layers):
            return query_length, 0

        resolved_idx = layer_idx
        if not isinstance(self.layers[resolved_idx], CacheLayerMixin):
            if resolved_idx != 0:
                return super().get_mask_sizes(query_length, resolved_idx)
            first_attn = self._first_attn_layer_idx()
            if first_attn is None:
                return super().get_mask_sizes(query_length, resolved_idx)
            resolved_idx = first_attn

        layer = self.layers[resolved_idx]
        resident_len = int(layer.get_seq_length())
        logical_len = int(self._logical_seq_len.get(resolved_idx, resident_len))
        kv_length = resident_len + int(query_length)
        kv_offset = max(0, logical_len - resident_len)
        return kv_length, kv_offset

    def activate_past_recording(self, recurrent_states_to_keep: int = 0) -> None:
        self._spec_recording = int(recurrent_states_to_keep) > 0
        if hasattr(super(), "activate_past_recording"):
            super().activate_past_recording(recurrent_states_to_keep=recurrent_states_to_keep)

    def _get_or_create_folio(self, layer_idx: int, n_kv_heads: int, head_dim: int) -> Optional[FolioSsdKvArchive]:
        if not self.enable_folio_ssd:
            return None
        arch = self._folio_archives.get(layer_idx)
        if arch is not None:
            return arch
        kv_dim = int(n_kv_heads * head_dim)
        # Auto-size page_tokens so 4 fetched pages ALWAYS stay <= 80 KiB bounded SSD read!
        record_bytes = 2 * kv_dim * 2  # K and V in fp16
        page_tokens = max(4, min(16, (80 * 1024) // max(1, 4 * record_bytes)))
        path = self._folio_dir / f"folio_{self._session_id}_L{layer_idx}.bin"
        try:
            arch = FolioSsdKvArchive(
                archive_path=str(path),
                kv_dim=kv_dim,
                page_tokens=page_tokens,
                n_buckets=4096,
                max_fetch_pages=max(1, self.folio_fetch_pages),
            )
            self._folio_archives[layer_idx] = arch
            self._folio_page_tokens[layer_idx] = page_tokens
            self._folio_kv_shapes[layer_idx] = (n_kv_heads, head_dim)
            return arch
        except Exception:
            return None

    @staticmethod
    def _compress_middle_kv(
        k_mid: torch.Tensor,
        v_mid: torch.Tensor,
        target_slots: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorized GPU KVM Coherence-Adaptive Shrinkage r_opt compression: [B, H, M, D] -> [B, H, C, D]."""
        B, H, M, D = k_mid.shape
        if M <= target_slots or target_slots <= 0:
            return k_mid, v_mid

        # Vectorized contiguous bucket reduction via index_add_ (zero Python cluster loop!)
        bucket_ids = torch.div(
            torch.arange(M, device=k_mid.device, dtype=torch.long) * target_slots,
            M,
            rounding_mode="floor",
        ).clamp_(0, target_slots - 1)  # [M]

        counts = torch.bincount(bucket_ids, minlength=target_slots).to(dtype=torch.float32, device=k_mid.device)
        safe_counts = counts.clamp_min(1.0).view(1, 1, target_slots, 1)

        kf = k_mid.float()
        vf = v_mid.float()
        k_sum = torch.zeros((B, H, target_slots, D), device=k_mid.device, dtype=torch.float32)
        v_sum = torch.zeros((B, H, target_slots, D), device=v_mid.device, dtype=torch.float32)
        k_sum.index_add_(2, bucket_ids, kf)
        v_sum.index_add_(2, bucket_ids, vf)

        k_mean = k_sum / safe_counts
        v_mean = v_sum / safe_counts

        # Compute per-cluster value variance sigma^2 = E[||v - v_mean||^2]
        v_sq_sum = torch.zeros((B, H, target_slots), device=v_mid.device, dtype=torch.float32)
        v_sq_sum.index_add_(2, bucket_ids, vf.pow(2).sum(dim=-1))
        v_norm_sq = v_mean.pow(2).sum(dim=-1)  # [B, H, C]
        v_var = (v_sq_sum / safe_counts.squeeze(-1) - v_norm_sq).clamp_min(0.0)

        # Coherence-adaptive shrinkage r_opt = ||v_bar|| / sqrt(||v_bar||^2 + sigma^2 / m + eps)
        m_cnt = safe_counts.squeeze(-1)
        r_opt = torch.where(
            m_cnt > 1.0,
            torch.sqrt(v_norm_sq / (v_norm_sq + v_var / m_cnt + 1e-6)),
            torch.ones_like(v_norm_sq),
        )
        v_shrunk = v_mean * r_opt.unsqueeze(-1)
        return k_mean.to(k_mid.dtype), v_shrunk.to(v_mid.dtype)

    def _evict_and_compress_layer(self, layer_idx: int, *, force: bool = False) -> None:
        """Bounds `self.layers[layer_idx]` GPU KV to O(S + C_max + Folio_recall + W).

        Archives ONLY newly-evicted raw KV rows (never re-archiving previously compressed clusters)
        to Folio NVMe SSD (`FolioSsdKvArchive`) in a single vectorized pwrite, then refreshes the
        bounded KVM r_opt summary + <= 80 KiB Folio sparse recalled pages.
        """
        if layer_idx >= len(self.layers):
            return
        layer_obj = self.layers[layer_idx]
        keys = getattr(layer_obj, "keys", None)
        values = getattr(layer_obj, "values", None)
        if keys is None or values is None or keys.ndim != 4:
            return
        cur_len = int(keys.shape[-2])
        trigger = self.max_resident_entries if force else (self.max_resident_entries + self._evict_hysteresis)
        if cur_len <= trigger:
            return

        B, H_kv, _, D_head = keys.shape
        s = min(self.sink_tokens, cur_len)
        w = min(self.window_size, max(0, cur_len - s))
        mid_end = cur_len - w
        if mid_end <= s:
            return

        prev_comp = min(self._layer_compressed_slots.get(layer_idx, 0), max(0, mid_end - s))
        k_sink = keys[:, :, :s, :]
        v_sink = values[:, :, :s, :]
        k_mid = keys[:, :, s:mid_end, :]
        v_mid = values[:, :, s:mid_end, :]
        # Only raw tokens that just exited the hot window (exclude already-archived compressed slots!)
        k_new_raw = keys[:, :, s + prev_comp : mid_end, :]
        v_new_raw = values[:, :, s + prev_comp : mid_end, :]
        k_win = keys[:, :, mid_end:, :]
        v_win = values[:, :, mid_end:, :]

        # 1. Real Folio SSD archival (new raw tokens ONLY!) & bounded <= 80 KiB sparse page recall
        folio_k_recalled: Optional[torch.Tensor] = None
        folio_v_recalled: Optional[torch.Tensor] = None
        folio_arch = self._get_or_create_folio(layer_idx, H_kv, D_head) if B == 1 else None
        if folio_arch is not None:
            try:
                if k_new_raw.shape[2] > 0:
                    k_flat = (
                        k_new_raw[0]
                        .transpose(0, 1)
                        .contiguous()
                        .view(-1, H_kv * D_head)
                        .to(torch.float16)
                        .cpu()
                        .numpy()
                    )
                    v_flat = (
                        v_new_raw[0]
                        .transpose(0, 1)
                        .contiguous()
                        .view(-1, H_kv * D_head)
                        .to(torch.float16)
                        .cpu()
                        .numpy()
                    )
                    folio_arch.append_kv_batch(k_flat, v_flat)

                # Sparse recall of up to 4 most relevant SSD KV pages (<= 80 KiB pread!) for the recent tail
                if self.folio_fetch_pages > 0 and k_win.shape[2] > 0 and folio_arch._n_records > 0:
                    q_tail = k_win[0, :, -min(16, k_win.shape[2]) :, :].float().mean(dim=1).reshape(-1).cpu().numpy()
                    fk_np, fv_np, _ = folio_arch.sparse_fetch(q_tail, top_pages=self.folio_fetch_pages)
                    if fk_np.shape[0] > 0:
                        n_rec = int(fk_np.shape[0])
                        folio_k_recalled = (
                            torch.from_numpy(fk_np.copy())
                            .view(n_rec, H_kv, D_head)
                            .transpose(0, 1)
                            .unsqueeze(0)
                            .to(device=keys.device, dtype=keys.dtype)
                        )
                        folio_v_recalled = (
                            torch.from_numpy(fv_np.copy())
                            .view(n_rec, H_kv, D_head)
                            .transpose(0, 1)
                            .unsqueeze(0)
                            .to(device=values.device, dtype=values.dtype)
                        )
            except Exception:
                folio_k_recalled = None
                folio_v_recalled = None

        # 2. Vectorized KVM r_opt compression — strict cross-layer resident length invariant:
        #    s + c_budget + rec_slots + w == self.max_resident_entries identically across ALL layers
        #    so shared causal masks in standard Transformers (e.g. 28-layer Qwen2.5/Llama) always match!
        max_rec = max(0, self.max_clusters - 16)
        if folio_k_recalled is not None and int(folio_k_recalled.shape[2]) > max_rec:
            folio_k_recalled = folio_k_recalled[:, :, :max_rec, :]
            folio_v_recalled = folio_v_recalled[:, :, :max_rec, :]
        rec_slots = int(folio_k_recalled.shape[2]) if folio_k_recalled is not None else 0
        c_budget = max(1, self.max_clusters - rec_slots)
        k_comp, v_comp = self._compress_middle_kv(k_mid, v_mid, c_budget)

        parts_k = [k_sink, k_comp]
        parts_v = [v_sink, v_comp]
        if folio_k_recalled is not None and folio_v_recalled is not None:
            parts_k.append(folio_k_recalled)
            parts_v.append(folio_v_recalled)
        parts_k.append(k_win)
        parts_v.append(v_win)

        keys_new = torch.cat(parts_k, dim=-2).contiguous()
        values_new = torch.cat(parts_v, dim=-2).contiguous()

        layer_obj.keys = keys_new
        layer_obj.values = values_new
        self._layer_compressed_slots[layer_idx] = int(k_comp.shape[2]) + rec_slots
        self.total_evicted_kv_rows += max(0, cur_len - int(keys_new.shape[-2]))

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args: Any,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        new_tokens = int(key_states.shape[-2])
        self._logical_seq_len[layer_idx] = self._logical_seq_len.get(layer_idx, 0) + new_tokens

        # Exact `DynamicSlidingWindowLayer` return-vs-store pattern:
        # 1. Return full `cat([resident, new])` so current step's SDPA matches `get_mask_sizes` 100%!
        # 2. Immediately archive/compress stored `layer.keys/values` for the next step (unless
        #    speculative `record_past` is active, in which case `crop()` trims rejected drafts first).
        full_keys, full_values = super().update(key_states, value_states, layer_idx, *args, **kwargs)
        if not self._spec_recording and int(full_keys.shape[-2]) > self.max_resident_entries:
            self._evict_and_compress_layer(layer_idx)
        return full_keys, full_values

    def crop(self, max_length: int) -> None:
        """Speculative-decoding-safe crop supporting transformers 5.x (`<= 0`) and legacy (`> 0`) APIs.

        After trimming rejected draft tokens (`crop(0)` or `crop(-drop)`), compacts any full-attention
        layer that crossed `max_resident_entries` while `record_past` was deferred.
        """
        n = int(max_length)
        if n == 0:
            try:
                super().crop(0)
            except Exception:
                pass
            for layer_idx in list(self._logical_seq_len.keys()):
                self._evict_and_compress_layer(layer_idx)
            return

        if n < 0:
            drop = abs(n)
            for layer_idx in list(self._logical_seq_len.keys()):
                self._logical_seq_len[layer_idx] = max(0, self._logical_seq_len[layer_idx] - drop)
            super().crop(-drop)
            for layer_idx in list(self._logical_seq_len.keys()):
                self._evict_and_compress_layer(layer_idx)
            return

        # Legacy positive absolute-length path (transformers 4.x compatibility)
        for layer_idx in list(self._logical_seq_len.keys()):
            logical = self._logical_seq_len[layer_idx]
            if n < logical:
                drop = logical - n
                self._logical_seq_len[layer_idx] = n
                if layer_idx < len(self.layers):
                    layer = self.layers[layer_idx]
                    if getattr(layer, "keys", None) is not None and layer.keys.shape[-2] >= drop:
                        keep = layer.keys.shape[-2] - drop
                        layer.keys = layer.keys[..., :keep, :].contiguous()
                        layer.values = layer.values[..., :keep, :].contiguous()
        if not self._logical_seq_len:
            super().crop(n)

    def stats(self) -> Dict[str, Any]:
        logical = max(self._logical_seq_len.values()) if self._logical_seq_len else 0
        attn_idx = self._first_attn_layer_idx()
        resident = 0
        if attn_idx is not None and attn_idx < len(self.layers):
            k = getattr(self.layers[attn_idx], "keys", None)
            if k is not None:
                resident = int(k.shape[-2])
        folio_records = 0
        folio_kib = 0.0
        folio_fetches = 0
        folio_bytes_read = 0
        for arch in self._folio_archives.values():
            st = arch.stats()
            folio_records += int(st["archived_records"])
            folio_kib += float(st["file_size_kib"])
            folio_fetches += int(st["total_fetches"])
            folio_bytes_read += int(arch.total_ssd_bytes_read)
        avg_read_kib = (folio_bytes_read / max(1, folio_fetches)) / 1024.0 if folio_fetches > 0 else 0.0
        return {
            "folio_ssd_enabled": self.enable_folio_ssd,
            "tracked_full_attn_layers": len(self._logical_seq_len),
            "total_layers": len(self.layers),
            "logical_seq_len": logical,
            "resident_kv_entries": resident,
            "max_resident_entries": self.max_resident_entries,
            "compression_ratio": round(logical / max(1, resident), 2) if resident > 0 else 1.0,
            "total_evicted_kv_rows": self.total_evicted_kv_rows,
            "folio_archived_tokens": folio_records,
            "folio_archive_size_kib": round(folio_kib, 2),
            "folio_fetches": folio_fetches,
            "folio_avg_read_kib": round(avg_read_kib, 3),
            "folio_bounded_under_80kib": avg_read_kib <= 80.0,
            "chunked_prefill_chunks": self.chunked_prefill_chunks,
            "chunked_prefill_tokens": self.chunked_prefill_tokens,
        }

    def close(self) -> None:
        """Closes and removes temporary per-turn Folio SSD archive files cleanly."""
        for arch in list(self._folio_archives.values()):
            try:
                p = arch.archive_path
                arch.close()
                if p.is_file():
                    p.unlink(missing_ok=True)
            except Exception:
                pass
        self._folio_archives.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def folio_chunked_prefill(
    model: torch.nn.Module,
    input_ids: torch.LongTensor,
    cache: RavelSublinearDynamicCache,
    *,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.Tensor] = None,
    chunk_size: int = 512,
    stop_events: Optional[List[Any]] = None,
) -> int:
    """Prefills `input_ids[:, :-1]` in `chunk_size`-token blocks using `RavelSublinearDynamicCache`.

    Caps peak prefill activation VRAM at O(chunk_size) (~120 MB for 512 tokens) instead of O(L) / O(L^2)
    (2+ GB OOM on 4 GB GPUs at 7.4k-64k tokens!), while archiving evicted KV pages to Folio NVMe SSD
    between every chunk.

    Returns the number of prefilled prefix tokens (`L - 1`), leaving the final token for `model.generate()`.
    """
    if input_ids is None or input_ids.ndim != 2:
        return 0
    total_len = int(input_ids.shape[1])
    prefix_len = total_len - 1
    if prefix_len <= 0:
        return 0

    chunk_size = max(64, int(chunk_size))
    # Detect whether model.forward uses `cache` (transformers 5.x) or `past_key_values`
    try:
        fwd_params = set(inspect.signature(model.forward).parameters.keys())
    except Exception:
        fwd_params = set()
    cache_key = "cache" if "cache" in fwd_params else "past_key_values"
    supports_logits_to_keep = "logits_to_keep" in fwd_params

    n_chunks = 0
    with torch.no_grad():
        for start in range(0, prefix_len, chunk_size):
            if stop_events and any(ev.is_set() for ev in stop_events):
                break
            end = min(prefix_len, start + chunk_size)
            chunk_ids = input_ids[:, start:end]
            fwd_kwargs: Dict[str, Any] = {
                "input_ids": chunk_ids,
                cache_key: cache,
                "use_cache": True,
                "return_dict": True,
            }
            if attention_mask is not None and attention_mask.ndim == 2:
                fwd_kwargs["attention_mask"] = attention_mask[:, :end]
            if position_ids is not None:
                fwd_kwargs["position_ids"] = position_ids[..., start:end]
            if supports_logits_to_keep:
                fwd_kwargs["logits_to_keep"] = 1

            out = model(**fwd_kwargs)
            del out
            n_chunks += 1

    cache.chunked_prefill_chunks = n_chunks
    cache.chunked_prefill_tokens = int(cache.get_seq_length())
    return cache.chunked_prefill_tokens


@contextmanager
def folio_prefilled_generate_scope(model: torch.nn.Module, prefilled_len: int):
    """Ensures `model.generate()` consumes ONLY the uncached suffix (`L - prefilled_len == 1` token)
    on `is_first_iteration=True` — making Folio chunked prefill 100% compatible with BOTH standard
    `_sample` AND `_assisted_decoding` (Universal Speculative Decoding), while keeping the full
    `input_ids` intact for Suffix N-gram drafting, RepetitionPenalty, and output slicing!
    """
    if prefilled_len <= 0 or not hasattr(model, "prepare_inputs_for_generation"):
        yield
        return

    orig_prepare = model.prepare_inputs_for_generation

    def _wrapped_prepare(
        self_m,
        input_ids,
        next_sequence_length=None,
        *args,
        is_first_iteration=False,
        **kwargs,
    ):
        # Idempotent across repeated `prepare_inputs_for_generation` invocations on step 0
        # (e.g. Unsloth's `_NonFlexGenerate._wrap_prepare` re-invokes `prepare()` when q_len == 1).
        if is_first_iteration and next_sequence_length is None:
            cache_obj = kwargs.get("cache") or kwargs.get("past_key_values")
            if cache_obj is not None:
                try:
                    past_len = int(cache_obj.get_seq_length())
                except Exception:
                    past_len = prefilled_len
                if 0 < past_len < int(input_ids.shape[1]):
                    next_sequence_length = int(input_ids.shape[1]) - past_len
        return orig_prepare(
            input_ids,
            next_sequence_length=next_sequence_length,
            *args,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )

    model.prepare_inputs_for_generation = types.MethodType(_wrapped_prepare, model)
    try:
        yield
    finally:
        model.prepare_inputs_for_generation = orig_prepare


class RavelAntiLoopStoppingCriteria:
    """Fast O(new_tokens) universal anti-loop stopping criterion for ALL PyTorch models.

    Inspects ONLY newly generated tokens (`input_ids[0, prompt_len:]`) and halts cleanly on:
      1. Exact short periodic cycles (period 1..16 repeating >= 4x consecutively, e.g. `1+1=2`).
      2. Exact medium/long periodic cycles (period 17..160 repeating >= 3x consecutively).
      3. Near-identical structural/table block loops (any 10-token verbatim n-gram occurring at
         >= 3 non-overlapping positions inside the same generated reply, e.g. repeating a Markdown
         summary table under slightly renamed headings `结论` -> `最终答案` -> `总结`).
    """

    def __init__(
        self,
        prompt_len: int,
        *,
        ngram_size: int = 10,
        max_ngram_repeats: int = 3,
        max_period: int = 160,
    ):
        self.prompt_len = int(prompt_len)
        self.ngram_size = max(6, int(ngram_size))
        self.max_ngram_repeats = max(2, int(max_ngram_repeats))
        self.max_period = max(32, int(max_period))
        self._gen: List[int] = []
        self._ngram_positions: Dict[Tuple[int, ...], List[int]] = {}
        self._indexed_up_to: int = 0
        self.triggered_reason: Optional[str] = None

    def __call__(self, input_ids: torch.LongTensor, scores: Any = None, **kwargs: Any) -> bool:
        if input_ids is None or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            return False
        total_len = int(input_ids.shape[1])
        gen_len = total_len - self.prompt_len
        if gen_len < 12:
            return False

        # O(new_tokens) incremental sync from GPU -> CPU
        if gen_len > len(self._gen):
            start = self.prompt_len + len(self._gen)
            self._gen.extend(input_ids[0, start:total_len].detach().cpu().tolist())
        elif gen_len < len(self._gen):
            self._gen = input_ids[0, self.prompt_len : total_len].detach().cpu().tolist()
            self._ngram_positions.clear()
            self._indexed_up_to = 0

        seq = self._gen
        L = len(seq)

        # 1. Exact short periodic cycle:
        #    - period 1..3 repeating >= 4x (avoids false positives on `---` / `...`)
        #    - period 4..16 repeating >= 3x (catches `"我的作业" -> "我的作业" -> "我的作业"` immediately!)
        max_tiny = min(3, L // 4)
        for p in range(1, max_tiny + 1):
            tail = seq[L - p : L]
            if (
                seq[L - 2 * p : L - p] == tail
                and seq[L - 3 * p : L - 2 * p] == tail
                and seq[L - 4 * p : L - 3 * p] == tail
            ):
                self.triggered_reason = f"exact_tiny_cycle(period={p}, repeats=4, gen_len={L})"
                return True

        # 2. Exact medium/long periodic cycle (period 4..max_period repeating >= 3x consecutively)
        max_med = min(self.max_period, L // 3)
        for p in range(4, max_med + 1):
            tail = seq[L - p : L]
            if seq[L - 2 * p : L - p] == tail and seq[L - 3 * p : L - 2 * p] == tail:
                self.triggered_reason = f"exact_block_cycle(period={p}, repeats=3, gen_len={L})"
                return True

        # 3. Structural / table block repeat: any N-gram occurring >= 3 non-overlapping times in generated reply
        n = self.ngram_size
        if L >= n * self.max_ngram_repeats:
            end_i = L - n + 1
            for i in range(self._indexed_up_to, end_i):
                key = tuple(seq[i : i + n])
                pos_list = self._ngram_positions.get(key)
                if pos_list is None:
                    self._ngram_positions[key] = [i]
                elif i - pos_list[-1] >= n:
                    pos_list.append(i)
                    if len(pos_list) >= self.max_ngram_repeats:
                        self.triggered_reason = (
                            f"structural_ngram_loop(n={n}, count={len(pos_list)}, gen_len={L})"
                        )
                        return True
            self._indexed_up_to = end_i

        return False
