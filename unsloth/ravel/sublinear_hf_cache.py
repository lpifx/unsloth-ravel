"""Sublinear KV Cache & Ledger Last-Occurrence Mask for HuggingFace / Unsloth Studio.

Brings RAVEL's sublinear context mechanisms natively into BOTH Unsloth Studio training and
HuggingFace PyTorch inference (`model.generate`):
1. `RavelSublinearDynamicCache(DynamicCache)`:
   Bounds per-layer GPU KV residency to O(sink_tokens + window_size + max_clusters) regardless
   of context length T, by compressing evicted middle KV rows via KVM Coherence-Adaptive
   Shrinkage r_opt while preserving exact logical sequence positions for RoPE.
2. `build_ledger_sublinear_causal_mask`:
   Constructs the exact Ledger Last-Occurrence sublinear causal attention mask (retaining
   attention sinks, local window W, and only the latest occurrence of recurring token types)
   for RAVEL training inside Unsloth Studio.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
from transformers.cache_utils import DynamicCache

from .model import KvmAdaptiveCompressor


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
    mask = torch.where(vis.to(device), torch.zeros((), dtype=dtype, device=device), torch.tensor(neg_inf, dtype=dtype, device=device))
    ratio = visible_count / max(1, total_causal)
    return mask, round(ratio, 4)


class RavelSublinearDynamicCache(DynamicCache):
    """Drop-in HuggingFace `DynamicCache` subclass with bounded O(S + W + C_max) GPU KV memory.

    Keeps `sink_tokens` initial tokens + `window_size` most recent tokens verbatim, and compresses
    older middle KV pairs into at most `max_clusters` slots via KVM Coherence-Adaptive Shrinkage r_opt.
    """

    def __init__(
        self,
        window_size: int = 256,
        sink_tokens: int = 4,
        max_clusters: int = 64,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.window_size = int(window_size)
        self.sink_tokens = int(sink_tokens)
        self.max_clusters = int(max_clusters)
        self.max_resident_entries = self.sink_tokens + self.window_size + self.max_clusters
        self._logical_seq_len: dict[int, int] = {}
        self.total_evicted_kv_rows: int = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx in self._logical_seq_len:
            return self._logical_seq_len[layer_idx]
        return super().get_seq_length(layer_idx)

    def crop(self, max_length: int) -> None:
        """Speculative-decoding-safe crop supporting transformers 5.x relative (`<= 0`) and legacy (`> 0`) APIs.

        In transformers 5.x, `_assisted_decoding` calls `cache.crop(-number_of_tokens_to_crop)`:
          - `max_length == 0`: remove 0 tokens (MUST NOT wipe the cache!)
          - `max_length < 0`: remove `abs(max_length)` tokens from the uncompressed tail
        Legacy transformers 4.x callers pass `max_length > 0` as the desired absolute length.
        """
        n = int(max_length)
        if n == 0:
            # In transformers 5.x, crop(0) means "remove 0 tokens" (e.g. all draft tokens accepted).
            try:
                super().crop(0)
            except Exception:
                pass
            return

        if n < 0:
            drop = abs(n)
            for layer_idx in list(self._logical_seq_len.keys()):
                self._logical_seq_len[layer_idx] = max(0, self._logical_seq_len[layer_idx] - drop)
            super().crop(-drop)
            return

        # Legacy positive absolute-length path (transformers 4.x compatibility)
        for layer_idx in list(self._logical_seq_len.keys()):
            logical = self._logical_seq_len[layer_idx]
            if n < logical:
                drop = logical - n
                self._logical_seq_len[layer_idx] = n
                if hasattr(self, "layers") and layer_idx < len(self.layers):
                    layer = self.layers[layer_idx]
                    if getattr(layer, "keys", None) is not None and layer.keys.shape[-2] >= drop:
                        keep = layer.keys.shape[-2] - drop
                        layer.keys = layer.keys[..., :keep, :].contiguous()
                        layer.values = layer.values[..., :keep, :].contiguous()
                elif hasattr(self, "key_cache") and layer_idx < len(self.key_cache):
                    if self.key_cache[layer_idx].shape[-2] >= drop:
                        keep = self.key_cache[layer_idx].shape[-2] - drop
                        self.key_cache[layer_idx] = self.key_cache[layer_idx][..., :keep, :].contiguous()
                        self.value_cache[layer_idx] = self.value_cache[layer_idx][..., :keep, :].contiguous()
        if not self._logical_seq_len:
            super().crop(n)

    def _compress_middle_kv(
        self,
        k_mid: torch.Tensor,
        v_mid: torch.Tensor,
        target_slots: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compresses middle KV [B, H, M, D] -> [B, H, target_slots, D] with KVM r_opt shrinkage."""
        B, H, M, D = k_mid.shape
        if M <= target_slots:
            return k_mid, v_mid
        # Partition M older KV rows into `target_slots` contiguous chunks and apply coherence shrinkage r_opt
        # Pad M to a multiple of target_slots cleanly using chunk boundaries
        k_out = torch.empty((B, H, target_slots, D), device=k_mid.device, dtype=k_mid.dtype)
        v_out = torch.empty((B, H, target_slots, D), device=v_mid.device, dtype=v_mid.dtype)
        edges = torch.linspace(0, M, steps=target_slots + 1).long().tolist()
        for c in range(target_slots):
            s0, s1 = edges[c], max(edges[c] + 1, edges[c + 1])
            s1 = min(s1, M)
            kc = k_mid[:, :, s0:s1, :].float()
            vc = v_mid[:, :, s0:s1, :].float()
            m_cnt = kc.shape[2]
            k_mean = kc.mean(dim=2)
            v_mean = vc.mean(dim=2)
            if m_cnt > 1:
                # Coherence-adaptive shrinkage r_opt = ||v_bar|| / sqrt(||v_bar||^2 + sigma^2 / m + eps)
                v_var = (vc - v_mean.unsqueeze(2)).pow(2).sum(dim=-1).mean(dim=2)  # [B, H]
                v_norm_sq = v_mean.pow(2).sum(dim=-1)                              # [B, H]
                r_opt = torch.sqrt(v_norm_sq / (v_norm_sq + v_var / m_cnt + 1e-6)) # [B, H]
                v_shrunk = v_mean * r_opt.unsqueeze(-1)
            else:
                v_shrunk = v_mean
            k_out[:, :, c, :] = k_mean.to(k_mid.dtype)
            v_out[:, :, c, :] = v_shrunk.to(v_mid.dtype)
        return k_out, v_out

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

        keys, values = super().update(key_states, value_states, layer_idx, *args, **kwargs)
        cur_len = int(keys.shape[-2])

        if cur_len > self.max_resident_entries:
            s = self.sink_tokens
            w = self.window_size
            c_max = self.max_clusters
            k_sink = keys[:, :, :s, :]
            v_sink = values[:, :, :s, :]
            k_mid = keys[:, :, s : cur_len - w, :]
            v_mid = values[:, :, s : cur_len - w, :]
            k_win = keys[:, :, cur_len - w :, :]
            v_win = values[:, :, cur_len - w :, :]

            k_comp, v_comp = self._compress_middle_kv(k_mid, v_mid, c_max)
            keys_new = torch.cat([k_sink, k_comp, k_win], dim=-2).contiguous()
            values_new = torch.cat([v_sink, v_comp, v_win], dim=-2).contiguous()

            # Write back bounded tensors into DynamicCache layer storage
            layer_obj = self.layers[layer_idx]
            if hasattr(layer_obj, "keys") and hasattr(layer_obj, "values"):
                layer_obj.keys = keys_new
                layer_obj.values = values_new
            self.total_evicted_kv_rows += (cur_len - int(keys_new.shape[-2]))
            return keys_new, values_new

        return keys, values

    def stats(self) -> dict:
        logical = max(self._logical_seq_len.values()) if self._logical_seq_len else 0
        resident = int(self.layers[0].keys.shape[-2]) if (self.layers and getattr(self.layers[0], "keys", None) is not None) else 0
        return {
            "logical_seq_len": logical,
            "resident_kv_entries": resident,
            "max_resident_entries": self.max_resident_entries,
            "compression_ratio": round(logical / max(1, resident), 2) if resident > 0 else 1.0,
            "total_evicted_kv_rows": self.total_evicted_kv_rows,
        }
