"""Live RMR-0.4 (librmr) + RAVEL Dual-Stream Reversible Runtime Bridge for PyTorch / Unsloth Studio.

Unifies Studio's PyTorch safetensors inference backend with the exact same architecture running in
our modded C++ `llama.cpp-ravel` server:
  1. Multi-process safe RMR-0.4 (`librmr`) client with cross-process `flock` and `.rmr`/`.rmr.wal`
     disk-signature auto-reload so PyTorch safetensors chat, GGUF `llama-server` chat, and
     `/api/ravel/rmr/*` share a single coherent MVCC + FHRR VSA + Beta-Bernoulli memory store.
  2. RMR-0.4 Phase 1 online VSA + CBR retrieval injection & `NEED_VERIFY` epistemic gating.
  3. RMR-0.4 Phase 2 live hidden-state sentinel bridge (Sec 3.2 & 9.2):
     `h' = NormPreserve(h + tanh(gamma_bridge) * rms(h) * W_o v_out)`, strictly ZERO on Null Slot /
     `need_verify`, and injected exclusively into the secondary stream `y2` when Dual-Stream RAVEL
     coupling is active (leaving companion stream `y1` untouched per Proposition 2).
  4. Model-agnostic RAVEL Invertible Affine Dual-Stream Reversible forward hooks (`gamma` read from
     `ravel_metadata.json`, default 0.75) that execute the exact `ravel_trainer.py` equations:
         y1 = (1 - gamma) * x1 + gamma * x2 + Mixer(Norm(x2))
         y2 = (1 - gamma) * x2 + gamma * y1 + FFN(Norm(y1))
         h_out = Norm(0.5 * (y1 + y2))
     without altering KV cache or hybrid GatedDeltaNet recurrent cache signatures.
  5. Online L1 (explicit user memory) / L2 (substantive turn) episodic writeback obeying `librmr`'s
     strict `L0 > L1 > L2` authority hierarchy, plus atomic per-turn execution telemetry.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .paths import get_librmr_py_dir, get_rmr_db_path

_LIBRMR_PY_DIR = get_librmr_py_dir()

_EXPLICIT_MEMORY_PATTERNS = (
    "记住",
    "记下",
    "请记",
    "帮我记",
    "以后叫我",
    "我叫",
    "我的名字",
    "我的偏好",
    "remember that",
    "remember this",
    "please remember",
    "my name is",
    "call me ",
    "note that",
)

_GREETING_ONLY = {
    "你好",
    "您好",
    "hi",
    "hello",
    "hey",
    "哈喽",
    "在吗",
    "测试",
    "test",
    "ok",
    "好的",
    "谢谢",
    "thanks",
}


def resolve_rmr_db_path() -> str:
    """Shared RMR DB path across Studio PyTorch inference, GGUF llama-server, and /api/ravel/rmr."""
    return get_rmr_db_path()


def resolve_trace_path() -> Path:
    custom = os.environ.get("RAVEL_PYTORCH_TRACE_PATH")
    if custom:
        return Path(custom)
    db_parent = Path(resolve_rmr_db_path()).parent
    return db_parent / "last_pytorch_rmr_trace.json"


def _import_rmr_py():
    if _LIBRMR_PY_DIR.exists() and str(_LIBRMR_PY_DIR) not in sys.path:
        sys.path.insert(0, str(_LIBRMR_PY_DIR))
    import rmr_py

    return rmr_py


def _file_sig(path: Path) -> Tuple[int, int]:
    try:
        st = path.stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (0, 0)


class SharedRmrStore:
    """Thread-safe, multi-process coherent wrapper over C++17 `librmr`."""

    def __init__(self, db_path: Optional[str] = None, dim: int = 128, max_slots: int = 1024):
        self.db_path = db_path or resolve_rmr_db_path()
        self.dim = dim
        self.max_slots = max_slots
        self._lock = threading.RLock()
        self._client = None
        self._snap_path = Path(f"{self.db_path}.rmr")
        self._wal_path = Path(f"{self.db_path}.rmr.wal")
        self._lock_path = Path(f"{self.db_path}.lock")
        self._disk_sig: Tuple[Tuple[int, int], Tuple[int, int]] = ((0, 0), (0, 0))

    def _current_disk_sig(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        return (_file_sig(self._snap_path), _file_sig(self._wal_path))

    def _ensure_open_locked(self, force_reload: bool = False):
        sig = self._current_disk_sig()
        if self._client is not None and not force_reload and sig == self._disk_sig:
            return self._client
        rmr_py = _import_rmr_py()
        self._snap_path.parent.mkdir(parents=True, exist_ok=True)
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
        self._client = rmr_py.RmrMemoryClient(self.db_path, dim=self.dim, max_slots=self.max_slots)
        self._disk_sig = self._current_disk_sig()
        return self._client

    def _acquire_file_lock(self, shared: bool):
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        f = open(self._lock_path, "a+")
        fcntl.flock(f.fileno(), fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        return f

    @staticmethod
    def _release_file_lock(f) -> None:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        finally:
            f.close()

    def retrieve(self, query_text: str, context_tag: str = "default", top_k: int = 4) -> Dict[str, Any]:
        with self._lock:
            lf = self._acquire_file_lock(shared=True)
            try:
                client = self._ensure_open_locked()
                return client.retrieve_text(query_text, context_tag=context_tag, top_k=top_k)
            finally:
                self._release_file_lock(lf)

    def retrieve_text(self, query_text: str, context_tag: str = "default", top_k: int = 4) -> Dict[str, Any]:
        return self.retrieve(query_text, context_tag=context_tag, top_k=top_k)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            lf = self._acquire_file_lock(shared=True)
            try:
                client = self._ensure_open_locked()
                return client.stats()
            finally:
                self._release_file_lock(lf)

    def store_cbr(self, **kwargs) -> int:
        with self._lock:
            lf = self._acquire_file_lock(shared=False)
            try:
                client = self._ensure_open_locked()
                rc = client.store_cbr(**kwargs)
                self._disk_sig = self._current_disk_sig()
                return rc
            finally:
                self._release_file_lock(lf)

    def refute_slot(self, slot_id: int, severity: float = 0.6, authority: int = 0) -> int:
        with self._lock:
            lf = self._acquire_file_lock(shared=False)
            try:
                client = self._ensure_open_locked()
                rc = client.refute_slot(slot_id=slot_id, severity=severity, authority=authority)
                self._disk_sig = self._current_disk_sig()
                return rc
            finally:
                self._release_file_lock(lf)

    def rollback(self, target_epoch: int) -> int:
        with self._lock:
            lf = self._acquire_file_lock(shared=False)
            try:
                client = self._ensure_open_locked()
                rc = client.rollback(target_epoch=target_epoch)
                self._disk_sig = self._current_disk_sig()
                return rc
            finally:
                self._release_file_lock(lf)

    def commit_chat_turn(
        self,
        user_text: str,
        assistant_text: str,
        model_name: str,
        context_tag: str = "default",
        cbr_injected: bool = False,
    ) -> Dict[str, Any]:
        """Stores durable L1 user facts or concise L2 dialogue cases under L0 > L1 > L2 authority."""
        if os.environ.get("RAVEL_RMR_AUTO_WRITE", "1") == "0":
            return {"committed": False, "reason": "disabled"}

        u_clean = _clean_for_memory(user_text)
        a_clean = _clean_for_memory(assistant_text)
        if not u_clean or u_clean.lower() in _GREETING_ONLY:
            return {"committed": False, "reason": "trivial_greeting"}

        # Never memorize raw tool-call XML or Studio attachment wrapper dumps (prevents L2 self-poisoning!)
        if any(tag in a_clean for tag in ("<tool_call>", "</tool_call>", "<function=")):
            return {"committed": False, "reason": "tool_call_output"}
        if any(tag in u_clean for tag in ("<pasted_text", ".unsloth_attachments/")):
            # Still allow explicit L1 user facts outside pasted attachments, but never raw attachment dumps
            if not any(pat in u_clean.lower() for pat in _EXPLICIT_MEMORY_PATTERNS):
                return {"committed": False, "reason": "attachment_dump"}

        lowered = u_clean.lower()
        is_explicit_l1 = any(pat in lowered for pat in _EXPLICIT_MEMORY_PATTERNS)

        if not is_explicit_l1:
            # Strict RMR-0.4 safety: unverified L2 dialogue auto-write is opt-in only (prevents model self-poisoning!)
            if os.environ.get("RAVEL_RMR_AUTO_WRITE_L2", "0") != "1":
                return {"committed": False, "reason": "l2_autowrite_disabled"}
            if cbr_injected:
                return {"committed": False, "reason": "recalled_from_rmr"}
            if len(u_clean) < 20 or len(a_clean) < 32:
                return {"committed": False, "reason": "too_short"}

        rmr_py = _import_rmr_py()
        with self._lock:
            lf = self._acquire_file_lock(shared=False)
            try:
                client = self._ensure_open_locked()
                existing = client.retrieve_text(u_clean[:512], context_tag=context_tag, top_k=2)
                if not is_explicit_l1 and existing.get("max_sim", 0.0) >= 0.78:
                    return {
                        "committed": False,
                        "reason": "already_memorized",
                        "max_sim": round(float(existing.get("max_sim", 0.0)), 4),
                    }

                authority = rmr_py.RMR_AUTH_L1_USER if is_explicit_l1 else rmr_py.RMR_AUTH_L2_MODEL
                auth_label = "L1" if is_explicit_l1 else "L2"
                sig_text = u_clean[:240]
                if is_explicit_l1:
                    root_cause = "User explicit memory (L1)"
                    summary = u_clean[:320]
                    verified_diff = f"User statement: {u_clean[:320]}"
                    utility_delta = 0.85
                else:
                    root_cause = f"Studio chat observation ({model_name})"
                    summary = f"Q: {u_clean[:160]} | A: {a_clean[:260]}"
                    verified_diff = a_clean[:360]
                    utility_delta = 0.55

                rc = client.store_cbr(
                    error_signature=sig_text,
                    root_cause=root_cause,
                    verified_diff=verified_diff,
                    source_file=f"studio_chat:{model_name}"[:120],
                    summary=summary,
                    context_tag=context_tag,
                    authority=authority,
                    utility_delta=utility_delta,
                )
                self._disk_sig = self._current_disk_sig()
                return {
                    "committed": rc >= 0,
                    "slot_id": int(rc),
                    "authority": auth_label,
                    "reason": "explicit_l1" if is_explicit_l1 else "dialogue_l2",
                }
            finally:
                self._release_file_lock(lf)


_GLOBAL_RMR_LOCK = threading.Lock()
_GLOBAL_RMR_STORES: Dict[str, SharedRmrStore] = {}


def get_shared_rmr_store(db_path: Optional[str] = None) -> SharedRmrStore:
    path = db_path or resolve_rmr_db_path()
    with _GLOBAL_RMR_LOCK:
        store = _GLOBAL_RMR_STORES.get(path)
        if store is None:
            store = SharedRmrStore(path)
            _GLOBAL_RMR_STORES[path] = store
        return store


def _clean_for_memory(text: str) -> str:
    if not text:
        return ""
    # Strip <think>...</think> blocks so internal reasoning doesn't pollute CBR slots
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def extract_last_user_text(messages: list) -> str:
    """Extracts the latest user message text from Studio's message list (handles multimodal parts)."""
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    txt = item.get("text") or item.get("content")
                    if isinstance(txt, str):
                        parts.append(txt)
            return "\n".join(parts).strip()
    return ""


def _build_query_slice(user_text: str) -> str:
    """Keeps long attached-document queries focused on both the topic header and the user's question."""
    text = user_text.strip()
    if len(text) <= 1536:
        return text
    return text[:768] + "\n" + text[-768:]


def _hadamard_project_v_out(v_out: np.ndarray, hidden_size: int) -> torch.Tensor:
    """Deterministic orthogonal Hadamard-sign block projection W_o * v_out (matches server-context.cpp)."""
    dim = int(len(v_out))
    if dim <= 0 or hidden_size <= 0:
        return torch.zeros(hidden_size, dtype=torch.float32)
    idx = np.arange(hidden_size, dtype=np.int64)
    signs = np.where((((idx // dim) + idx) & 1) != 0, -1.0, 1.0).astype(np.float32)
    proj = signs * v_out[idx % dim].astype(np.float32)
    rms = float(np.sqrt(np.mean(proj * proj) + 1e-8))
    proj = proj / rms
    return torch.from_numpy(proj)


def load_ravel_metadata(model_path: Optional[str]) -> Optional[Dict[str, Any]]:
    """Loads `ravel_metadata.json` from a local model directory if present."""
    if not model_path:
        return None
    try:
        p = Path(str(model_path))
        if p.is_file():
            p = p.parent
        meta_file = p / "ravel_metadata.json"
        if meta_file.is_file():
            return json.loads(meta_file.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def _resolve_backbone_and_layers(model: nn.Module) -> Tuple[Optional[nn.Module], Optional[nn.ModuleList], Optional[nn.Module]]:
    """Finds (backbone, layers, final_norm) across CausalLM, VLM (Qwen3.5), and PeftModel wrappers."""
    cur = model
    for _ in range(4):
        if hasattr(cur, "base_model") and cur.base_model is not cur and not hasattr(cur, "layers"):
            inner = getattr(cur.base_model, "model", cur.base_model)
            if inner is not cur:
                cur = inner
                continue
        break

    backbone = getattr(cur, "model", cur)
    if hasattr(backbone, "language_model"):
        backbone = backbone.language_model

    layers = getattr(backbone, "layers", None)
    norm = getattr(backbone, "norm", None) or getattr(backbone, "final_layernorm", None)
    if layers is None or not isinstance(layers, (nn.ModuleList, list)) or len(layers) == 0:
        return None, None, None
    return backbone, layers, norm


def _resolve_hidden_size(model: nn.Module, backbone: Optional[nn.Module]) -> int:
    cfg = getattr(model, "config", None)
    for obj in (getattr(cfg, "text_config", None), cfg, getattr(backbone, "config", None)):
        if obj is not None:
            hs = getattr(obj, "hidden_size", None)
            if isinstance(hs, int) and hs > 0:
                return hs
    emb = getattr(backbone, "embed_tokens", None)
    if emb is not None and hasattr(emb, "embedding_dim"):
        return int(emb.embedding_dim)
    return 0


class RavelDualStreamInferenceController:
    """Per-model PyTorch runtime wiring RAVEL Dual-Stream Coupling + RMR-0.4 Phase 2 Sentinel Bridge."""

    def __init__(
        self,
        model: nn.Module,
        model_path: Optional[str] = None,
        model_name: str = "",
        rmr_store: Optional[SharedRmrStore] = None,
    ):
        self.model = model
        self.model_path = str(model_path or "")
        self.model_name = model_name
        self.rmr_store = rmr_store or get_shared_rmr_store()
        self.metadata = load_ravel_metadata(model_path)

        force_dual = os.environ.get("UNSLOTH_RAVEL_FORCE_DUAL_STREAM", "0") == "1"
        disable_dual = os.environ.get("UNSLOTH_RAVEL_DUAL_STREAM", "1") == "0"
        has_ravel_meta = bool(
            self.metadata
            and str(self.metadata.get("architecture", "")).upper() == "LLM_ARCH_RAVEL"
        )
        self.dual_stream_enabled = (not disable_dual) and (has_ravel_meta or force_dual)
        self.rev_gamma = (
            float(self.metadata.get("rev_gamma", 0.75))
            if (self.metadata and "rev_gamma" in self.metadata)
            else float(os.environ.get("RAVEL_REV_GAMMA", "0.75"))
        )
        if not self.dual_stream_enabled:
            self.rev_gamma = 1.0

        self.backbone, self.layers, self.final_norm = _resolve_backbone_and_layers(model)
        self.num_layers = len(self.layers) if self.layers is not None else 0
        self.hidden_size = _resolve_hidden_size(model, self.backbone)
        self.bridge_layer = max(1, self.num_layers // 2) if self.num_layers > 1 else 0
        self.default_bridge_gamma = float(os.environ.get("RAVEL_RMR_BRIDGE_GAMMA", "0.02"))

        self._handles: List[Any] = []
        self._unwrapped_layers: List[nn.Module] = []
        self._state: Dict[str, Any] = {
            "x1": None,
            "x2": None,
            "h_mid": None,
            "y1": None,
            "bridge_cpu_vec": None,
            "bridge_device_vec": None,
            "bridge_gate": 0.0,
            "dual_layer_calls": 0,
            "bridge_inject_calls": 0,
        }
        self._turn_lock = threading.Lock()
        self._active_turn: Optional[Dict[str, Any]] = None
        self.last_trace: Optional[Dict[str, Any]] = None

        self._attach_hooks()

    def _apply_norm_preserving_bridge(self, h: torch.Tensor) -> torch.Tensor:
        gate = float(self._state["bridge_gate"])
        cpu_vec = self._state["bridge_cpu_vec"]
        if cpu_vec is None or abs(gate) <= 1e-6:
            return h
        dev_vec = self._state["bridge_device_vec"]
        if dev_vec is None or dev_vec.device != h.device:
            dev_vec = cpu_vec.to(device=h.device, dtype=torch.float32)
            self._state["bridge_device_vec"] = dev_vec
        if dev_vec.shape[-1] != h.shape[-1]:
            return h
        h_f = h.float()
        rms_orig = h_f.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        cand = h_f + gate * rms_orig * dev_vec.view(1, 1, -1)
        rms_cand = cand.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        out = (cand * (rms_orig / rms_cand)).to(h.dtype)
        self._state["bridge_inject_calls"] += 1
        return out

    def _disable_decode_cudagraphs(self) -> None:
        """Disable Unsloth CUDA-graph decode replay so every decode token runs live Dual-Stream & RMR hooks."""
        os.environ["UNSLOTH_DECODE_CUDA_GRAPHS"] = "0"
        try:
            from unsloth.models import _decode_graphs

            _decode_graphs.release_for_training(self.model, force=True)
        except Exception:
            pass

    def _unwrap_compiled_layer(self, layer: nn.Module) -> None:
        """Bypass Unsloth block-level torch.compile/CUDA-graph capture on hooked layers so every
        prefill & decode token executes exact Dual-Stream coupling and live RMR Phase 2 bridge."""
        fwd_fn = getattr(type(layer), "forward", None)
        orig_fwd = getattr(fwd_fn, "__wrapped__", None) or getattr(layer.forward, "__wrapped__", None)
        if orig_fwd is not None and callable(orig_fwd):
            # Unwrap nested wrappers if any
            while getattr(orig_fwd, "__wrapped__", None) is not None:
                orig_fwd = orig_fwd.__wrapped__
            layer.forward = types.MethodType(orig_fwd, layer)
            self._unwrapped_layers.append(layer)

    def _attach_hooks(self) -> None:
        if self.layers is None or self.num_layers == 0:
            self.dual_stream_enabled = False
            return

        if self.dual_stream_enabled and self.final_norm is not None:
            self._disable_decode_cudagraphs()
            gamma = float(self.rev_gamma)
            one_minus_gamma = 1.0 - gamma
            bridge_idx = self.bridge_layer
            state = self._state

            for idx, layer in enumerate(self.layers):
                in_ln = getattr(layer, "input_layernorm", None)
                post_ln = getattr(layer, "post_attention_layernorm", None)
                mlp = getattr(layer, "mlp", None)
                if in_ln is None or post_ln is None or mlp is None:
                    continue
                self._unwrap_compiled_layer(layer)

                def _make_layer_hooks(layer_idx: int):
                    def pre_in_ln(_mod, args):
                        h_in = args[0]
                        if layer_idx == 0:
                            state["x1"] = h_in
                        state["x2"] = h_in
                        state["h_mid"] = None
                        state["y1"] = None

                    def pre_post_ln(_mod, args):
                        h_mid = args[0]
                        x1 = state["x1"]
                        x2 = state["x2"]
                        if x1 is None or x2 is None or x1.shape != h_mid.shape:
                            state["h_mid"] = None
                            return None
                        state["h_mid"] = h_mid
                        y1 = h_mid + one_minus_gamma * (x1 - x2)
                        state["y1"] = y1
                        return (y1,)

                    def post_mlp(_mod, _args, out):
                        h_mid = state["h_mid"]
                        y1 = state["y1"]
                        x2 = state["x2"]
                        if h_mid is None or y1 is None or x2 is None:
                            return out
                        is_tup = isinstance(out, tuple)
                        ffn_delta = out[0] if is_tup else out
                        y2 = one_minus_gamma * x2 + gamma * y1 + ffn_delta
                        # Phase 2 RMR Sentinel Bridge on y2 ONLY (companion stream y1 untouched!)
                        if layer_idx == bridge_idx and state["bridge_cpu_vec"] is not None:
                            y2 = self._apply_norm_preserving_bridge(y2)
                        state["x1"] = y1
                        state["h_mid"] = None
                        state["dual_layer_calls"] += 1
                        adj = y2 - h_mid
                        return (adj,) + out[1:] if is_tup else adj

                    return pre_in_ln, pre_post_ln, post_mlp

                h1, h2, h3 = _make_layer_hooks(idx)
                self._handles.append(in_ln.register_forward_pre_hook(h1))
                self._handles.append(post_ln.register_forward_pre_hook(h2))
                self._handles.append(mlp.register_forward_hook(h3))

            def pre_final_norm(_mod, args):
                x1 = state["x1"]
                h_last = args[0]
                state["x1"] = None
                state["x2"] = None
                state["h_mid"] = None
                state["y1"] = None
                if x1 is not None and x1.shape == h_last.shape:
                    return (0.5 * (x1 + h_last),)
                return None

            self._handles.append(self.final_norm.register_forward_pre_hook(pre_final_norm))
        else:
            # Standard single-stream safetensors model: attach RMR-0.4 Phase 2 Sentinel Bridge only
            target_layer = self.layers[self.bridge_layer]
            self._unwrap_compiled_layer(target_layer)

            def post_bridge_layer(_mod, _args, out):
                if self._state["bridge_cpu_vec"] is None:
                    return out
                is_tup = isinstance(out, tuple)
                h = out[0] if is_tup else out
                h2 = self._apply_norm_preserving_bridge(h)
                return (h2,) + out[1:] if is_tup else h2

            self._handles.append(target_layer.register_forward_hook(post_bridge_layer))

    def detach(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()
        for layer in self._unwrapped_layers:
            layer.__dict__.pop("forward", None)
        self._unwrapped_layers.clear()
        self._clear_bridge_state()

    def _clear_bridge_state(self) -> None:
        self._state["x1"] = None
        self._state["x2"] = None
        self._state["h_mid"] = None
        self._state["y1"] = None
        self._state["bridge_cpu_vec"] = None
        self._state["bridge_device_vec"] = None
        self._state["bridge_gate"] = 0.0

    def begin_turn(
        self,
        messages: list,
        system_prompt: str = "",
        context_tag: str = "default",
    ) -> Tuple[list, str, Dict[str, Any]]:
        """Runs RMR-0.4 Phase 1 VSA+CBR retrieval & arms Phase 2 Hidden-State Sentinel Bridge."""
        rmr_enabled = os.environ.get("UNSLOTH_RAVEL_RMR_ENABLED", "1") != "0"
        user_text = extract_last_user_text(messages)
        is_tool_continuation = bool(
            messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "tool"
        )

        self._state["dual_layer_calls"] = 0
        self._state["bridge_inject_calls"] = 0
        self._clear_bridge_state()

        turn_info: Dict[str, Any] = {
            "enabled": rmr_enabled,
            "user_text": user_text,
            "is_tool_continuation": is_tool_continuation,
            "context_tag": context_tag,
            "db_path": self.rmr_store.db_path,
            "hits": 0,
            "max_sim": 0.0,
            "weighted_sigma": 0.5,
            "need_verify": True,
            "snapshot_epoch": 0,
            "cbr_injected": False,
            "cbr_preview": "",
            "bridge_armed": False,
            "bridge_gamma": self.default_bridge_gamma,
            "bridge_layer": self.bridge_layer,
            "error": None,
        }

        if not rmr_enabled or not user_text:
            self._active_turn = turn_info
            return messages, system_prompt, turn_info

        try:
            q_slice = _build_query_slice(user_text)
            qres = self.rmr_store.retrieve(q_slice, context_tag=context_tag, top_k=4)
            hits = qres.get("hits") or []
            need_verify = bool(qres.get("need_verify", True))
            max_sim = float(qres.get("max_sim", 0.0))
            weighted_sigma = float(qres.get("weighted_sigma", 0.5))
            cbr_context = str(qres.get("cbr_context") or "").strip()

            turn_info.update(
                {
                    "hits": len(hits),
                    "max_sim": round(max_sim, 4),
                    "weighted_sigma": round(weighted_sigma, 4),
                    "need_verify": need_verify,
                    "snapshot_epoch": int(qres.get("snapshot_epoch", 0)),
                    "hit_slots": [
                        {
                            "slot_id": h["slot_id"],
                            "sim": round(h["similarity"], 4),
                            "c": round(h["confidence_c"], 3),
                            "auth": f"L{h['authority']}",
                        }
                        for h in hits[:4]
                    ],
                }
            )

            # Arm Phase 2 Live Hidden-State Sentinel Bridge (strictly 0 when need_verify / empty!)
            v_out = qres.get("v_out")
            bridge_gamma = float(os.environ.get("RAVEL_RMR_BRIDGE_GAMMA", str(self.default_bridge_gamma)))
            if (
                len(hits) > 0
                and not need_verify
                and v_out is not None
                and self.hidden_size > 0
                and abs(bridge_gamma) > 1e-6
            ):
                proj = _hadamard_project_v_out(v_out, self.hidden_size)
                self._disable_decode_cudagraphs()
                self._state["bridge_cpu_vec"] = proj
                self._state["bridge_device_vec"] = None
                self._state["bridge_gate"] = float(math.tanh(bridge_gamma))
                turn_info["bridge_armed"] = True
                turn_info["bridge_gamma"] = bridge_gamma

            # Phase 1 Text CBR + optional NEED_VERIFY injection (matching server-context.cpp)
            # Strict authority filter: NEVER inject unverified L2 model outputs as "Verified CBR Memory"!
            has_trusted_hit = any(int(h.get("authority", 2)) <= 1 for h in hits)
            injected_parts: List[str] = []
            if cbr_context and has_trusted_hit:
                # Filter out any L2 case blocks if mixed with L0/L1 hits
                filtered_lines: List[str] = []
                skip_case = False
                for line in cbr_context.splitlines():
                    if line.startswith("- Case #"):
                        skip_case = "auth=L2" in line
                    if not skip_case:
                        filtered_lines.append(line)
                cleaned_cbr = "\n".join(filtered_lines).strip()
                if cleaned_cbr and "- Case #" in cleaned_cbr:
                    injected_parts.append(cleaned_cbr)
            if need_verify and os.environ.get("RAVEL_RMR_WARN_VERIFY", "0") == "1":
                injected_parts.append(
                    f"[RMR-0.4 NEED_VERIFY] Memory uncertainty is high (sigma={weighted_sigma:.4f}, "
                    f"max_sim={max_sim:.4f}). Verify against source code or tests before asserting."
                )

            if injected_parts:
                injected_block = "\n".join(injected_parts)
                already_injected = (
                    "[RMR-0.4" in (system_prompt or "")
                    or (
                        bool(messages)
                        and isinstance(messages[0], dict)
                        and messages[0].get("role") == "system"
                        and "[RMR-0.4" in str(messages[0].get("content") or "")
                    )
                )
                if not already_injected:
                    messages, system_prompt = _inject_into_system(messages, system_prompt, injected_block)
                    turn_info["cbr_injected"] = True
                    turn_info["cbr_preview"] = injected_block[:240]
        except Exception as exc:
            turn_info["error"] = str(exc)

        self._active_turn = turn_info
        return messages, system_prompt, turn_info

    def finish_turn(
        self,
        assistant_text: str,
        model_name: Optional[str] = None,
        sublinear_kv_active: bool = False,
    ) -> Dict[str, Any]:
        """Disarms Phase 2 bridge, runs optional L1/L2 memory writeback, and persists live telemetry."""
        turn = dict(self._active_turn or {})
        dual_calls = int(self._state["dual_layer_calls"])
        bridge_calls = int(self._state["bridge_inject_calls"])
        self._clear_bridge_state()
        self._active_turn = None

        writeback: Dict[str, Any] = {"committed": False, "reason": "skipped"}
        if (
            turn.get("enabled")
            and not turn.get("is_tool_continuation")
            and turn.get("user_text")
        ):
            try:
                writeback = self.rmr_store.commit_chat_turn(
                    user_text=str(turn.get("user_text") or ""),
                    assistant_text=assistant_text or "",
                    model_name=model_name or self.model_name or "unknown",
                    context_tag=str(turn.get("context_tag") or "default"),
                    cbr_injected=bool(turn.get("cbr_injected", False)),
                )
            except Exception as exc:
                writeback = {"committed": False, "reason": f"error: {exc}"}

        rmr_stats: Dict[str, Any] = {}
        try:
            rmr_stats = self.rmr_store.stats()
        except Exception:
            pass

        trace = {
            "timestamp": time.time(),
            "model_name": model_name or self.model_name,
            "model_path": self.model_path,
            "architecture": (
                "LLM_ARCH_RAVEL (PyTorch Dual-Stream)"
                if self.dual_stream_enabled
                else "Transformer + RMR-0.4 Bridge"
            ),
            "dual_stream_enabled": self.dual_stream_enabled,
            "rev_gamma": self.rev_gamma,
            "num_layers": self.num_layers,
            "dual_stream_layer_calls": dual_calls,
            "sublinear_kv_active": bool(sublinear_kv_active),
            "rmr": {
                "enabled": bool(turn.get("enabled", False)),
                "db_path": turn.get("db_path", self.rmr_store.db_path),
                "epoch": rmr_stats.get("epoch", turn.get("snapshot_epoch", 0)),
                "active_slots": rmr_stats.get("active_slots", 0),
                "l0_verified_slots": rmr_stats.get("l0_verified_slots", 0),
                "hits": int(turn.get("hits", 0)),
                "hit_slots": turn.get("hit_slots", []),
                "max_sim": float(turn.get("max_sim", 0.0)),
                "weighted_sigma": float(turn.get("weighted_sigma", 0.5)),
                "need_verify": bool(turn.get("need_verify", True)),
                "cbr_injected": bool(turn.get("cbr_injected", False)),
                "cbr_preview": str(turn.get("cbr_preview", "")),
                "bridge_layer": int(turn.get("bridge_layer", self.bridge_layer)),
                "bridge_gamma": float(turn.get("bridge_gamma", self.default_bridge_gamma)),
                "bridge_armed": bool(turn.get("bridge_armed", False)),
                "bridge_inject_calls": bridge_calls,
                "writeback": writeback,
                "error": turn.get("error"),
            },
        }
        self.last_trace = trace
        _write_trace_atomic(trace)
        return trace


def _inject_into_system(messages: list, system_prompt: str, injected_block: str) -> Tuple[list, str]:
    """Non-destructively injects RMR-0.4 context into system prompt or leading system message."""
    if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
        new_msgs = list(messages)
        first = dict(new_msgs[0])
        existing = first.get("content")
        if isinstance(existing, str):
            first["content"] = (existing + "\n\n" + injected_block).strip()
        elif isinstance(existing, list):
            first["content"] = list(existing) + [{"type": "text", "text": "\n\n" + injected_block}]
        else:
            first["content"] = injected_block
        new_msgs[0] = first
        return new_msgs, system_prompt
    merged_sys = (system_prompt + "\n\n" + injected_block).strip() if system_prompt else injected_block
    return messages, merged_sys


def _write_trace_atomic(trace: Dict[str, Any]) -> None:
    try:
        path = resolve_trace_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass


def read_last_pytorch_rmr_trace() -> Optional[Dict[str, Any]]:
    try:
        path = resolve_trace_path()
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None
