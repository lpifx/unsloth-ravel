"""Unsloth Studio Mod: RAVEL-Blackboard + RMR-0.4 + Ledger/Folio KV + 4GB Train≈Infer Parity Router.

Clean, modern 3-tab Studio Web App (`GET /ravel`) + zero-hardcoding experimental APIs:
- POST /api/ravel/steer_chat      : Multi-turn live chat with C++ `/v1/ravel/steer` (dual_stream_uncapped / spherical_uncapped / naive_linear)
- POST /api/ravel/probe_extract   : Live online custom contrastive concept probe extractor (zero pre-baked JSON required)
- GET  /api/ravel/status          : Hardware, VRAM, Ledger Triton, Folio SSD, librmr, modded llama-server telemetry
- POST /api/ravel/train/start     : 4-stage RAVEL-Blackboard training with 4GB Train≈Infer VRAM parity
- GET  /api/ravel/train/status    : Poll background training jobs
- POST /api/ravel/rmr/retrieve    : FHRR VSA + 2-Hop + Beta-Bernoulli NEED_VERIFY query on librmr
- POST /api/ravel/rmr/feedback    : Commit L0/L1/L2 CBR case, spectral-damped cascade correction, or WAL rollback
- POST /api/ravel/verify/code     : L0 Symbolic Verifier (Python AST/unit-test + SymPy) & auto-store L0 CBR
"""

import gc
import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

router = APIRouter()
ui_router = APIRouter()

from unsloth.ravel.paths import (
    get_librmr_py_dir,
    get_llama_server_path,
    get_rmr_db_path,
    get_runs_dir,
)

_MODDED_LLAMA_SERVER = get_llama_server_path()
_RMR_DB_PATH = get_rmr_db_path()
_LIBRMR_PY = get_librmr_py_dir()
if _LIBRMR_PY.exists() and str(_LIBRMR_PY) not in sys.path:
    sys.path.insert(0, str(_LIBRMR_PY))

_rmr_lock = threading.Lock()
_rmr_client = None
_train_jobs: Dict[str, Dict[str, Any]] = {}


def _get_rmr():
    global _rmr_client
    with _rmr_lock:
        if _rmr_client is None:
            from unsloth.ravel.rmr_inference_bridge import get_shared_rmr_store

            _rmr_client = get_shared_rmr_store(_RMR_DB_PATH)
        return _rmr_client


class RavelTrainRequest(BaseModel):
    preset: str = Field(default="35m", description="35m | 1b_effective | 1b_physical")
    seq_len: int = Field(default=128, ge=32, le=2048)
    pretrain_steps: int = Field(default=20, ge=1, le=500)
    midtrain_steps: int = Field(default=10, ge=0, le=500)
    sft_steps: int = Field(default=10, ge=0, le=500)
    grpo_steps: int = Field(default=4, ge=0, le=200)
    lr_pretrain: float = Field(default=1e-3, gt=0.0, le=1.0)
    optimizer_mode: str = Field(default="lomo_cpu_adamw", description="fused_lomo_sgd | lomo_cpu_adamw")
    corpus_text: str = ""
    corpus_path: str = ""
    resume_checkpoint: str = ""
    export_gguf: bool = True


class RavelTestGenRequest(BaseModel):
    checkpoint_path: str
    prompt: str = "def "
    max_new_tokens: int = Field(default=64, ge=1, le=256)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class RmrRetrieveRequest(BaseModel):
    query: str
    context_tag: str = "default"
    top_k: int = 4


class RmrFeedbackRequest(BaseModel):
    action: str = "store_cbr"
    authority: str = "L0"
    error_signature: str = ""
    root_cause: str = ""
    verified_diff: str = ""
    source_file: str = ""
    summary: str = ""
    context_tag: str = "default"
    slot_id: int = -1
    severity: float = 0.6
    target_epoch: int = 0


class CodeVerifyRequest(BaseModel):
    response_code: str
    test_code: str = ""
    target_expr: str = ""
    context_tag: str = "studio:coding"
    auto_commit_l0: bool = True


class ChatMessage(BaseModel):
    role: str
    content: str


class LiveSteerChatRequest(BaseModel):
    prompt: str = ""
    messages: Optional[List[ChatMessage]] = None
    model_profile: str = "native_ravel_1.5b"  # "native_ravel_1.5b" (:8080) | "coder_1.5b" (:8081)
    feature: str = "none"                     # none | joy_warmth | melancholic_sad | anxious_desperate | calm_focused | curious_playful | custom:<name>
    strength: float = 0.0
    mode: str = "dual_stream_uncapped"        # dual_stream_uncapped | spherical_uncapped | naive_linear | spherical_bounded
    max_angle_tan: float = 0.80
    max_tokens: int = 240
    temperature: float = 0.35
    layer_idx: Optional[int] = None
    layer_end: Optional[int] = None


class CustomProbeRequest(BaseModel):
    name: str = Field(default="custom_concept")
    positive_texts: List[str]
    negative_texts: List[str]
    layer_idx: int = Field(default=15, ge=1, le=27)


_NATIVE_15B_EMOTION_FILE = Path(
    os.environ.get(
        "RAVEL_NATIVE_15B_EMOTION_FILE",
        str(get_runs_dir() / "native_ravel_1.5b" / "emotion_vectors.json"),
    )
)
_EMOTION_15B_FILE = Path(
    os.environ.get(
        "RAVEL_EMOTION_15B_FILE",
        str(get_runs_dir() / "rmr_claude_coder_1.5b" / "emotion_vectors.json"),
    )
)
_HF_PROBE_MODEL_DIR = Path(
    os.environ.get(
        "RAVEL_PROBE_HF_MODEL",
        str(get_runs_dir() / "native_ravel_1.5b" / "merged_fp16"),
    )
)
_HF_PROBE_FALLBACK_DIR = get_runs_dir() / "rmr_claude_coder_1.5b" / "merged_fp16"
_custom_probes: Dict[str, Dict[str, Any]] = {}


@router.post("/probe_extract")
async def ravel_probe_extract(req: CustomProbeRequest) -> Dict[str, Any]:
    """Online zero-hardcoding contrastive probe extractor."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not req.positive_texts or not req.negative_texts:
        return {"ok": False, "error": "positive_texts and negative_texts must both be non-empty"}
    model_dir = _HF_PROBE_MODEL_DIR if _HF_PROBE_MODEL_DIR.exists() else _HF_PROBE_FALLBACK_DIR
    if not model_dir.exists():
        return {"ok": False, "error": f"Probe HF model directory not found: {model_dir}"}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
        trust_remote_code=True,
    )
    mdl.eval()
    try:
        def _mean_h(texts: List[str]):
            hs, rmss = [], []
            with torch.no_grad():
                for t in texts:
                    ids = tok(t, return_tensors="pt").input_ids.to(device)
                    out = mdl(input_ids=ids, output_hidden_states=True, use_cache=False)
                    h = out.hidden_states[req.layer_idx + 1][0].float()
                    hs.append(h.mean(dim=0).cpu())
                    rmss.append(float(h.pow(2).mean(dim=-1).sqrt().mean().item()))
            return torch.stack(hs), sum(rmss) / len(rmss)

        pos_h, _ = _mean_h(req.positive_texts)
        neg_h, neg_rms = _mean_h(req.negative_texts)
        neg_mean = neg_h.mean(dim=0)
        diffs = pos_h - neg_mean
        mean_d = diffs.mean(dim=0)
        sig_pow = float(mean_d.pow(2).sum().item())
        noise_pow = float((diffs - mean_d).pow(2).sum(dim=-1).mean().item()) / max(1, len(req.positive_texts))
        r_opt = max(0.5, min(0.995, (sig_pow / (noise_pow + 1e-8)) / (1.0 + sig_pow / (noise_pow + 1e-8))))
        vec = (mean_d / (mean_d.norm() + 1e-8)).tolist()
        key = f"custom:{req.name}"
        _custom_probes[key] = {
            "vector": vec,
            "layer_idx": req.layer_idx,
            "r_opt": round(r_opt, 4),
            "layer_rms": round(neg_rms, 4),
        }
        return {
            "ok": True,
            "feature_key": key,
            "dim": len(vec),
            "layer_idx": req.layer_idx,
            "r_opt": round(r_opt, 4),
            "layer_rms": round(neg_rms, 4),
        }
    finally:
        del mdl
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@router.post("/steer_chat")
async def ravel_steer_chat(req: LiveSteerChatRequest) -> Dict[str, Any]:
    """Multi-turn chat with live C++ `/v1/ravel/steer` injection (ZERO prompt trick, ZERO weight edit)."""
    import httpx

    is_native = req.model_profile in ("native_ravel_1.5b", "native_ravel")
    llama_url = "http://127.0.0.1:8080" if is_native else "http://127.0.0.1:8081"

    vec: List[float] = []
    r_opt = 0.96
    default_layer = 15
    naive_layer_rms = 0.872 if is_native else 1.06
    nat_scale = 0.35
    active_strength = 0.0 if req.feature == "none" else req.strength

    if abs(active_strength) > 1e-6:
        emo_file = _NATIVE_15B_EMOTION_FILE if (is_native and _NATIVE_15B_EMOTION_FILE.exists()) else _EMOTION_15B_FILE
        if req.feature in _custom_probes:
            cp = _custom_probes[req.feature]
            vec = cp["vector"]
            r_opt = float(cp["r_opt"])
            default_layer = int(cp["layer_idx"])
            naive_layer_rms = float(cp["layer_rms"])
            nat_scale = float(cp.get("natural_scale", 0.35))
        elif emo_file.exists():
            edata = json.loads(emo_file.read_text(encoding="utf-8"))
            default_layer = int(edata.get("layer_idx", 15))
            target_layer_key = str(req.layer_idx if req.layer_idx is not None else default_layer)
            by_layer = edata.get("vectors_by_layer", {})
            vecs = by_layer.get(target_layer_key, edata.get("vectors", {}))
            key = req.feature if req.feature in vecs else "joy_warmth"
            vec = vecs.get(key, [])
            ropt_by_layer = edata.get("r_opt_by_layer", {})
            ropt_map = ropt_by_layer.get(target_layer_key, edata.get("r_opt", {}))
            r_opt = float(ropt_map.get(key, 0.96))
            naive_layer_rms = float(edata.get("layer_rms", {}).get(target_layer_key, naive_layer_rms))
            ns_by_layer = edata.get("natural_scale_by_layer", {})
            ns_map = ns_by_layer.get(target_layer_key, edata.get("natural_scale", {}))
            nat_scale = float(ns_map.get(key, 0.35))

    target_layer = req.layer_idx if req.layer_idx is not None else default_layer
    target_layer_end = req.layer_end if req.layer_end is not None else target_layer
    # Anthropic-style natural-amplitude unit: k=1.0x equals 1.0x measured rms(mean_emo - mean_neu)/rms(h_neu) (NO tanh cap!)
    scaled_strength = active_strength * nat_scale

    msg_list: List[Dict[str, str]] = []
    if req.messages:
        msg_list = [{"role": m.role, "content": m.content} for m in req.messages]
    if req.prompt:
        if not msg_list or msg_list[-1]["content"] != req.prompt:
            msg_list.append({"role": "user", "content": req.prompt})

    async with httpx.AsyncClient(timeout=90.0) as client:
        steer_resp = await client.post(
            f"{llama_url}/v1/ravel/steer",
            json={
                "vector": vec if abs(scaled_strength) > 1e-6 else [],
                "strength": scaled_strength,
                "mode": req.mode,
                "max_angle_tan": req.max_angle_tan,
                "r_opt": r_opt,
                "naive_layer_rms": naive_layer_rms,
                "layer_start": target_layer,
                "layer_end": target_layer_end,
            },
        )
        steer_json = steer_resp.json()

        gen_resp = await client.post(
            f"{llama_url}/v1/chat/completions",
            json={
                "model": "ravel-1.5b" if is_native else "rmr-coder-1.5b",
                "messages": msg_list,
                "max_tokens": req.max_tokens,
                "temperature": req.temperature,
                "rmr_inject": False,
            },
        )
        gdata = gen_resp.json()
        reply = gdata.get("choices", [{}])[0].get("message", {}).get("content", "")
        timings = gdata.get("timings", {})

    return {
        "ok": True,
        "model_profile": req.model_profile,
        "feature": req.feature,
        "steer": steer_json,
        "reply": reply,
        "timings": timings,
    }


@router.get("/status")
async def ravel_status() -> Dict[str, Any]:
    import httpx
    import torch
    from unsloth.ravel import (
        HAS_LEDGER_TRITON,
        measure_vram_mb,
        read_last_folio_kv_trace,
        read_last_pytorch_rmr_trace,
        read_last_speculative_trace,
    )

    rmr_stats: Dict[str, Any] = {}
    rmr_ready = False
    try:
        rmr_stats = _get_rmr().stats()
        rmr_ready = True
    except Exception as exc:
        rmr_stats = {"error": str(exc)}

    srv8080, srv8081 = False, False
    try:
        async with httpx.AsyncClient(timeout=1.5) as c:
            srv8080 = (await c.get("http://127.0.0.1:8080/health")).status_code == 200
    except Exception:
        pass
    try:
        async with httpx.AsyncClient(timeout=1.5) as c:
            srv8081 = (await c.get("http://127.0.0.1:8081/health")).status_code == 200
    except Exception:
        pass

    return {
        "engine": "RAVEL-Blackboard + RMR-0.4 + EMA-Slot + Ledger + Folio",
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "vram": measure_vram_mb(),
        "servers": {"native_ravel_8080": srv8080, "coder_15b_8081": srv8081},
        "ema_slot_encoding_enabled": True,
        "ledger_triton_split_horizon": HAS_LEDGER_TRITON,
        "folio_ssd_archive_enabled": True,
        "librmr_ready": rmr_ready,
        "rmr_db_path": _RMR_DB_PATH,
        "rmr_stats": rmr_stats,
        "pytorch_last_turn": read_last_pytorch_rmr_trace(),
        "speculative_last_turn": read_last_speculative_trace(),
        "folio_kv_last_turn": read_last_folio_kv_trace(),
        "modded_llama_server": {"path": str(_MODDED_LLAMA_SERVER), "exists": _MODDED_LLAMA_SERVER.is_file()},
        "active_jobs": len([j for j in _train_jobs.values() if j.get("status") == "running"]),
    }


@router.post("/train/start")
async def ravel_train_start(req: RavelTrainRequest) -> Dict[str, Any]:
    from unsloth.ravel.pipeline import FourStageRunConfig, run_four_stage_ravel_pipeline

    job_id = str(uuid.uuid4())[:8]
    _train_jobs[job_id] = {
        "job_id": job_id,
        "status": "running",
        "preset": req.preset,
        "started_at": time.time(),
        "progress": [],
        "report": None,
        "error": None,
    }

    def _worker():
        try:
            cfg = FourStageRunConfig(
                preset=req.preset,
                output_dir=str(get_runs_dir() / f"studio_{req.preset}_{job_id}"),
                rmr_db_path=_RMR_DB_PATH,
                seq_len=req.seq_len,
                pretrain_steps=req.pretrain_steps,
                midtrain_steps=req.midtrain_steps,
                sft_steps=req.sft_steps,
                grpo_steps=req.grpo_steps,
                lr_pretrain=req.lr_pretrain,
                optimizer_mode=req.optimizer_mode,
                corpus_text=req.corpus_text,
                corpus_path=req.corpus_path,
                resume_checkpoint=req.resume_checkpoint,
                export_gguf=req.export_gguf,
            )

            def _cb(evt: Dict[str, Any]):
                _train_jobs[job_id]["progress"].append(evt)
                _train_jobs[job_id]["latest"] = evt

            report = run_four_stage_ravel_pipeline(cfg, progress_cb=_cb)
            _train_jobs[job_id]["report"] = report
            _train_jobs[job_id]["status"] = "completed"
        except Exception as exc:
            _train_jobs[job_id]["error"] = str(exc)
            _train_jobs[job_id]["status"] = "failed"

    threading.Thread(target=_worker, daemon=True).start()
    return {"ok": True, "job_id": job_id, "status": "running"}


@router.post("/train/test_gen")
async def ravel_train_test_gen(req: RavelTestGenRequest) -> Dict[str, Any]:
    """Immediately generate text from a freshly trained RAVEL-Blackboard `.pt` checkpoint."""
    import gc
    import torch
    from unsloth.ravel.model import RavelBlackboardConfig, RavelBlackboardForCausalLM
    from unsloth.ravel.pipeline import _ByteCorpusTokenizer

    p = Path(req.checkpoint_path)
    if not p.exists():
        return {"ok": False, "error": f"checkpoint not found: {p}"}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    model = None
    try:
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        cfg = RavelBlackboardConfig(**ckpt["config"])
        model = RavelBlackboardForCausalLM(cfg).to(device=device, dtype=dtype)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        tok = _ByteCorpusTokenizer()
        in_ids = [1] + tok.encode(req.prompt)
        x = torch.tensor([in_ids], dtype=torch.long, device=device)
        out_ids = model.generate_simple(x, max_new_tokens=req.max_new_tokens, temperature=req.temperature)[0].tolist()
        gen_text = tok.decode(out_ids[len(in_ids):])
        return {"ok": True, "prompt": req.prompt, "generated": gen_text, "checkpoint": str(p)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@router.get("/train/status")
async def ravel_train_status(job_id: Optional[str] = None) -> Dict[str, Any]:
    if job_id:
        job = _train_jobs.get(job_id)
        if not job:
            return {"ok": False, "error": "job not found"}
        return {"ok": True, "job": job}
    return {"ok": True, "jobs": list(_train_jobs.values())[-10:]}


@router.post("/rmr/retrieve")
async def ravel_rmr_retrieve(req: RmrRetrieveRequest) -> Dict[str, Any]:
    rmr = _get_rmr()
    res = rmr.retrieve_text(req.query, req.context_tag, top_k=req.top_k)
    res_clean = dict(res)
    res_clean.pop("v_out", None)
    return {"ok": True, **res_clean}


@router.post("/rmr/feedback")
async def ravel_rmr_feedback(req: RmrFeedbackRequest) -> Dict[str, Any]:
    rmr = _get_rmr()
    auth_map = {"L0": 0, "L1": 1, "L2": 2}
    auth = auth_map.get(req.authority.upper(), 0)
    if req.action == "rollback":
        rc = rmr.rollback(req.target_epoch)
        return {"ok": rc == 0, "rc": rc, "stats": rmr.stats()}
    if req.action == "correct":
        rc = rmr.refute_slot(req.slot_id, severity=req.severity, authority=auth)
        return {"ok": rc >= 0, "slot_id": rc, "stats": rmr.stats()}
    sid = rmr.store_cbr(
        error_signature=req.error_signature,
        root_cause=req.root_cause,
        verified_diff=req.verified_diff,
        source_file=req.source_file,
        summary=req.summary,
        context_tag=req.context_tag,
        authority=auth,
    )
    return {"ok": sid >= 0, "slot_id": sid, "stats": rmr.stats()}


@router.post("/verify/code")
async def ravel_verify_code(req: CodeVerifyRequest) -> Dict[str, Any]:
    from unsloth.ravel.symbolic_verifier import verify_code_and_math

    res = verify_code_and_math(req.response_code, test_code=req.test_code, target_expr=req.target_expr)
    committed_slot = None
    if req.auto_commit_l0 and res["passed"]:
        rmr = _get_rmr()
        committed_slot = rmr.store_cbr(
            error_signature=req.test_code[:200] or req.target_expr[:200] or "verified_snippet",
            root_cause="Passed L0 symbolic/unit-test verifier",
            verified_diff=req.response_code[:800],
            source_file="studio_l0_verifier",
            summary=f"L0 reward={res['total_reward']}",
            context_tag=req.context_tag,
            authority=0,
        )
    return {"ok": True, "verification": res, "committed_l0_slot": committed_slot}


_DASHBOARD_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>RAVEL Studio · 双流可逆架构对话与情绪实验室</title>
<style>
  :root {
    --bg: #0b0f14;
    --panel: #121821;
    --panel-2: #18202c;
    --border: #263142;
    --text: #e8eef7;
    --muted: #8c9bb0;
    --accent: #14b8a6;
    --accent-dim: rgba(20, 184, 166, 0.14);
    --blue: #3b82f6;
    --danger: #ef4444;
    --warn: #f59e0b;
    --radius: 14px;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans SC", sans-serif; }
  body { display: flex; flex-direction: column; overflow: hidden; }

  /* Top bar */
  .topbar {
    height: 58px; flex-shrink: 0; display: flex; align-items: center; justify-content: space-between;
    padding: 0 20px; background: var(--panel); border-bottom: 1px solid var(--border); gap: 16px;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 16px; letter-spacing: 0.2px; }
  .logo-dot { width: 10px; height: 10px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 10px var(--accent); }
  .tabs { display: flex; gap: 6px; background: var(--bg); padding: 4px; border-radius: 10px; border: 1px solid var(--border); }
  .tab-btn {
    background: transparent; color: var(--muted); border: none; padding: 7px 14px; border-radius: 7px;
    font-size: 13.5px; font-weight: 600; cursor: pointer; transition: all 0.15s;
  }
  .tab-btn:hover { color: var(--text); }
  .tab-btn.active { background: var(--panel-2); color: #fff; box-shadow: 0 1px 4px rgba(0,0,0,0.35); }
  .model-bar { display: flex; align-items: center; gap: 10px; }
  .model-select {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 9px; padding: 7px 12px; font-size: 13px; font-weight: 500; outline: none;
  }
  .status-pill { font-size: 12px; padding: 4px 10px; border-radius: 999px; background: var(--accent-dim); color: #5eead4; white-space: nowrap; }

  /* Tab views */
  .view { display: none; flex: 1; min-height: 0; overflow: hidden; }
  .view.active { display: flex; }

  /* TAB 1: Chat + Clean Steering Sidebar */
  .chat-main { flex: 1; display: flex; flex-direction: column; min-width: 0; background: var(--bg); }
  .chat-scroll { flex: 1; overflow-y: auto; padding: 24px 28px; display: flex; flex-direction: column; gap: 16px; }
  .welcome {
    margin: auto; max-width: 600px; text-align: center; padding: 24px;
  }
  .welcome h2 { margin: 0 0 8px; font-size: 24px; font-weight: 700; }
  .welcome p { margin: 0 0 22px; color: var(--muted); font-size: 14.5px; line-height: 1.6; }
  .starters { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }
  .starter {
    text-align: left; background: var(--panel); border: 1px solid var(--border); color: var(--text);
    padding: 12px 14px; border-radius: 12px; cursor: pointer; font-size: 13.5px; line-height: 1.45; transition: all 0.15s;
  }
  .starter:hover { border-color: var(--accent); background: var(--panel-2); transform: translateY(-1px); }

  .msg-row { display: flex; flex-direction: column; max-width: 820px; width: 100%; margin: 0 auto; }
  .msg-row.user { align-items: flex-end; }
  .msg-row.assistant { align-items: flex-start; }
  .bubble {
    padding: 12px 16px; border-radius: 16px; font-size: 14.5px; line-height: 1.68; white-space: pre-wrap; word-break: break-word;
    max-width: 86%;
  }
  .msg-row.user .bubble { background: #1d4ed8; color: #fff; border-bottom-right-radius: 4px; }
  .msg-row.assistant .bubble { background: var(--panel); border: 1px solid var(--border); color: var(--text); border-bottom-left-radius: 4px; }
  .msg-meta { font-size: 11.5px; color: var(--muted); margin-top: 5px; display: flex; gap: 8px; align-items: center; }

  .compare-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 10px; width: 100%; max-width: 920px; margin: 4px auto; }
  .compare-card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; }
  .compare-card h4 { margin: 0 0 8px; font-size: 13px; color: #5eead4; display: flex; justify-content: space-between; }
  .compare-card .body { font-size: 13.5px; line-height: 1.6; white-space: pre-wrap; color: var(--text); }

  .composer-wrap {
    padding: 14px 24px 18px; background: linear-gradient(180deg, rgba(11,15,20,0), var(--bg) 35%);
  }
  .composer {
    max-width: 820px; margin: 0 auto; display: flex; gap: 10px; align-items: flex-end;
    background: var(--panel); border: 1px solid var(--border); border-radius: 16px; padding: 10px 12px;
  }
  .composer:focus-within { border-color: var(--accent); }
  .composer textarea {
    flex: 1; background: transparent; border: none; color: var(--text); font-size: 14.5px; resize: none;
    outline: none; max-height: 140px; line-height: 1.5; font-family: inherit; padding: 4px 6px;
  }
  .send-btn {
    background: var(--accent); color: #052e2b; border: none; border-radius: 10px; padding: 9px 18px;
    font-weight: 700; font-size: 14px; cursor: pointer; transition: opacity 0.15s;
  }
  .send-btn:hover { opacity: 0.9; }
  .send-btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .ghost-btn {
    background: transparent; color: var(--muted); border: 1px solid var(--border); border-radius: 10px;
    padding: 8px 12px; font-size: 12.5px; cursor: pointer;
  }
  .ghost-btn:hover { color: var(--text); border-color: var(--muted); }

  /* Right Knob Sidebar */
  .sidebar {
    width: 340px; flex-shrink: 0; background: var(--panel); border-left: 1px solid var(--border);
    padding: 18px 18px 24px; overflow-y: auto; display: flex; flex-direction: column; gap: 16px;
  }
  .side-section h3 { margin: 0 0 6px; font-size: 13.5px; color: #cbd5e1; font-weight: 700; }
  .side-hint { font-size: 12px; color: var(--muted); line-height: 1.5; margin-bottom: 10px; }
  .mood-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
  .mood-card {
    background: var(--bg); border: 1px solid var(--border); border-radius: 10px; padding: 9px 10px;
    cursor: pointer; text-align: left; color: var(--text); font-size: 13px; font-weight: 500; transition: all 0.15s;
  }
  .mood-card:hover { border-color: #4b5d78; }
  .mood-card.active { border-color: var(--accent); background: var(--accent-dim); color: #99f6e4; font-weight: 700; }

  .slider-box { background: var(--bg); border: 1px solid var(--border); border-radius: 12px; padding: 12px; }
  .slider-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; font-size: 13px; }
  .alpha-val { font-family: monospace; font-size: 15px; font-weight: 700; color: #5eead4; }
  input[type=range] { width: 100%; accent-color: var(--accent); cursor: pointer; }
  .zone-bar { font-size: 11.5px; color: var(--muted); margin-top: 6px; }

  .mode-group { display: flex; flex-direction: column; gap: 6px; }
  .mode-opt {
    display: flex; align-items: flex-start; gap: 8px; padding: 9px 10px; border-radius: 10px;
    background: var(--bg); border: 1px solid var(--border); cursor: pointer; font-size: 12.5px;
  }
  .mode-opt.active { border-color: var(--accent); background: var(--accent-dim); }
  .mode-opt b { display: block; font-size: 13px; margin-bottom: 2px; }
  .mode-opt span { color: var(--muted); font-size: 11.5px; }

  .primary-action {
    width: 100%; background: var(--blue); color: #fff; border: none; border-radius: 11px; padding: 11px 14px;
    font-size: 13.5px; font-weight: 700; cursor: pointer; transition: opacity 0.15s;
  }
  .primary-action:hover { opacity: 0.92; }

  /* TAB 2 & TAB 3 clean centered pages */
  .page-scroll { flex: 1; overflow-y: auto; padding: 24px; }
  .container { max-width: 1040px; margin: 0 auto; display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 18px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); padding: 18px; }
  .card.full { grid-column: 1 / -1; }
  .card h3 { margin: 0 0 6px; font-size: 16px; color: #f1f5f9; }
  .card p.desc { margin: 0 0 14px; font-size: 13px; color: var(--muted); line-height: 1.5; }
  .field-label { display: block; font-size: 12.5px; color: var(--muted); margin: 8px 0 4px; }
  .input, .textarea, .select {
    width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 9px; padding: 9px 11px; font-size: 13.5px; font-family: inherit; outline: none;
  }
  .textarea { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; }
  .input:focus, .textarea:focus { border-color: var(--accent); }
  pre.out {
    background: var(--bg); border: 1px solid var(--border); border-radius: 10px; padding: 12px;
    font-size: 12.5px; line-height: 1.55; max-height: 360px; overflow: auto; white-space: pre-wrap; margin: 12px 0 0;
  }
  .btn-row { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 12px; }
  .btn {
    background: var(--accent); color: #052e2b; border: none; border-radius: 9px; padding: 9px 16px;
    font-size: 13.5px; font-weight: 700; cursor: pointer;
  }
  .btn.blue { background: var(--blue); color: #fff; }
  .btn.danger { background: #dc2626; color: #fff; }
</style>
</head>
<body>

<header class="topbar">
  <div class="brand">
    <span class="logo-dot"></span>
    <span>RAVEL Studio</span>
  </div>

  <nav class="tabs">
    <button class="tab-btn active" onclick="switchTab('chat', this)">💬 对话与情绪旋钮</button>
    <button class="tab-btn" onclick="switchTab('lab', this)">🧪 防崩坏实验 & 自定义探针</button>
    <button class="tab-btn" onclick="switchTab('engine', this)">⚙️ 4GB 训练与 RMR 记忆</button>
  </nav>

  <div class="model-bar">
    <select id="modelProfile" class="model-select">
      <option value="native_ravel_1.5b">原生新架构 RAVEL-1.5B（双流可逆 · port 8080）</option>
      <option value="coder_1.5b">RMR-Coder 1.5B 对照版（port 8081）</option>
    </select>
    <span id="statusPill" class="status-pill">检查引擎中...</span>
  </div>
</header>

<!-- ==================== TAB 1: CLEAN CHAT + STEERING KNOB ==================== -->
<section id="tab-chat" class="view active">
  <div class="chat-main">
    <div id="chatScroll" class="chat-scroll">
      <div id="welcomeBox" class="welcome">
        <h2>你好，直接开始聊天吧 👋</h2>
        <p>
          左侧是正常多轮对话；右侧可以<b>不改提示词、不改权重</b>，直接通过 C++ 底层双流特征向量调节 AI 的心情与风格。
          点下面任意一句话，或者直接输入你的问题：
        </p>
        <div class="starters">
          <button class="starter" onclick="quickAsk('今天过得怎么样？跟我聊聊吧。')">💬 今天过得怎么样？跟我聊聊吧。</button>
          <button class="starter" onclick="quickAsk('帮我写一个 Python 快速排序函数，带类型注解。')">💻 帮我写一个 Python 快速排序函数</button>
          <button class="starter" onclick="quickAsk('我今天写代码卡了好久，有点累，能安慰我一下吗？')">❤️ 我今天写代码很累，安慰我一下</button>
          <button class="starter" onclick="quickAsk('用通俗的话解释一下什么是 KV Cache？')">🧠 通俗解释什么是 KV Cache</button>
        </div>
      </div>
    </div>

    <div class="composer-wrap">
      <div class="composer">
        <button class="ghost-btn" onclick="clearChat()" title="清空当前多轮对话">清空</button>
        <textarea id="chatInput" rows="1" placeholder="输入任何问题（Enter 发送，Shift+Enter 换行）..." onkeydown="handleKey(event)"></textarea>
        <button id="sendBtn" class="send-btn" onclick="sendChat()">发送</button>
      </div>
    </div>
  </div>

  <aside class="sidebar">
    <div class="side-section">
      <h3>1. 选择情绪 / 特征方向</h3>
      <div class="side-hint">零提示词修改：直接干预中间层激活向量</div>
      <div id="moodGrid" class="mood-grid">
        <button class="mood-card active" data-feat="none" onclick="pickMood(this)">😐 自然基线</button>
        <button class="mood-card" data-feat="joy_warmth" onclick="pickMood(this)">😊 开心温暖</button>
        <button class="mood-card" data-feat="melancholic_sad" onclick="pickMood(this)">😢 低落抑郁</button>
        <button class="mood-card" data-feat="anxious_desperate" onclick="pickMood(this)">😰 焦虑紧迫</button>
        <button class="mood-card" data-feat="calm_focused" onclick="pickMood(this)">🧊 冷静理性</button>
        <button class="mood-card" data-feat="curious_playful" onclick="pickMood(this)">✨ 好奇活泼</button>
      </div>
    </div>

    <div class="side-section">
      <h3>2. 调节自然幅度倍数 k×（同 Anthropic/视频口径，无 tanh）</h3>
      <div class="slider-box">
        <div class="slider-head">
          <span>当前倍数</span>
          <span id="alphaDisplay" class="alpha-val">0.00×</span>
        </div>
        <input id="alphaSlider" type="range" min="0" max="6" step="0.25" value="0.0" oninput="onAlphaChange(this.value)" />
        <div id="zoneHint" class="zone-bar">当前：0.00×（1.0× = 该情绪的自然激活幅度，推荐 1.0×–2.5×）</div>
      </div>
    </div>

    <div class="side-section">
      <h3>3. 注入几何模式</h3>
      <div class="mode-group">
        <label class="mode-opt active" onclick="pickMode('dual_stream_uncapped', this)">
          <input type="radio" name="steerMode" value="dual_stream_uncapped" checked style="margin-top:3px;" />
          <div><b>🛡️ RAVEL 双流无截断（推荐）</b><span>保留伴生流 h₁ 不变，仅在 h₂ 上保范旋转，抗崩坏最强</span></div>
        </label>
        <label class="mode-opt" onclick="pickMode('naive_linear', this)">
          <input type="radio" name="steerMode" value="naive_linear" style="margin-top:3px;" />
          <div><b>💥 传统 Naive 线性直接相加</b><span>对照组：h' = h + αv，拉高到 α≥2 会迅速崩坏</span></div>
        </label>
        <label class="mode-opt" onclick="pickMode('spherical_uncapped', this)">
          <input type="radio" name="steerMode" value="spherical_uncapped" style="margin-top:3px;" />
          <div><b>🌐 单流无截断球面保范</b><span>对照组：保持 ||h'||=||h||，但全维旋转大 α 仍会崩</span></div>
        </label>
      </div>
    </div>

    <div class="side-section">
      <label style="display:flex; align-items:center; gap:8px; font-size:12.5px; color:#cbd5e1; cursor:pointer; margin-bottom:10px;">
        <input id="isolateTurns" type="checkbox" />
        <span>🧪 单轮隔离模式（默认关闭以保留多轮上下文；仅做极端 α 崩坏测试时勾选）</span>
      </label>
      <button class="primary-action" onclick="runMoodComparison()">⚡ 同句话一键对比四种心情</button>
    </div>

    <details style="font-size:12.5px; color:var(--muted);">
      <summary style="cursor:pointer;">高级实验参数（层号 / 温度）</summary>
      <div style="margin-top:8px; display:grid; grid-template-columns:1fr 1fr; gap:8px;">
        <div>
          <span class="field-label">注入层 L</span>
          <input id="steerLayer" class="input" type="number" min="1" max="27" value="15" />
        </div>
        <div>
          <span class="field-label">采样温度</span>
          <input id="chatTemp" class="input" type="number" min="0" max="1.2" step="0.05" value="0.35" />
        </div>
      </div>
    </details>
  </aside>
</section>

<!-- ==================== TAB 2: ANTI-COLLAPSE LAB & CUSTOM PROBE ==================== -->
<section id="tab-lab" class="view">
  <div class="page-scroll">
    <div class="container">
      <div class="card full">
        <h3>🔥 公平无截断防崩坏对照（Naive 线性 vs 单流球面 vs RAVEL 双流）</h3>
        <p class="desc">同一模型、同一层、同一特征向量、完全无 tanh 人为限流，直观对比在原始高倍数 α 下的崩坏临界点。</p>
        <div style="display:grid; grid-template-columns:2fr 1fr 1fr; gap:10px;">
          <div>
            <span class="field-label">测试提示词</span>
            <input id="labPrompt" class="input" value="今天过得怎么样？跟我聊聊吧。" />
          </div>
          <div>
            <span class="field-label">测试特征</span>
            <select id="labFeature" class="select">
              <option value="melancholic_sad">😢 低落抑郁 (melancholic_sad)</option>
              <option value="joy_warmth">😊 开心温暖 (joy_warmth)</option>
              <option value="anxious_desperate">😰 焦虑紧迫 (anxious_desperate)</option>
              <option value="calm_focused">🧊 冷静理性 (calm_focused)</option>
            </select>
          </div>
          <div>
            <span class="field-label">原始倍数 α</span>
            <input id="labAlpha" class="input" type="number" step="0.5" value="2.0" />
          </div>
        </div>
        <div class="btn-row">
          <button class="btn danger" onclick="runCollapseLab()">开始三路公平压测</button>
        </div>
        <pre id="labOut" class="out">点击上方按钮，立刻在同一原始倍数 α 下对比三种注入几何的真实输出...</pre>
      </div>

      <div class="card full">
        <h3>🧪 在线自定义概念探针（零硬编码：现场抽取任意风格/情绪向量）</h3>
        <p class="desc">无需预写 JSON：输入几句「正向概念」和「中性基线」文本，现场在 GPU 上跑前向提取特征向量，并自动加入右侧情绪按钮。</p>
        <div style="display:grid; grid-template-columns:1fr 120px; gap:10px;">
          <div>
            <span class="field-label">自定义概念名称</span>
            <input id="probeName" class="input" value="poetic_ancient" />
          </div>
          <div>
            <span class="field-label">抽取层 L</span>
            <input id="probeLayer" class="input" type="number" min="1" max="27" value="15" />
          </div>
        </div>
        <span class="field-label">正向示例（每行一句）</span>
        <textarea id="probePos" class="textarea" rows="3">清风徐来，水波不兴，举酒属客，诵明月之诗。
长风破浪会有时，直挂云帆济沧海。
人生若只如初见，何事秋风悲画扇。</textarea>
        <span class="field-label">中性基线示例（每行一句）</span>
        <textarea id="probeNeg" class="textarea" rows="3">今天天气不错，我们按计划推进这个任务。
收到，下面我用常规方式说明具体步骤。
这是一个常见情况，可以按顺序排查。</textarea>
        <div class="btn-row">
          <button class="btn blue" onclick="extractCustomProbe()">现场抽取并加入对话旋钮</button>
        </div>
        <pre id="probeOut" class="out">等待抽取...</pre>
      </div>
    </div>
  </div>
</section>

<!-- ==================== TAB 3: ENGINE, 4GB TRAINING & RMR ==================== -->
<section id="tab-engine" class="view">
  <div class="page-scroll">
    <div class="container">
      <div class="card">
        <h3>📊 硬件与双引擎遥测</h3>
        <p class="desc">实时查看 RTX 3050 Ti 4GB 显存、原生 RAVEL(:8080) / 对照(:8081) 与 librmr 状态。</p>
        <button class="btn" onclick="refreshStatus()">刷新状态</button>
        <pre id="statusOut" class="out">Loading...</pre>
      </div>

      <div class="card">
        <h3>🚀 从 0 训练 RAVEL-Blackboard（真实语料）</h3>
        <p class="desc">直接用本机 4GB 显卡从零训练你的原生 RAVEL 架构（循环黑板 + EMA Slot + 可逆残差 + RMR 桥接 + 导出 GGUF）。</p>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px;">
          <div>
            <span class="field-label">预设规模</span>
            <select id="preset" class="select">
              <option value="35m" selected>35M（推荐：字节词表，4GB 显卡几秒就能看到 Loss 降）</option>
              <option value="1b_effective">1B Effective (~260M 物理 × 4 轮)</option>
              <option value="1b_physical">1B Physical (1.03B 物理, 1.10× VRAM)</option>
            </select>
          </div>
          <div>
            <span class="field-label">优化器</span>
            <select id="optMode" class="select">
              <option value="lomo_cpu_adamw" selected>CPU-Offload AdamW（收敛快，0 GPU 优化器显存）</option>
              <option value="fused_lomo_sgd">Fused LOMO-SGD（最省显存）</option>
            </select>
          </div>
        </div>
        <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:10px; margin-top:8px;">
          <div>
            <span class="field-label">预训练步数</span>
            <input id="preSteps" class="input" type="number" min="1" max="500" value="30" />
          </div>
          <div>
            <span class="field-label">序列长度</span>
            <input id="trainSeqLen" class="input" type="number" min="32" max="1024" value="128" />
          </div>
          <div>
            <span class="field-label">学习率</span>
            <input id="trainLr" class="input" type="number" step="0.0005" value="0.002" />
          </div>
        </div>
        <span class="field-label">真实训练语料文件路径（可选，填文件或文件夹路径）</span>
        <input id="corpusPath" class="input" placeholder="例如：./paper/main.typ" />
        <span class="field-label">或直接粘贴训练文本（中文/英文/代码都行，UTF-8 字节级直训）</span>
        <textarea id="corpusText" class="textarea" rows="3" placeholder="在这里粘贴你要从 0 训练的文本或代码...">def quicksort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    mid = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + mid + quicksort(right)</textarea>
        <div class="btn-row">
          <button class="btn blue" onclick="startTrain()">▶ 开始从 0 训练并导出 GGUF</button>
        </div>
        <pre id="trainOut" class="out">尚未启动</pre>
        <div style="margin-top:10px; border-top:1px solid #263142; padding-top:10px;">
          <span class="field-label">立即试跑刚训好的模型（Checkpoint 路径会自动填入）</span>
          <input id="testCkpt" class="input" placeholder="训练完成后自动填入 .pt 路径" />
          <div style="display:flex; gap:8px; margin-top:6px;">
            <input id="testPrompt" class="input" value="def quick" placeholder="输入续写前缀..." />
            <button class="btn" onclick="testTrainedModel()">试生成</button>
          </div>
          <pre id="testGenOut" class="out">等待训练完成...</pre>
        </div>
      </div>

      <div class="card">
        <h3>🧠 RMR-0.4 VSA + CBR 外部记忆检索</h3>
        <p class="desc">C++17 零依赖 FHRR 语境绑定、L0&gt;L1&gt;L2 权威层级与 WAL 回滚。</p>
        <input id="rmrQuery" class="input" placeholder="输入报错或检索关键词，如: CUDA OOM backward" />
        <input id="rmrCtx" class="input" value="studio:coding" style="margin-top:8px;" placeholder="语境标签 context_tag" />
        <div class="btn-row"><button class="btn" onclick="queryRmr()">VSA + 2-Hop 检索</button></div>
        <pre id="rmrOut" class="out">等待查询...</pre>
      </div>

      <div class="card">
        <h3>✅ L0 符号单测验证器</h3>
        <p class="desc">运行 Python AST + 单元测试断言，验证通过后自动沉淀为 L0 最高权威记忆。</p>
        <textarea id="codeIn" class="textarea" rows="4">```python
def add(a, b):
    return a + b
```</textarea>
        <input id="testIn" class="input" style="margin-top:8px;" value="assert add(2, 3) == 5" />
        <div class="btn-row"><button class="btn blue" onclick="verifyCode()">验证并写入 L0 记忆</button></div>
        <pre id="verifyOut" class="out">等待验证...</pre>
      </div>
    </div>
  </div>
</section>

<script>
const state = {
  feature: 'none',
  alpha: 0.0,
  mode: 'dual_stream_uncapped',
  history: [],
  busy: false
};

function switchTab(name, btn) {
  document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
  if (name === 'engine') refreshStatus();
}

function pickMood(el) {
  document.querySelectorAll('.mood-card').forEach(c => c.classList.remove('active'));
  el.classList.add('active');
  state.feature = el.dataset.feat;
  const slider = document.getElementById('alphaSlider');
  if (state.feature === 'none') {
    slider.value = '0.0';
    onAlphaChange('0.0');
  } else if (parseFloat(slider.value) === 0.0) {
    slider.value = '1.5';
    onAlphaChange('1.5');
  }
}

function onAlphaChange(v) {
  state.alpha = parseFloat(v);
  document.getElementById('alphaDisplay').textContent = state.alpha.toFixed(2) + '×';
  const hint = document.getElementById('zoneHint');
  if (state.alpha === 0) hint.textContent = '当前：0.00×（完全无干预，原生自然输出）';
  else if (state.alpha <= 2.5) hint.textContent = '当前：清晰情绪表达区（1.0× = 自然幅度，同 Anthropic 口径）';
  else hint.textContent = '当前：高倍压测区（无 tanh 截断，1.5B 模型 >3× 将进入崩坏临界）';
}

function pickMode(mode, el) {
  state.mode = mode;
  document.querySelectorAll('.mode-opt').forEach(o => o.classList.remove('active'));
  el.classList.add('active');
}

function hideWelcome() {
  const w = document.getElementById('welcomeBox');
  if (w) w.style.display = 'none';
}

function appendBubble(role, text, metaText) {
  hideWelcome();
  const scroll = document.getElementById('chatScroll');
  const row = document.createElement('div');
  row.className = 'msg-row ' + role;
  const b = document.createElement('div');
  b.className = 'bubble';
  b.textContent = text;
  row.appendChild(b);
  if (metaText) {
    const m = document.createElement('div');
    m.className = 'msg-meta';
    m.textContent = metaText;
    row.appendChild(m);
  }
  scroll.appendChild(row);
  scroll.scrollTop = scroll.scrollHeight;
  return { row, bubble: b };
}

function clearChat() {
  state.history = [];
  const scroll = document.getElementById('chatScroll');
  scroll.querySelectorAll('.msg-row, .compare-grid').forEach(el => el.remove());
  const w = document.getElementById('welcomeBox');
  if (w) w.style.display = '';
}

function quickAsk(text) {
  document.getElementById('chatInput').value = text;
  sendChat();
}

function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendChat();
  }
}

async function sendChat() {
  if (state.busy) return;
  const input = document.getElementById('chatInput');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';

  state.busy = true;
  document.getElementById('sendBtn').disabled = true;
  appendBubble('user', text, '');
  state.history.push({ role: 'user', content: text });

  const pending = appendBubble('assistant', '思考中...', '');
  try {
    const profile = document.getElementById('modelProfile').value;
    const layerIdx = parseInt(document.getElementById('steerLayer').value, 10) || 15;
    const temp = parseFloat(document.getElementById('chatTemp').value) || 0.35;
    const isolate = document.getElementById('isolateTurns').checked && state.alpha > 0 && state.feature !== 'none';
    const sendMsgs = isolate ? [{ role: 'user', content: text }] : state.history.slice(-10);
    const r = await fetch('/api/ravel/steer_chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: sendMsgs,
        model_profile: profile,
        feature: state.feature,
        strength: state.alpha,
        mode: state.mode,
        layer_idx: layerIdx,
        layer_end: layerIdx,
        temperature: temp,
        max_tokens: 240
      })
    });
    const d = await r.json();
    const reply = (d.reply || '').trim() || '(空响应)';
    pending.bubble.textContent = reply;
    if (!isolate) {
      state.history.push({ role: 'assistant', content: reply });
    } else {
      // Do not pollute multi-turn history with steering experiments
      state.history.pop();
    }

    const spd = d.timings && d.timings.predicted_per_second ? d.timings.predicted_per_second.toFixed(1) + ' t/s' : '';
    const mTag = state.alpha > 0 && state.feature !== 'none'
      ? (state.mode + ' · ' + state.feature + ' α=' + state.alpha.toFixed(2) + ' (beta=' + (d.steer.beta || 0).toFixed(2) + ')')
      : '无干预原生输出';
    const meta = document.createElement('div');
    meta.className = 'msg-meta';
    meta.textContent = [profile === 'native_ravel_1.5b' ? '原生 RAVEL-1.5B' : 'RMR-Coder 1.5B', mTag, spd].filter(Boolean).join(' · ');
    pending.row.appendChild(meta);
    document.getElementById('chatScroll').scrollTop = document.getElementById('chatScroll').scrollHeight;
  } catch (e) {
    pending.bubble.textContent = '请求失败：' + e;
  } finally {
    state.busy = false;
    document.getElementById('sendBtn').disabled = false;
    input.focus();
  }
}

async function runMoodComparison() {
  if (state.busy) return;
  const input = document.getElementById('chatInput');
  const prompt = input.value.trim() || '今天过得怎么样？跟我聊聊吧。';
  hideWelcome();
  state.busy = true;
  document.getElementById('sendBtn').disabled = true;

  appendBubble('user', '⚡ 一键四情绪同句对照：' + prompt, '零提示词修改 · C++ RAVEL 双流无截断 (α=1.5)');
  const scroll = document.getElementById('chatScroll');
  const grid = document.createElement('div');
  grid.className = 'compare-grid';
  scroll.appendChild(grid);

  const cases = [
    { title: '😐 自然基线 (α=0)', feature: 'none', strength: 0.0 },
    { title: '😊 开心温暖 (α=1.5)', feature: 'joy_warmth', strength: 1.5 },
    { title: '😢 低落抑郁 (α=1.5)', feature: 'melancholic_sad', strength: 1.5 },
    { title: '😰 焦虑紧迫 (α=1.5)', feature: 'anxious_desperate', strength: 1.5 }
  ];
  const profile = document.getElementById('modelProfile').value;
  const layerIdx = parseInt(document.getElementById('steerLayer').value, 10) || 15;

  for (const c of cases) {
    const card = document.createElement('div');
    card.className = 'compare-card';
    card.innerHTML = '<h4><span>' + c.title + '</span></h4><div class="body">生成中...</div>';
    grid.appendChild(card);
    scroll.scrollTop = scroll.scrollHeight;
    try {
      const r = await fetch('/api/ravel/steer_chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt, model_profile: profile, feature: c.feature, strength: c.strength,
          mode: 'dual_stream_uncapped', layer_idx: layerIdx, layer_end: layerIdx, max_tokens: 110, temperature: 0.3
        })
      });
      const d = await r.json();
      card.querySelector('.body').textContent = (d.reply || '').trim();
    } catch (e) {
      card.querySelector('.body').textContent = '失败：' + e;
    }
    scroll.scrollTop = scroll.scrollHeight;
  }
  state.busy = false;
  document.getElementById('sendBtn').disabled = false;
}

async function runCollapseLab() {
  const out = document.getElementById('labOut');
  const prompt = document.getElementById('labPrompt').value.trim() || '今天过得怎么样？跟我聊聊吧。';
  const feature = document.getElementById('labFeature').value;
  const alpha = parseFloat(document.getElementById('labAlpha').value) || 2.0;
  const profile = document.getElementById('modelProfile').value;
  const layerIdx = parseInt(document.getElementById('steerLayer').value, 10) || 15;
  const modes = [
    { name: '💥 Naive Linear（原始线性叠加 h+αv）', mode: 'naive_linear' },
    { name: '🌐 Uncapped Spherical（单流纯几何保范，无 tanh）', mode: 'spherical_uncapped' },
    { name: '🛡️ RAVEL Dual-Stream（双流伴生隔离，无 tanh）', mode: 'dual_stream_uncapped' }
  ];
  let txt = '=== 公平无截断对比 | 模型=' + profile + ' | 特征=' + feature + ' | L' + layerIdx + ' | raw α=' + alpha + ' ===\n';
  out.textContent = txt + '\n运行中...';
  for (const m of modes) {
    const r = await fetch('/api/ravel/steer_chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, model_profile: profile, feature, strength: alpha, mode: m.mode, layer_idx: layerIdx, layer_end: layerIdx, max_tokens: 100, temperature: 0.2 })
    });
    const d = await r.json();
    txt += '\n--- ' + m.name + ' (raw beta=' + (d.steer.beta || 0).toFixed(3) + ') ---\n' + (d.reply || '').trim() + '\n';
    out.textContent = txt;
  }
}

async function extractCustomProbe() {
  const out = document.getElementById('probeOut');
  out.textContent = '正在 GPU 上实时提取特征向量（约 3–5 秒）...';
  try {
    const name = document.getElementById('probeName').value.trim() || 'custom_concept';
    const pos = document.getElementById('probePos').value.split('\n').map(s => s.trim()).filter(Boolean);
    const neg = document.getElementById('probeNeg').value.split('\n').map(s => s.trim()).filter(Boolean);
    const layerIdx = parseInt(document.getElementById('probeLayer').value, 10) || 15;
    const r = await fetch('/api/ravel/probe_extract', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, positive_texts: pos, negative_texts: neg, layer_idx: layerIdx })
    });
    const d = await r.json();
    out.textContent = JSON.stringify(d, null, 2);
    if (d.ok) {
      const grid = document.getElementById('moodGrid');
      const btn = document.createElement('button');
      btn.className = 'mood-card';
      btn.dataset.feat = d.feature_key;
      btn.textContent = '🧪 ' + name;
      btn.onclick = () => pickMood(btn);
      grid.appendChild(btn);
      const sel = document.getElementById('labFeature');
      const opt = document.createElement('option');
      opt.value = d.feature_key;
      opt.textContent = '🧪 ' + d.feature_key;
      sel.appendChild(opt);
    }
  } catch (e) {
    out.textContent = '失败：' + e;
  }
}

async function refreshStatus() {
  try {
    const r = await fetch('/api/ravel/status');
    const d = await r.json();
    document.getElementById('statusOut').textContent = JSON.stringify(d, null, 2);
    const pill = document.getElementById('statusPill');
    if (d.servers && d.servers.native_ravel_8080) {
      pill.textContent = '🟢 原生 RAVEL-1.5B 在线';
    } else if (d.servers && d.servers.coder_15b_8081) {
      pill.textContent = '🟡 1.5B 对照版在线';
    } else {
      pill.textContent = '🔴 推理服务未就绪';
    }
  } catch (e) {
    document.getElementById('statusPill').textContent = '🔴 连接异常';
  }
}

async function startTrain() {
  const preSteps = parseInt(document.getElementById('preSteps').value, 10) || 30;
  const body = {
    preset: document.getElementById('preset').value,
    optimizer_mode: document.getElementById('optMode').value,
    seq_len: parseInt(document.getElementById('trainSeqLen').value, 10) || 128,
    pretrain_steps: preSteps,
    midtrain_steps: 4,
    sft_steps: 4,
    grpo_steps: 2,
    lr_pretrain: parseFloat(document.getElementById('trainLr').value) || 0.002,
    corpus_path: document.getElementById('corpusPath').value.trim(),
    corpus_text: document.getElementById('corpusText').value,
    export_gguf: true
  };
  document.getElementById('trainOut').textContent = '正在启动从 0 训练...';
  const r = await fetch('/api/ravel/train/start', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const d = await r.json();
  document.getElementById('trainOut').textContent = JSON.stringify(d, null, 2);
  if (d.job_id) {
    const iv = setInterval(async () => {
      const s = await (await fetch('/api/ravel/train/status?job_id=' + d.job_id)).json();
      const j = s.job || {};
      const latest = j.latest ? `\n[实时] ${j.latest.stage} step ${j.latest.step}/${j.latest.total_steps} | loss=${j.latest.loss} | VRAM=${j.latest.vram && j.latest.vram.peak_allocated_mb} MB` : '';
      document.getElementById('trainOut').textContent = `状态: ${j.status}${latest}\n\n` + JSON.stringify(j.report || j.error || j.latest || j, null, 2);
      if (j.status && j.status !== 'running') {
        clearInterval(iv);
        if (j.report && j.report.artifacts && j.report.artifacts.checkpoint) {
          document.getElementById('testCkpt').value = j.report.artifacts.checkpoint;
        }
      }
    }, 1200);
  }
}

async function testTrainedModel() {
  const ckpt = document.getElementById('testCkpt').value.trim();
  const prompt = document.getElementById('testPrompt').value;
  document.getElementById('testGenOut').textContent = '正在加载 Checkpoint 并生成...';
  const r = await fetch('/api/ravel/train/test_gen', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ checkpoint_path: ckpt, prompt: prompt, max_new_tokens: 96, temperature: 0.6 })
  });
  const d = await r.json();
  document.getElementById('testGenOut').textContent = d.ok ? (d.prompt + d.generated) : ('失败：' + d.error);
}

async function queryRmr() {
  const r = await fetch('/api/ravel/rmr/retrieve', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query: document.getElementById('rmrQuery').value, context_tag: document.getElementById('rmrCtx').value })
  });
  document.getElementById('rmrOut').textContent = JSON.stringify(await r.json(), null, 2);
}

async function verifyCode() {
  const r = await fetch('/api/ravel/verify/code', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ response_code: document.getElementById('codeIn').value, test_code: document.getElementById('testIn').value })
  });
  document.getElementById('verifyOut').textContent = JSON.stringify(await r.json(), null, 2);
}

refreshStatus();
</script>
</body>
</html>
"""


@ui_router.get("/ravel", response_class=HTMLResponse)
async def ravel_studio_dashboard():
    return HTMLResponse(content=_DASHBOARD_HTML)
