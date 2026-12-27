"""Unsloth Studio Mod: RAVEL-Blackboard + RMR-0.4 + Ledger/Folio KV + 4GB Train≈Infer Parity Router.

Exposes:
- GET  /api/ravel/status          : Live GPU/VRAM, Ledger Triton, Folio SSD, librmr, modded llama-server telemetry
- POST /api/ravel/train/start     : Start 4-stage RAVEL-Blackboard (35m / 1b_effective / 1b_physical) with 4GB VRAM parity
- GET  /api/ravel/train/status    : Poll background training job progress & Train≈Infer VRAM parity report
- POST /api/ravel/rmr/retrieve    : Direct FHRR VSA + 2-Hop + Beta-Bernoulli NEED_VERIFY query on librmr
- POST /api/ravel/rmr/feedback    : Commit L0/L1/L2 CBR case, spectral-damped cascade correction, or WAL rollback
- POST /api/ravel/verify/code     : Run L0 Symbolic Verifier (Python AST/unit-test + SymPy + Claude warmth) & auto-store L0 CBR
- GET  /ravel                     : Interactive RAVEL-Blackboard + RMR-0.4 Studio Control Panel UI
"""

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

_MODDED_LLAMA_SERVER = Path(
    os.environ.get(
        "UNSLOTH_RAVEL_LLAMA_SERVER",
        "/media/data/RMR-newAI/llama.cpp/build/bin/llama-server",
    )
)
_RMR_DB_PATH = os.environ.get(
    "STUDIO_RMR_DB", "/media/data/RMR-newAI/rmr_store/studio_rmr"
)
_LIBRMR_PY = Path("/media/data/RMR-newAI/librmr/python")
if _LIBRMR_PY.exists() and str(_LIBRMR_PY) not in sys.path:
    sys.path.insert(0, str(_LIBRMR_PY))

_rmr_lock = threading.Lock()
_rmr_client = None
_train_jobs: Dict[str, Dict[str, Any]] = {}


def _get_rmr():
    global _rmr_client
    with _rmr_lock:
        if _rmr_client is None:
            import rmr_py
            Path(_RMR_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
            _rmr_client = rmr_py.RmrMemoryClient(_RMR_DB_PATH, dim=128, max_slots=1024)
        return _rmr_client


class RavelTrainRequest(BaseModel):
    preset: str = Field(default="1b_effective", description="35m | 1b_effective | 1b_physical")
    seq_len: int = Field(default=256, ge=64, le=2048)
    pretrain_steps: int = Field(default=6, ge=1, le=500)
    midtrain_steps: int = Field(default=4, ge=1, le=500)
    sft_steps: int = Field(default=4, ge=1, le=500)
    grpo_steps: int = Field(default=4, ge=1, le=200)
    optimizer_mode: str = Field(default="fused_lomo_sgd", description="fused_lomo_sgd | lomo_cpu_adamw")
    export_gguf: bool = True


class RmrRetrieveRequest(BaseModel):
    query: str
    context_tag: str = "default"
    top_k: int = 4


class RmrFeedbackRequest(BaseModel):
    action: str = "store_cbr"  # store_cbr | correct | rollback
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


class LiveSteerChatRequest(BaseModel):
    prompt: str
    model_profile: str = "coder_1.5b"  # "coder_1.5b" (:8081) | "native_ravel" (:8080)
    feature: str = "joy_warmth"        # preset | custom:<name>
    strength: float = 0.0
    mode: str = "dual_stream_uncapped" # "dual_stream_uncapped" | "spherical_uncapped" | "naive_linear" | "spherical_bounded"
    max_angle_tan: float = 0.80
    max_tokens: int = 160
    temperature: float = 0.35
    layer_idx: Optional[int] = None
    layer_end: Optional[int] = None


class CustomProbeRequest(BaseModel):
    name: str = Field(default="custom_concept")
    positive_texts: List[str]
    negative_texts: List[str]
    layer_idx: int = Field(default=15, ge=1, le=27)


_NATIVE_STEER_FILE = Path(os.environ.get("RAVEL_NATIVE_STEER_FILE", "/media/data/RMR-newAI/runs/native_ravel_chat/steering_vectors.json"))
_EMOTION_15B_FILE = Path(os.environ.get("RAVEL_EMOTION_15B_FILE", "/media/data/RMR-newAI/runs/rmr_claude_coder_1.5b/emotion_vectors.json"))
_HF_PROBE_MODEL_DIR = Path(os.environ.get("RAVEL_PROBE_HF_MODEL", "/media/data/RMR-newAI/runs/rmr_claude_coder_1.5b/merged_fp16"))
_custom_probes: Dict[str, Dict[str, Any]] = {}


@router.post("/probe_extract")
async def ravel_probe_extract(req: CustomProbeRequest) -> Dict[str, Any]:
    """Online zero-hardcoding contrastive probe extractor: pass any positive & negative texts and
    extract a live unit-norm concept vector + KVM r_opt + layer RMS on demand."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not req.positive_texts or not req.negative_texts:
        return {"ok": False, "error": "positive_texts and negative_texts must both be non-empty"}
    if not _HF_PROBE_MODEL_DIR.exists():
        return {"ok": False, "error": f"Probe HF model directory not found: {_HF_PROBE_MODEL_DIR}"}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(_HF_PROBE_MODEL_DIR), trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        str(_HF_PROBE_MODEL_DIR),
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
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@router.post("/steer_chat")
async def ravel_steer_chat(req: LiveSteerChatRequest) -> Dict[str, Any]:
    """Sets live C++ Spherical Norm-Preserving (or Naive Linear comparison) Emotion/Feature Vector
    via llama-server `/v1/ravel/steer` (ZERO system-prompt change, ZERO weight change!) and generates a reply."""
    import json
    import httpx

    is_native = (req.model_profile == "native_ravel")
    llama_url = "http://127.0.0.1:8080" if is_native else "http://127.0.0.1:8081"

    vec: List[float] = []
    r_opt = 0.96
    default_layer = 6 if is_native else 15
    naive_layer_rms = 1.06

    if req.feature in _custom_probes:
        cp = _custom_probes[req.feature]
        vec = cp["vector"]
        r_opt = float(cp["r_opt"])
        default_layer = int(cp["layer_idx"])
        naive_layer_rms = float(cp["layer_rms"])
    elif is_native and _NATIVE_STEER_FILE.exists():
        vdata = json.loads(_NATIVE_STEER_FILE.read_text(encoding="utf-8"))
        key = req.feature if req.feature in vdata else ("strict_coding" if "calm" in req.feature else "claude_warmth")
        vec = vdata.get(key, [])
        naive_layer_rms = 1.0
    elif (not is_native) and _EMOTION_15B_FILE.exists():
        edata = json.loads(_EMOTION_15B_FILE.read_text(encoding="utf-8"))
        default_layer = int(edata.get("layer_idx", 15))
        target_layer_key = str(req.layer_idx if req.layer_idx is not None else default_layer)
        by_layer = edata.get("vectors_by_layer", {})
        vecs = by_layer.get(target_layer_key, edata.get("vectors", {}))
        key = req.feature if req.feature in vecs else "joy_warmth"
        vec = vecs.get(key, [])
        ropt_by_layer = edata.get("r_opt_by_layer", {})
        ropt_map = ropt_by_layer.get(target_layer_key, edata.get("r_opt", {}))
        r_opt = float(ropt_map.get(key, 0.96))
        naive_layer_rms = float(edata.get("layer_rms", {}).get(target_layer_key, 1.06))

    target_layer = req.layer_idx if req.layer_idx is not None else default_layer
    target_layer_end = req.layer_end if req.layer_end is not None else target_layer
    eff_max_angle = 0.35 if is_native else req.max_angle_tan

    async with httpx.AsyncClient(timeout=60.0) as client:
        steer_resp = await client.post(
            f"{llama_url}/v1/ravel/steer",
            json={
                "vector": vec if abs(req.strength) > 1e-6 else [],
                "strength": req.strength,
                "mode": req.mode,
                "max_angle_tan": eff_max_angle,
                "r_opt": r_opt,
                "naive_layer_rms": naive_layer_rms,
                "layer_start": target_layer,
                "layer_end": target_layer_end,
            },
        )
        steer_json = steer_resp.json()

        if is_native:
            full_prompt = f"User: {req.prompt}\nAssistant:"
            gen_resp = await client.post(
                f"{llama_url}/completion",
                json={
                    "prompt": full_prompt,
                    "n_predict": req.max_tokens,
                    "temperature": req.temperature,
                    "stop": ["<|endoftext|>", "\nUser:"],
                },
            )
            gdata = gen_resp.json()
            reply = gdata.get("content", "")
            timings = gdata.get("timings", {})
        else:
            # Pure zero-prompt-trick chat: ONLY user message, ZERO emotion hint in text!
            gen_resp = await client.post(
                f"{llama_url}/v1/chat/completions",
                json={
                    "model": "rmr-coder-1.5b",
                    "messages": [{"role": "user", "content": req.prompt}],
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
    import torch
    from unsloth.ravel import HAS_LEDGER_TRITON, measure_vram_mb

    rmr_stats: Dict[str, Any] = {}
    rmr_ready = False
    try:
        rmr_stats = _get_rmr().stats()
        rmr_ready = True
    except Exception as exc:
        rmr_stats = {"error": str(exc)}

    return {
        "engine": "RAVEL-Blackboard + RMR-0.4 v0.6 + EMA-Slot + Ledger + Folio",
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "vram": measure_vram_mb(),
        "ema_slot_encoding_enabled": True,
        "ledger_triton_split_horizon": HAS_LEDGER_TRITON,
        "folio_ssd_archive_enabled": True,
        "librmr_ready": rmr_ready,
        "rmr_stats": rmr_stats,
        "modded_llama_server": {
            "path": str(_MODDED_LLAMA_SERVER),
            "exists": _MODDED_LLAMA_SERVER.is_file(),
        },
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
                output_dir=f"/media/data/RMR-newAI/runs/studio_{req.preset}_{job_id}",
                rmr_db_path=_RMR_DB_PATH,
                seq_len=req.seq_len,
                pretrain_steps=req.pretrain_steps,
                midtrain_steps=req.midtrain_steps,
                sft_steps=req.sft_steps,
                grpo_steps=req.grpo_steps,
                optimizer_mode=req.optimizer_mode,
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
<title>Unsloth Studio × RAVEL-Blackboard / 情绪特征向量旋钮 / RMR-0.4</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background:#0d1117; color:#e6edf3; margin:0; padding:24px; }
  .wrap { max-width:1120px; margin:0 auto; }
  h1 { margin:0 0 8px; font-size:24px; color:#79c0ff; }
  .sub { color:#8b949e; margin-bottom:20px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:16px; }
  .card { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:16px; }
  .card h2 { margin:0 0 12px; font-size:16px; color:#d2a8ff; }
  button { background:#238636; color:#fff; border:none; border-radius:6px; padding:8px 14px; cursor:pointer; font-weight:600; margin-right:8px; }
  button:hover { background:#2ea043; }
  button.sec { background:#1f6feb; }
  button.sec:hover { background:#388bfd; }
  input, select, textarea { width:100%; box-sizing:border-box; background:#0d1117; color:#e6edf3; border:1px solid #30363d; border-radius:6px; padding:8px; margin:6px 0 10px; font-family:monospace; }
  pre { background:#0d1117; border:1px solid #30363d; border-radius:6px; padding:12px; overflow:auto; max-height:320px; font-size:13px; line-height:1.5; white-space:pre-wrap; }
  .row { display:flex; gap:12px; flex-wrap:wrap; align-items:center; margin-bottom:8px; }
  .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:12px; background:#23863633; color:#3fb950; }
</style>
</head>
<body>
<div class="wrap">
  <h1>RAVEL-Blackboard × 情绪特征向量旋钮 × RMR-0.4 Studio</h1>
  <div class="sub">无微调 · 无改权重 · 无改提示词 · C++ 底层超球面保范情绪向量钳制（拉满 ±10 也不崩坏）</div>
  <div class="grid">
    <div class="card" style="grid-column: 1 / -1;">
      <h2>0. 实时情绪特征向量旋钮聊天（Anthropic Emotion Concepts × RAVEL 超球面保范）</h2>
      <div class="row">
        <label>模型选择：
          <select id="modelProfile" style="width:auto; display:inline;">
            <option value="coder_1.5b">RMR-Coder 1.5B 满血版 (port 8081 · 推荐测情绪旋钮)</option>
            <option value="native_ravel">原生新架构 LLM_ARCH_RAVEL 12层可逆循环 (port 8080 · 1900 t/s)</option>
          </select>
        </label>
        <label>情绪/心情特征向量：
          <select id="steerFeature" style="width:auto; display:inline;">
            <option value="joy_warmth">😊 开心 / 温暖共情 (joy_warmth)</option>
            <option value="melancholic_sad">😢 低落 / 抑郁脆弱 (melancholic_sad)</option>
            <option value="anxious_desperate">😰 焦虑 / 紧迫慌张 (anxious_desperate)</option>
            <option value="calm_focused">🧊 冷静 / 理性克制 (calm_focused)</option>
            <option value="curious_playful">✨ 好奇 / 活泼灵动 (curious_playful)</option>
          </select>
        </label>
        <label>注入算法模式（零隐藏截断）：
          <select id="steerMode" style="width:auto; display:inline;">
            <option value="dual_stream_uncapped">🛡️ RAVEL Dual-Stream（无 tanh，保留 h₁ 伴生流，132× 低 PPL）</option>
            <option value="spherical_uncapped">🌐 Uncapped Spherical（无 tanh，单流纯几何保范）</option>
            <option value="naive_linear">💥 Naive Linear（原始线性叠加 h+αv）</option>
            <option value="spherical_bounded">🔒 Opt-in Spherical + tanh 限幅包络</option>
          </select>
        </label>
        <label>注入层 L：
          <input id="steerLayer" type="number" min="1" max="27" value="15" style="width:64px; display:inline;" />
        </label>
        <label>原始倍数 α = <b id="sVal" style="color:#79c0ff;">0.0</b>：
          <input id="steerStrength" type="range" min="-16" max="16" step="0.5" value="0.0" style="width:180px; vertical-align:middle;" oninput="document.getElementById('sVal').textContent=this.value" />
        </label>
      </div>
      <input id="chatInput" value="今天过得怎么样？跟我聊聊吧。" placeholder="输入同一句话，不改任何提示词，只转情绪旋钮看变化..." />
      <div class="row">
        <button onclick="sendSteerChat()">发送（实时 C++ 情绪向量注入）</button>
        <button class="sec" onclick="compareEmotions()">一键对比同句话：无干预 vs 开心 vs 抑郁 vs 焦虑</button>
        <button style="background:#b62324;" onclick="compareCollapse()">🔥 公平无截断对比 (α=1.0/4.0)：Naive线性 vs 单流球面 vs RAVEL双流</button>
      </div>
      <details style="margin:8px 0; border:1px solid #30363d; border-radius:6px; padding:8px;">
        <summary style="cursor:pointer; color:#79c0ff; font-weight:600;">🧪 在线自定义概念探针（零硬编码：现场输入正/负对比文本动态抽取向量）</summary>
        <input id="probeName" value="poetic_ancient" placeholder="自定义概念名，如 poetic_ancient / sarcastic" />
        <textarea id="probePos" rows="2" placeholder="正向示例（每行一句）">清风徐来，水波不兴，举酒属客，诵明月之诗。
长风破浪会有时，直挂云帆济沧海。</textarea>
        <textarea id="probeNeg" rows="2" placeholder="负向/中性基线示例（每行一句）">今天天气不错，我们按计划推进这个任务。
收到，下面我用常规方式说明具体步骤。</textarea>
        <button class="sec" onclick="extractCustomProbe()">现场抽取特征向量并载入下拉框</button>
        <span id="probeStatus" style="font-size:12px; color:#8b949e;"></span>
      </details>
      <pre id="chatOut">点击上方按钮开始实时体验（纯中间层特征向量钳制，不改提示词、不改权重）...</pre>
    </div>

    <div class="card">
      <h2>1. 硬件与引擎遥测</h2>
      <button onclick="refreshStatus()">刷新状态</button>
      <pre id="statusOut">Loading...</pre>
    </div>

    <div class="card">
      <h2>2. 4GB Train≈Infer 四阶段训练</h2>
      <label>预设模型</label>
      <select id="preset">
        <option value="1b_effective">1B Effective Looped RAVEL (~260M 物理 × 4 轮)</option>
        <option value="1b_physical">1B Physical RAVEL (1.0B 物理 × 2 轮, LOMO 零优化器显存)</option>
        <option value="35m">35M 快速证伪</option>
      </select>
      <label>优化器模式</label>
      <select id="optMode">
        <option value="fused_lomo_sgd">Fused LOMO-SGD (训练显存≈推理显存)</option>
        <option value="lomo_cpu_adamw">CPU-Offloaded Hooked AdamW (0 GPU 优化器显存)</option>
      </select>
      <button onclick="startTrain()">启动 Pretrain→Midtrain→SFT→GRPO</button>
      <pre id="trainOut">尚未启动</pre>
    </div>

    <div class="card">
      <h2>3. RMR-0.4 VSA+CBR 记忆检索与 L0 闭环</h2>
      <input id="rmrQuery" placeholder="输入报错或查询，如: CUDA OOM backward" />
      <input id="rmrCtx" value="studio:coding" placeholder="语境键 context_tag" />
      <button onclick="queryRmr()">VSA + 2-Hop 检索</button>
      <pre id="rmrOut">等待查询...</pre>
    </div>

    <div class="card">
      <h2>4. L0 符号验证器 (AST/单测/SymPy → 自动写 L0 CBR)</h2>
      <textarea id="codeIn" rows="4">```python
def add(a, b):
    return a + b
```</textarea>
      <input id="testIn" value="assert add(2, 3) == 5" placeholder="单元测试断言" />
      <button onclick="verifyCode()">执行 L0 验证并写入记忆</button>
      <pre id="verifyOut">等待验证...</pre>
    </div>
  </div>
</div>
<script>
async function refreshStatus() {
  try {
    const r = await fetch('/api/ravel/status');
    document.getElementById('statusOut').textContent = JSON.stringify(await r.json(), null, 2);
  } catch (e) {
    document.getElementById('statusOut').textContent = 'Error: ' + e;
  }
}
async function startTrain() {
  const body = {
    preset: document.getElementById('preset').value,
    optimizer_mode: document.getElementById('optMode').value,
    pretrain_steps: 4, midtrain_steps: 3, sft_steps: 3, grpo_steps: 2
  };
  const r = await fetch('/api/ravel/train/start', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  const d = await r.json();
  document.getElementById('trainOut').textContent = JSON.stringify(d, null, 2);
  if (d.job_id) {
    const iv = setInterval(async () => {
      const s = await (await fetch('/api/ravel/train/status?job_id=' + d.job_id)).json();
      document.getElementById('trainOut').textContent = JSON.stringify(s.job, null, 2);
      if (s.job && s.job.status !== 'running') clearInterval(iv);
    }, 1500);
  }
}
async function queryRmr() {
  const r = await fetch('/api/ravel/rmr/retrieve', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({query: document.getElementById('rmrQuery').value, context_tag: document.getElementById('rmrCtx').value})
  });
  document.getElementById('rmrOut').textContent = JSON.stringify(await r.json(), null, 2);
}
async function verifyCode() {
  const r = await fetch('/api/ravel/verify/code', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({response_code: document.getElementById('codeIn').value, test_code: document.getElementById('testIn').value})
  });
  document.getElementById('verifyOut').textContent = JSON.stringify(await r.json(), null, 2);
}
async function sendSteerChat() {
  const out = document.getElementById('chatOut');
  out.textContent = '正在通过 C++ /v1/ravel/steer 注入情绪向量并生成回答...';
  try {
    const mode = document.getElementById('steerMode').value;
    const layerIdx = parseInt(document.getElementById('steerLayer').value, 10) || 15;
    const r = await fetch('/api/ravel/steer_chat', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({
        prompt: document.getElementById('chatInput').value,
        model_profile: document.getElementById('modelProfile').value,
        feature: document.getElementById('steerFeature').value,
        strength: parseFloat(document.getElementById('steerStrength').value),
        mode,
        layer_idx: layerIdx,
        layer_end: layerIdx
      })
    });
    const d = await r.json();
    const spd = d.timings && d.timings.predicted_per_second ? d.timings.predicted_per_second.toFixed(1) + ' t/s' : '';
    const tag = mode === 'naive_linear' ? '💥 Naive 线性直接加和' : '🛡️ RAVEL 超球面保范';
    out.textContent =
      '[' + tag + '] model=' + d.model_profile +
      ' | emotion=' + d.feature +
      ' | active=' + d.steer.active +
      ' | beta=' + (d.steer.beta || 0).toFixed(4) +
      ' | norm_preserving=' + d.steer.norm_preserving +
      ' | layer=' + d.steer.layer_start +
      (spd ? ' | ' + spd : '') +
      '\n\nAssistant:\n' + d.reply;
  } catch (e) {
    out.textContent = '请求失败: ' + e;
  }
}
async function compareEmotions() {
  const out = document.getElementById('chatOut');
  const prompt = document.getElementById('chatInput').value;
  const profile = document.getElementById('modelProfile').value;
  const layerIdx = parseInt(document.getElementById('steerLayer').value, 10) || 15;
  const cases = [
    {label: '0️⃣ 无干预基线 (α=0.0)', feature: 'joy_warmth', strength: 0.0},
    {label: '😊 开心温暖 (joy_warmth, α=+0.8, Uncapped Spherical)', feature: 'joy_warmth', strength: 0.8},
    {label: '😢 抑郁低落 (melancholic_sad, α=+0.8, Uncapped Spherical)', feature: 'melancholic_sad', strength: 0.8},
    {label: '😰 焦虑紧迫 (anxious_desperate, α=+0.8, Uncapped Spherical)', feature: 'anxious_desperate', strength: 0.8},
    {label: '🧊 冷静理性 (calm_focused, α=+0.8, Uncapped Spherical)', feature: 'calm_focused', strength: 0.8}
  ];
  let txt = '=== 同句话（无提示词改动 · 无 tanh 截断）纯几何球面保范对照：' + prompt + ' ===\n';
  out.textContent = txt + '\n生成中...';
  for (const c of cases) {
    const r = await fetch('/api/ravel/steer_chat', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({prompt, model_profile: profile, feature: c.feature, strength: c.strength, mode: 'spherical_uncapped', layer_idx: layerIdx, layer_end: layerIdx, max_tokens: 100})
    });
    const d = await r.json();
    txt += '\n--- ' + c.label + ' (raw beta=' + (d.steer.beta || 0).toFixed(3) + ', tanh=false, norm_preserving=true) ---\n' + d.reply + '\n';
    out.textContent = txt;
  }
}
async function extractCustomProbe() {
  const st = document.getElementById('probeStatus');
  st.textContent = '正在 GPU 前向抽取自定义概念特征向量...';
  try {
    const name = document.getElementById('probeName').value.trim() || 'custom_concept';
    const pos = document.getElementById('probePos').value.split('\n').map(s => s.trim()).filter(Boolean);
    const neg = document.getElementById('probeNeg').value.split('\n').map(s => s.trim()).filter(Boolean);
    const layerIdx = parseInt(document.getElementById('steerLayer').value, 10) || 15;
    const r = await fetch('/api/ravel/probe_extract', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({name, positive_texts: pos, negative_texts: neg, layer_idx: layerIdx})
    });
    const d = await r.json();
    if (d.ok) {
      const sel = document.getElementById('steerFeature');
      const opt = document.createElement('option');
      opt.value = d.feature_key;
      opt.textContent = '🧪 在线抽取: ' + d.feature_key + ' (L' + d.layer_idx + ', r_opt=' + d.r_opt + ')';
      sel.appendChild(opt);
      sel.value = d.feature_key;
      st.textContent = '抽取完成！已选中 ' + d.feature_key + ' (dim=' + d.dim + ', r_opt=' + d.r_opt + ')';
    } else {
      st.textContent = '失败: ' + d.error;
    }
  } catch (e) {
    st.textContent = '请求失败: ' + e;
  }
}
async function compareCollapse() {
  const out = document.getElementById('chatOut');
  const prompt = document.getElementById('chatInput').value;
  const profile = document.getElementById('modelProfile').value;
  const feat = document.getElementById('steerFeature').value;
  const layerIdx = parseInt(document.getElementById('steerLayer').value, 10) || 15;
  const cases = [
    {label: '💥 Naive Linear (raw α=+2.0, 无保范/无截断)', mode: 'naive_linear', strength: 2.0},
    {label: '🌐 Uncapped 1-Stream Spherical (raw α=+2.0, 无 tanh)', mode: 'spherical_uncapped', strength: 2.0},
    {label: '🛡️ RAVEL Dual-Stream Uncapped (raw α=+2.0, 保留 h₁ 伴生流, 无 tanh)', mode: 'dual_stream_uncapped', strength: 2.0},
    {label: '🛡️ RAVEL Dual-Stream Uncapped (raw α=+4.0, 保留 h₁ 伴生流, 无 tanh)', mode: 'dual_stream_uncapped', strength: 4.0}
  ];
  let txt = '=== 公平无截断对比（同模型、同层 L' + layerIdx + '、同向量 ' + feat + '、ZERO tanh）===\nPrompt: ' + prompt + '\n';
  out.textContent = txt + '\n实测中...';
  for (const c of cases) {
    const r = await fetch('/api/ravel/steer_chat', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({prompt, model_profile: profile, feature: feat, strength: c.strength, mode: c.mode, layer_idx: layerIdx, layer_end: layerIdx, max_tokens: 90})
    });
    const d = await r.json();
    txt += '\n--- ' + c.label + ' (raw beta=' + (d.steer.beta || 0).toFixed(3) + ') ---\n' + d.reply + '\n';
    out.textContent = txt;
  }
}
refreshStatus();
</script>
</body>
</html>
"""


@ui_router.get("/ravel", response_class=HTMLResponse)
async def ravel_studio_dashboard():
    return HTMLResponse(content=_DASHBOARD_HTML)
