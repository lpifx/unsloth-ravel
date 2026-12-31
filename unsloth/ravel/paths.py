"""Portable path resolution for RAVEL-Blackboard + RMR-0.4 + llama.cpp-ravel.

Eliminates all machine-specific hardcoded paths: discovers workspace root dynamically from
package location or environment variables (`RAVEL_WORKSPACE_ROOT`, `LLAMA_CPP_DIR`,
`LLAMA_RMR_DB`, `STUDIO_RMR_DB`, `LIBRMR_PY_DIR`, `RAVEL_RUNS_DIR`).
"""

from __future__ import annotations

import os
from pathlib import Path


def get_workspace_root() -> Path:
    env_root = os.environ.get("RAVEL_WORKSPACE_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    # This file lives at <workspace>/unsloth/unsloth/ravel/paths.py
    pkg_parent = Path(__file__).resolve().parents[3]
    if (pkg_parent / "llama.cpp").exists() or (pkg_parent / "librmr").exists():
        return pkg_parent
    return Path.cwd().resolve()


def get_llama_cpp_dir() -> Path:
    env_dir = os.environ.get("LLAMA_CPP_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    bin_env = os.environ.get("UNSLOTH_LLAMA_CPP_PATH", "").strip()
    if bin_env:
        p = Path(bin_env).expanduser().resolve()
        if p.name == "bin" and p.parent.name == "build":
            return p.parent.parent
    return get_workspace_root() / "llama.cpp"


def get_llama_server_path() -> Path:
    for var in ("UNSLOTH_RAVEL_LLAMA_SERVER", "LLAMA_SERVER_PATH"):
        val = os.environ.get(var, "").strip()
        if val:
            return Path(val).expanduser().resolve()
    return get_llama_cpp_dir() / "build" / "bin" / "llama-server"


def get_llama_quantize_path() -> Path:
    return get_llama_cpp_dir() / "build" / "bin" / "llama-quantize"


def get_llama_convert_path() -> Path:
    return get_llama_cpp_dir() / "convert_hf_to_gguf.py"


def get_librmr_py_dir() -> Path:
    env_dir = os.environ.get("LIBRMR_PY_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    cand = get_workspace_root() / "librmr" / "python"
    if cand.exists():
        return cand
    return get_llama_cpp_dir() / "vendor" / "librmr" / "python"


def get_rmr_db_path() -> str:
    for var in ("LLAMA_RMR_DB", "STUDIO_RMR_DB"):
        val = os.environ.get(var, "").strip()
        if val:
            return str(Path(val).expanduser().resolve())
    return str(get_workspace_root() / "rmr_store" / "default_rmr")


def get_runs_dir() -> Path:
    env_dir = os.environ.get("RAVEL_RUNS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return get_workspace_root() / "runs"
