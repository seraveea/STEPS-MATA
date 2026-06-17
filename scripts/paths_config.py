"""Project-relative path resolution for STEPS-MATA official release."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_PATH = PROJECT_ROOT / "config" / "paths.json"


@lru_cache(maxsize=1)
def _load_config() -> dict[str, Any]:
    with _CONFIG_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def project_root() -> Path:
    return PROJECT_ROOT


def _resolve(raw: str) -> Path:
    path = Path(os.path.expanduser(raw))
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def get_path(*keys: str) -> Path:
    node: Any = _load_config()
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            raise KeyError(f"Unknown path key: {'.'.join(keys)}")
        node = node[key]
    if not isinstance(node, str):
        raise TypeError(f"Path config {'.'.join(keys)} must be a string")
    return _resolve(node)


def hf_cache() -> Path:
    env = os.environ.get("HF_HOME") or os.environ.get("HF_CACHE")
    if env:
        return _resolve(env)
    return get_path("hf_cache")


def model_path(name: str) -> Path:
    env_key = f"MODEL_PATH_{name.upper()}"
    if env_key in os.environ:
        return _resolve(os.environ[env_key])
    return get_path("models", name)


def data_dir() -> Path:
    env = os.environ.get("DATA_DIR")
    if env:
        return _resolve(env)
    return get_path("data_dir")


def output_dir() -> Path:
    env = os.environ.get("OUTPUT_DIR")
    if env:
        return _resolve(env)
    return get_path("output_dir")


def logs_dir() -> Path:
    env = os.environ.get("LOGS_DIR")
    if env:
        return _resolve(env)
    return get_path("logs_dir")


def configure_hf_env() -> Path:
    cache = hf_cache()
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    return cache
