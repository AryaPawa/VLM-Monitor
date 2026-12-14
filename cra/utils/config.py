"""Config loading with ${VAR:-default} environment expansion.

All paths in the repo are resolved through `configs/paths.yaml`, so the professor only
has to set CRA_ROOT (or nothing, if running from the repo root).
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(:-([^}]*))?\}")


def expand_env(value: str) -> str:
    """Expand ${VAR} and ${VAR:-default}. Unset variables without a default raise."""

    def repl(m: re.Match) -> str:
        name, has_default, default = m.group(1), m.group(2), m.group(3)
        if name in os.environ and os.environ[name] != "":
            return os.environ[name]
        if has_default is not None:
            return default
        raise KeyError(f"Environment variable {name} is not set and has no default")

    prev = None
    out = value
    while prev != out:  # allow nested defaults such as ${A:-${B:-x}}
        prev = out
        out = _ENV_PATTERN.sub(repl, out)
    return out


def _expand(obj: Any) -> Any:
    if isinstance(obj, str):
        return expand_env(obj)
    if isinstance(obj, list):
        return [_expand(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    return obj


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return _expand(data)


def load_paths() -> dict[str, Path]:
    """Return resolved, absolute paths from configs/paths.yaml (env-overridable)."""
    raw = load_yaml(REPO_ROOT / "configs" / "paths.yaml")
    out: dict[str, Path] = {}
    for k, v in raw.items():
        p = Path(v)
        if not p.is_absolute():
            p = REPO_ROOT / p
        out[k] = p
    return out


def load_models() -> dict[str, dict]:
    return load_yaml(REPO_ROOT / "configs" / "models.yaml")["models"]
