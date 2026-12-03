# Source: https://github.com/orailix/ride/blob/7c197072b374d2ee0ace209a7ec61e165d02d572/src/dataset/pipeline/helpers.py
# RIDE-L changes: retain only YAML read/write and BOM cleanup for Gold;
# omit the unrelated manifest pipeline helpers.
"""YAML input and output used by the Gold dataset builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _strip_bom(text: str) -> str:
    """Remove a leading byte-order mark from a decoded string."""
    return text.lstrip("\ufeff") if text.startswith("\ufeff") else text


def _sanitize(obj: Any) -> Any:
    """Recursively remove byte-order marks from YAML keys and string values."""
    if isinstance(obj, dict):
        return {(_strip_bom(k) if isinstance(k, str) else k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(item) for item in obj]
    if isinstance(obj, str):
        return _strip_bom(obj)
    return obj


def read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file into a sanitized dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"YAML file not found: {path}")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="utf-8")
    return _sanitize(yaml.safe_load(text) or {})


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    """Write a dictionary as YAML, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)
