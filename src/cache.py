from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

from .io_utils import ensure_dir


def cache_path(cache_dir: str, file_id: str) -> str:
    return os.path.join(cache_dir, f"{file_id}.json")


def load(cache_dir: str, file_id: str) -> Optional[Dict[str, Any]]:
    path = cache_path(cache_dir, file_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save(cache_dir: str, file_id: str, payload: Dict[str, Any]) -> None:
    ensure_dir(cache_dir)
    path = cache_path(cache_dir, file_id)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

