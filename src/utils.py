"""Utility helpers."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def clamp01(x: float) -> float:
    """Clamp numeric value to [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x


def sigmoid(x: float) -> float:
    """Numerically stable sigmoid."""
    if x >= 0:
        z = pow(2.718281828, -x)
        return 1 / (1 + z)
    z = pow(2.718281828, x)
    return z / (1 + z)


def stable_hash(payload: dict[str, Any]) -> str:
    """Create a stable hash for caching LLM outputs."""
    dumped = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()
