"""Laterality (left/right eye) detection."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def detect_laterality(
    image_rgb: np.ndarray,
    onh_center_x: int | None = None,
    image_id: str | None = None,
) -> tuple[str, float]:
    """
    Determine left vs right eye.

    Priority:
    1. Filename pattern (L/R)
    2. ONH horizontal position (nasal side has ONH offset)
    """
    if image_id:
        lat = _laterality_from_id(image_id)
        if lat:
            return lat, 0.95

    if onh_center_x is not None:
        h, w = image_rgb.shape[:2]
        norm_x = onh_center_x / w
        # Fundus cameras: temporal side often darker; ONH typically nasal.
        # Heuristic: ONH left of center -> likely right eye (standard fundus orientation)
        if norm_x < 0.45:
            return "right", 0.6
        if norm_x > 0.55:
            return "left", 0.6

    return "unknown", 0.3


def _laterality_from_id(image_id: str) -> str | None:
    m = re.search(r"[_-]?(L|R|Left|Right)(?:[_-]|$)", image_id, re.I)
    if not m:
        return None
    return "left" if m.group(1).lower() in {"l", "left"} else "right"
