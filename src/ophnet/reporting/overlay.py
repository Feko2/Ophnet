"""Visual overlay generation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ophnet.metrics.cdr import CDRResult
from ophnet.metrics.ellipse import EllipseFit


def generate_overlay(
    image_rgb: np.ndarray,
    disc_mask: np.ndarray,
    cup_mask: np.ndarray,
    cdr: CDRResult | None = None,
    onh_center: tuple[int, int] | None = None,
) -> np.ndarray:
    """Draw disc (green), cup (red), ellipses, CDR text."""
    out = image_rgb.copy()
    h, w = out.shape[:2]

    overlay = out.copy()
    overlay[disc_mask] = (0, 255, 0)
    overlay[cup_mask] = (255, 0, 0)
    out = cv2.addWeighted(out, 0.65, overlay, 0.35, 0)

    if cdr and cdr.disc_ellipse and cdr.disc_ellipse.valid:
        _draw_ellipse(out, cdr.disc_ellipse, (0, 200, 0))
    if cdr and cdr.cup_ellipse and cdr.cup_ellipse.valid:
        _draw_ellipse(out, cdr.cup_ellipse, (200, 0, 0))

    if onh_center:
        cv2.circle(out, onh_center, 8, (255, 255, 0), 2)

    if cdr and cdr.cdr_vertical is not None:
        text = f"V-CDR: {cdr.cdr_vertical:.2f}  H-CDR: {cdr.cdr_horizontal:.2f}"
        cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    return out


def _draw_ellipse(img: np.ndarray, el: EllipseFit, color: tuple[int, int, int]) -> None:
    axes = (int(el.axes[0] * 2), int(el.axes[1] * 2))
    center = (int(el.center[0]), int(el.center[1]))
    cv2.ellipse(img, center, axes, el.angle_deg, 0, 360, color, 2)


def save_overlay(image_rgb: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)
    return path
