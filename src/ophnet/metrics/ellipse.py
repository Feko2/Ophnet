"""Ellipse fitting for disc and cup masks."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class EllipseFit:
    center: tuple[float, float]
    axes: tuple[float, float]  # semi-major, semi-minor (full diameters / 2 in OpenCV convention)
    angle_deg: float
    valid: bool


def fit_ellipse_to_mask(mask: np.ndarray) -> EllipseFit | None:
    """Fit ellipse to largest contour of binary mask."""
    mask_u8 = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 5:
        return None
    ellipse = cv2.fitEllipse(cnt)
    (cx, cy), (ma, mi), angle = ellipse
    if ma < 1 or mi < 1:
        return None
    # OpenCV returns full axis lengths
    return EllipseFit(
        center=(float(cx), float(cy)),
        axes=(float(ma) / 2.0, float(mi) / 2.0),
        angle_deg=float(angle),
        valid=True,
    )
