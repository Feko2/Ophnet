"""Geometric mask metrics."""

from __future__ import annotations

import numpy as np


def compute_geometry_metrics(disc_mask: np.ndarray, cup_mask: np.ndarray) -> dict[str, float]:
    disc_area = float(disc_mask.sum())
    cup_area = float(cup_mask.sum())
    intersection = float((disc_mask & cup_mask).sum())
    union = float((disc_mask | cup_mask).sum())

    containment_ratio = intersection / (cup_area + 1e-6) if cup_area > 0 else 0.0
    cup_disc_area_ratio = cup_area / (disc_area + 1e-6) if disc_area > 0 else 0.0
    iou = intersection / (union + 1e-6) if union > 0 else 0.0

    return {
        "disc_area": disc_area,
        "cup_area": cup_area,
        "containment_ratio": float(np.clip(containment_ratio, 0, 1)),
        "cup_disc_area_ratio": float(cup_disc_area_ratio),
        "disc_cup_iou": float(iou),
    }
