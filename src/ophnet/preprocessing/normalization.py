"""Color normalization utilities."""

from __future__ import annotations

import cv2
import numpy as np


def normalize_fundus(image_rgb: np.ndarray, clip_percent: float = 1.0) -> np.ndarray:
    """Light contrast normalization per channel (percentile clip)."""
    out = image_rgb.astype(np.float32)
    for c in range(3):
        channel = out[:, :, c]
        lo = np.percentile(channel, clip_percent)
        hi = np.percentile(channel, 100 - clip_percent)
        if hi > lo:
            channel = (channel - lo) / (hi - lo) * 255.0
        out[:, :, c] = np.clip(channel, 0, 255)
    return out.astype(np.uint8)


def green_channel_clahe(image_rgb: np.ndarray) -> np.ndarray:
    """Enhance green channel with CLAHE (common ONH preprocessing)."""
    green = image_rgb[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(green)
    out = image_rgb.copy()
    out[:, :, 1] = enhanced
    return out
