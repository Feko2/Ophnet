"""Fundus image quality assessment."""

from __future__ import annotations

import cv2
import numpy as np


def assess_image_quality(image_rgb: np.ndarray) -> dict[str, float]:
    """
    Compute simple quality metrics.

    Returns:
        sharpness: Laplacian variance (higher = sharper)
        brightness: mean luminance 0-1
        contrast: std of luminance
        quality_score: normalized 0-1 composite
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean = float(gray.mean()) / 255.0
    std = float(gray.std()) / 255.0

    # Heuristic normalization for fundus (typical lap_var 50-500+)
    sharpness_score = min(1.0, lap_var / 300.0)
    brightness_score = 1.0 - abs(mean - 0.45) / 0.45
    contrast_score = min(1.0, std / 0.15)

    quality_score = 0.5 * sharpness_score + 0.25 * brightness_score + 0.25 * contrast_score
    quality_score = float(np.clip(quality_score, 0.0, 1.0))

    return {
        "sharpness": lap_var,
        "brightness": mean,
        "contrast": std,
        "sharpness_score": sharpness_score,
        "brightness_score": brightness_score,
        "contrast_score": contrast_score,
        "quality_score": quality_score,
    }
