"""Optic nerve head detection via green-channel morphology."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ophnet.preprocessing.normalization import green_channel_clahe


@dataclass
class ONHDetection:
    center_x: int
    center_y: int
    radius: int
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2


class ONHDetector:
    """
    Brightness-based ONH localization on fundus images.

    Uses green channel CLAHE + large-kernel opening to highlight the optic disc.
    Swappable later with a learned detector.
    """

    def __init__(
        self,
        min_radius: int = 40,
        max_radius: int = 120,
        search_scale: float = 0.35,
    ) -> None:
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.search_scale = search_scale

    def detect(self, image_rgb: np.ndarray) -> ONHDetection | None:
        h, w = image_rgb.shape[:2]
        enhanced = green_channel_clahe(image_rgb)
        green = enhanced[:, :, 1].astype(np.float32)

        # Suppress vessels: morphological opening with large kernel
        k = max(15, int(min(h, w) * 0.03) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        opened = cv2.morphologyEx(green.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        blurred = cv2.GaussianBlur(opened, (0, 0), sigmaX=15)

        # Search in central region (ONH usually not at edges)
        margin_x = int(w * (0.5 - self.search_scale))
        margin_y = int(h * (0.5 - self.search_scale))
        x0, x1 = margin_x, w - margin_x
        y0, y1 = margin_y, h - margin_y
        roi = blurred[y0:y1, x0:x1]

        if roi.size == 0:
            return None

        _, _, _, max_loc = cv2.minMaxLoc(roi)
        cx = int(max_loc[0] + x0)
        cy = int(max_loc[1] + y0)

        # Estimate radius from thresholded disc region
        radius = self._estimate_radius(blurred, cx, cy, h, w)
        radius = int(np.clip(radius, self.min_radius, self.max_radius))

        # Confidence from peak prominence vs local mean
        peak = float(blurred[cy, cx])
        local = blurred[
            max(0, cy - radius) : min(h, cy + radius),
            max(0, cx - radius) : min(w, cx + radius),
        ]
        mean_local = float(local.mean()) if local.size else peak
        confidence = float(np.clip((peak - mean_local) / (mean_local + 1e-6), 0, 1))

        x1b = min(w, cx + radius)
        y1b = min(h, cy + radius)
        x0b = max(0, cx - radius)
        y0b = max(0, cy - radius)

        return ONHDetection(
            center_x=cx,
            center_y=cy,
            radius=radius,
            confidence=confidence,
            bbox=(x0b, y0b, x1b, y1b),
        )

    def crop_onh(
        self,
        image_rgb: np.ndarray,
        detection: ONHDetection,
        crop_size: int = 256,
    ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """Square crop centered on ONH, resized to crop_size."""
        h, w = image_rgb.shape[:2]
        half = max(detection.radius * 2, crop_size // 2)
        cx, cy = detection.center_x, detection.center_y
        x0 = max(0, cx - half)
        y0 = max(0, cy - half)
        x1 = min(w, cx + half)
        y1 = min(h, cy + half)
        crop = image_rgb[y0:y1, x0:x1]
        crop_resized = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
        return crop_resized, (x0, y0, x1, y1)

    def _estimate_radius(
        self, blurred: np.ndarray, cx: int, cy: int, h: int, w: int
    ) -> int:
        patch_r = self.max_radius
        y0 = max(0, cy - patch_r)
        y1 = min(h, cy + patch_r)
        x0 = max(0, cx - patch_r)
        x1 = min(w, cx + patch_r)
        patch = blurred[y0:y1, x0:x1]
        thresh = float(patch.mean() + 0.5 * patch.std())
        mask = (patch >= thresh).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return (self.min_radius + self.max_radius) // 2
        cnt = max(contours, key=cv2.contourArea)
        (_, _), radius = cv2.minEnclosingCircle(cnt)
        return int(radius)
