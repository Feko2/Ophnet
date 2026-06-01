"""Abstract segmenter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class SegmentationResult:
    label_map: np.ndarray  # HxW int {0,1,2}
    disc_mask: np.ndarray  # HxW bool
    cup_mask: np.ndarray
    logits: np.ndarray | None
    confidence: float


class BaseSegmenter(ABC):
    """Swappable OD/OC segmentation backend."""

    @abstractmethod
    def predict(self, image_rgb: np.ndarray) -> SegmentationResult:
        """Run segmentation on RGB uint8 image."""

    @abstractmethod
    def load_weights(self, checkpoint_path: str) -> None:
        """Load model weights."""

    def preprocess_tensor(self, image_rgb: np.ndarray, size: int = 512) -> torch.Tensor:
        import cv2

        img = cv2.resize(image_rgb, (size, size))
        t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return (t - mean) / std
