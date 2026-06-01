"""Abstract fundus dataset interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class MaskLabels(IntEnum):
    """Semantic mask channel indices."""

    BACKGROUND = 0
    OPTIC_DISC = 1
    OPTIC_CUP = 2


@dataclass
class FundusSample:
    """Normalized sample returned by all dataset loaders."""

    image_id: str
    image_path: Path
    image: np.ndarray  # RGB uint8 HxWx3
    mask: np.ndarray | None  # HxW int {0,1,2} or None at inference
    laterality: str | None  # "left" | "right" | None
    glaucoma_label: int | None  # 0 normal, 1 glaucoma, None unknown
    cdr_vertical_gt: float | None
    source_dataset: str
    split: str
    extra: dict[str, Any] = field(default_factory=dict)


class BaseFundusDataset(Dataset, ABC):
    """Common interface: __getitem__ returns tensor dict for training."""

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        transform=None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.samples: list[FundusSample] = []
        self._index_samples()

    @abstractmethod
    def _index_samples(self) -> None:
        """Populate self.samples from dataset layout."""

    @property
    @abstractmethod
    def dataset_name(self) -> str:
        """Human-readable dataset identifier."""

    def __len__(self) -> int:
        return len(self.samples)

    def get_raw_sample(self, idx: int) -> FundusSample:
        return self.samples[idx]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        image = sample.image
        mask = sample.mask

        if self.transform is not None:
            if mask is not None:
                out = self.transform(image=image, mask=mask)
                image = out["image"]
                mask = out["mask"]
            else:
                out = self.transform(image=image)
                image = out["image"]

        # Albumentations returns CHW float tensor after ToTensorV2
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        result: dict[str, Any] = {
            "image": image,
            "image_id": sample.image_id,
            "laterality": sample.laterality,
            "glaucoma_label": sample.glaucoma_label,
            "cdr_vertical_gt": sample.cdr_vertical_gt,
            "source_dataset": sample.source_dataset,
            "split": sample.split,
            "image_path": str(sample.image_path),
        }

        if mask is not None:
            if isinstance(mask, np.ndarray):
                mask = torch.from_numpy(mask).long()
            result["mask"] = mask

        return result

    @staticmethod
    def encode_multiclass_mask(disc: np.ndarray, cup: np.ndarray) -> np.ndarray:
        """Combine binary disc/cup masks into single HxW label map."""
        disc_bin = (disc > 127).astype(np.uint8)
        cup_bin = (cup > 127).astype(np.uint8)
        label = np.zeros_like(disc_bin, dtype=np.int64)
        label[disc_bin > 0] = int(MaskLabels.OPTIC_DISC)
        label[cup_bin > 0] = int(MaskLabels.OPTIC_CUP)
        return label

    @staticmethod
    def one_hot_from_mask(mask: torch.Tensor, num_classes: int = 3) -> torch.Tensor:
        """Convert HxW label map to CxHxW float tensor."""
        h, w = mask.shape
        out = torch.zeros(num_classes, h, w, dtype=torch.float32)
        for c in range(num_classes):
            out[c] = (mask == c).float()
        return out
