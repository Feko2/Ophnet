"""Abstract fundus dataset interface (lazy-loading)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

import cv2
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
    """Normalized sample descriptor. Images/masks are loaded lazily."""

    image_id: str
    image_path: Path
    mask_path: Path | None  # primary mask path (dataset-specific meaning)
    laterality: str | None
    glaucoma_label: int | None  # 0 normal, 1 glaucoma, None unknown
    cdr_vertical_gt: float | None
    source_dataset: str
    split: str
    extra: dict[str, Any] = field(default_factory=dict)


class BaseFundusDataset(Dataset, ABC):
    """Common interface. Subclasses index samples and implement mask loading."""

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
        """Populate self.samples from dataset layout (paths only)."""

    @property
    @abstractmethod
    def dataset_name(self) -> str:
        """Human-readable dataset identifier."""

    def __len__(self) -> int:
        return len(self.samples)

    def get_raw_sample(self, idx: int) -> FundusSample:
        return self.samples[idx]

    def load_image(self, sample: FundusSample) -> np.ndarray:
        bgr = cv2.imread(str(sample.image_path))
        if bgr is None:
            raise FileNotFoundError(f"Cannot read image: {sample.image_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def load_mask(self, sample: FundusSample) -> np.ndarray | None:
        """Override per dataset. Returns HxW int label map or None."""
        return None

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        image = self.load_image(sample)
        mask = self.load_mask(sample)

        if self.transform is not None:
            if mask is not None:
                out = self.transform(image=image, mask=mask)
                image = out["image"]
                mask = out["mask"]
            else:
                image = self.transform(image=image)["image"]

        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        result: dict[str, Any] = {
            "image": image,
            "image_id": sample.image_id,
            "laterality": sample.laterality if sample.laterality is not None else "unknown",
            "glaucoma_label": sample.glaucoma_label if sample.glaucoma_label is not None else -1,
            "source_dataset": sample.source_dataset,
            "split": sample.split,
            "image_path": str(sample.image_path),
        }

        if mask is not None:
            if isinstance(mask, np.ndarray):
                mask = torch.from_numpy(mask)
            result["mask"] = mask.long()

        return result

    @staticmethod
    def encode_multiclass_mask(disc: np.ndarray, cup: np.ndarray) -> np.ndarray:
        """Combine binary disc/cup masks into single HxW label map.

        `disc` should be the FULL optic disc region (rim + cup).
        `cup` overwrites disc so the resulting map is {0 bg, 1 rim, 2 cup}.
        """
        disc_bin = (disc > 127).astype(np.uint8)
        cup_bin = (cup > 127).astype(np.uint8)
        label = np.zeros_like(disc_bin, dtype=np.int64)
        label[disc_bin > 0] = int(MaskLabels.OPTIC_DISC)
        label[cup_bin > 0] = int(MaskLabels.OPTIC_CUP)
        return label

    @staticmethod
    def is_hidden_or_resource(path: Path) -> bool:
        """Skip macOS resource forks and __MACOSX entries."""
        return path.name.startswith("._") or "__MACOSX" in path.parts
