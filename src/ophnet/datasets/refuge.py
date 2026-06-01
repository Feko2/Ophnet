"""REFUGE / REFUGE2 dataset loader.

Handles the official REFUGE distribution layout (as packaged in the
challenge archives), which nests images and masks in split-specific
folders and stores Disc/Cup masks as grayscale BMPs encoded:

    0   -> optic cup
    128 -> optic disc (neuroretinal rim)
    255 -> background
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from ophnet.datasets.base import BaseFundusDataset, FundusSample, MaskLabels

_IMAGE_EXTS = (".jpg", ".jpeg", ".png")


class RefugeDataset(BaseFundusDataset):
    # Candidate image / mask directories per split (first existing wins).
    SPLIT_LAYOUTS: dict[str, dict[str, list[str]]] = {
        "train": {
            "images": [
                "Training400",
                "REFUGE-Training400/Training400",
            ],
            "masks": [
                "Annotation-Training400/Disc_Cup_Masks",
                "REFUGE-Train400-GT/Disc_Cup_Masks",
            ],
        },
        "validation": {
            "images": [
                "REFUGE-Validation400/REFUGE-Validation400",
                "REFUGE-Validation400",
                "Validation400",
            ],
            "masks": [
                "REFUGE-Validation400-GT/REFUGE-Validation400-GT/Disc_Cup_Masks",
                "REFUGE-Validation400-GT/Disc_Cup_Masks",
            ],
        },
        "test": {
            "images": [
                "Test400",
                "REFUGE-Test400/Test400",
            ],
            "masks": [
                "REFUGE-Test-GT/Disc_Cup_Masks",
            ],
        },
    }

    _SPLIT_ALIASES = {
        "training": "train",
        "val": "validation",
    }

    @property
    def dataset_name(self) -> str:
        return "refuge"

    def _index_samples(self) -> None:
        split_key = self._SPLIT_ALIASES.get(self.split.lower(), self.split.lower())
        if split_key not in self.SPLIT_LAYOUTS:
            raise ValueError(f"Unknown split {self.split}. Use train/validation/test.")

        layout = self.SPLIT_LAYOUTS[split_key]
        img_dir = self._first_existing(layout["images"])
        mask_dir = self._first_existing(layout["masks"])
        if img_dir is None:
            return

        mask_index = self._build_mask_index(mask_dir) if mask_dir else {}

        for img_path in self._iter_images(img_dir):
            image_id = img_path.stem
            mask_path = mask_index.get(image_id)
            self.samples.append(
                FundusSample(
                    image_id=image_id,
                    image_path=img_path,
                    mask_path=mask_path,
                    laterality=self._infer_laterality(image_id),
                    glaucoma_label=self._infer_glaucoma_label(img_path),
                    cdr_vertical_gt=None,
                    source_dataset=self.dataset_name,
                    split=self.split,
                )
            )

    def load_mask(self, sample: FundusSample) -> np.ndarray | None:
        if sample.mask_path is None:
            return None
        raw = cv2.imread(str(sample.mask_path), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            return None
        return self._parse_grayscale_mask(raw)

    @staticmethod
    def _parse_grayscale_mask(raw: np.ndarray) -> np.ndarray:
        """Grayscale REFUGE mask -> {0 bg, 1 rim, 2 cup} label map."""
        disc_region = (raw <= 200)  # cup(0) + rim(128), excludes bg(255)
        cup_region = (raw < 64)     # cup is the darkest (~0)
        label = np.zeros(raw.shape, dtype=np.int64)
        label[disc_region] = int(MaskLabels.OPTIC_DISC)
        label[cup_region] = int(MaskLabels.OPTIC_CUP)
        return label

    def _first_existing(self, candidates: list[str]) -> Path | None:
        for rel in candidates:
            p = self.root / rel
            if p.exists():
                return p
        return None

    def _iter_images(self, img_dir: Path):
        files: list[Path] = []
        for ext in _IMAGE_EXTS:
            files.extend(img_dir.rglob(f"*{ext}"))
        files = [f for f in files if not self.is_hidden_or_resource(f)]
        return sorted(files, key=lambda p: p.stem)

    def _build_mask_index(self, mask_dir: Path) -> dict[str, Path]:
        index: dict[str, Path] = {}
        for ext in (".bmp", ".png", ".gif"):
            for f in mask_dir.rglob(f"*{ext}"):
                if self.is_hidden_or_resource(f):
                    continue
                index.setdefault(f.stem, f)
        return index

    @staticmethod
    def _infer_glaucoma_label(path: Path) -> int | None:
        path_lower = "/".join(path.parts).lower()
        if "non-glaucoma" in path_lower or "nonglaucoma" in path_lower or "/normal/" in path_lower:
            return 0
        if "glaucoma" in path_lower:
            return 1
        return None

    @staticmethod
    def _infer_laterality(image_id: str) -> str | None:
        m = re.search(r"[_-](L|R|Left|Right)(?:[_-]|$)", image_id, re.I)
        if not m:
            return None
        return "left" if m.group(1).lower() in {"l", "left"} else "right"
