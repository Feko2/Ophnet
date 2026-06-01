"""REFUGE / REFUGE2 dataset loader."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from ophnet.datasets.base import BaseFundusDataset, FundusSample, MaskLabels


class RefugeDataset(BaseFundusDataset):
    """
    Supports common REFUGE directory layouts.

    Images: Training400/Glaucoma|Non-Glaucoma, Validation400, Test400
    Masks: REFUGE-*-GT/Disc_Cup_Masks (combined disc+cup PNG)
    """

    SPLIT_MAP = {
        "train": ("Training400", "REFUGE-Train400-GT"),
        "training": ("Training400", "REFUGE-Train400-GT"),
        "val": ("Validation400", "REFUGE-Validation400-GT"),
        "validation": ("Validation400", "REFUGE-Validation400-GT"),
        "test": ("Test400", "REFUGE-Test400-GT"),
    }

    @property
    def dataset_name(self) -> str:
        return "refuge"

    def _index_samples(self) -> None:
        split_key = self.split.lower()
        if split_key not in self.SPLIT_MAP:
            raise ValueError(f"Unknown split {self.split}. Use train/validation/test.")

        img_folder_name, gt_folder_name = self.SPLIT_MAP[split_key]
        img_root = self.root / img_folder_name
        gt_root = self.root / gt_folder_name / "Disc_Cup_Masks"

        if not img_root.exists():
            return

        image_paths: list[Path] = []
        for sub in img_root.iterdir():
            if sub.is_dir():
                image_paths.extend(sorted(sub.glob("*.jpg")))
                image_paths.extend(sorted(sub.glob("*.png")))
            elif sub.suffix.lower() in {".jpg", ".png"}:
                image_paths.append(sub)

        if not image_paths:
            image_paths = sorted(img_root.rglob("*.jpg")) + sorted(img_root.rglob("*.png"))

        for img_path in image_paths:
            image_id = img_path.stem
            mask_path = self._resolve_mask_path(gt_root, image_id)
            glaucoma = self._infer_glaucoma_label(img_path)
            laterality = self._infer_laterality(image_id)

            image = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            mask = None
            if mask_path and mask_path.exists():
                mask = self._parse_refuge_mask(mask_path)

            self.samples.append(
                FundusSample(
                    image_id=image_id,
                    image_path=img_path,
                    image=image,
                    mask=mask,
                    laterality=laterality,
                    glaucoma_label=glaucoma,
                    cdr_vertical_gt=None,
                    source_dataset=self.dataset_name,
                    split=self.split,
                )
            )

    def _resolve_mask_path(self, gt_root: Path, image_id: str) -> Path | None:
        candidates = [
            gt_root / f"{image_id}.bmp",
            gt_root / f"{image_id}.png",
            gt_root / f"{image_id}_disc_cup_mask.bmp",
        ]
        for p in candidates:
            if p.exists():
                return p
        return None

    def _parse_refuge_mask(self, mask_path: Path) -> np.ndarray:
        """REFUGE GT: blue=disc, green=cup (BGR when read with OpenCV)."""
        raw = cv2.imread(str(mask_path))
        if raw is None:
            raise FileNotFoundError(mask_path)
        # BGR channels
        disc = raw[:, :, 0]  # blue channel in BGR = disc in standard REFUGE encoding
        cup = raw[:, :, 1]   # green = cup
        # Some releases use R=disc G=cup; detect by pixel counts
        if disc.sum() < cup.sum():
            disc, cup = raw[:, :, 2], raw[:, :, 1]
        return self.encode_multiclass_mask(disc, cup)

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
        m = re.search(r"[_-](L|R|Left|Right)", image_id, re.I)
        if not m:
            return None
        token = m.group(1).lower()
        if token in {"l", "left"}:
            return "left"
        return "right"
