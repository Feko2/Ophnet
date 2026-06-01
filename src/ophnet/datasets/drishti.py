"""Drishti-GS dataset loader (lazy-loading)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ophnet.datasets.base import BaseFundusDataset, FundusSample


class DrishtiGSDataset(BaseFundusDataset):
    """
    Expected layout:
      root/images/*.png
      root/mask/disc/*.png
      root/mask/cup/*.png
    """

    @property
    def dataset_name(self) -> str:
        return "drishti_gs"

    def _find_images_dir(self) -> Path:
        for candidate in [
            self.root / "images",
            self.root / "Images",
            self.root / "Drishti-GS" / "images",
        ]:
            if candidate.exists():
                return candidate
        return self.root / "images"

    def _find_mask_dir(self, part: str) -> Path:
        for candidate in [
            self.root / "mask" / part,
            self.root / "Mask" / part,
            self.root / "masks" / part,
            self.root / "Drishti-GS" / "mask" / part,
        ]:
            if candidate.exists():
                return candidate
        return self.root / "mask" / part

    def _index_samples(self) -> None:
        img_dir = self._find_images_dir()
        disc_dir = self._find_mask_dir("disc")
        cup_dir = self._find_mask_dir("cup")
        if not img_dir.exists():
            return

        for img_path in self._iter_images(img_dir):
            stem = img_path.stem
            disc_path = self._match_mask(disc_dir, stem)
            cup_path = self._match_mask(cup_dir, stem)
            self.samples.append(
                FundusSample(
                    image_id=stem,
                    image_path=img_path,
                    mask_path=disc_path,
                    laterality=None,
                    glaucoma_label=None,
                    cdr_vertical_gt=None,
                    source_dataset=self.dataset_name,
                    split=self.split,
                    extra={"cup_path": str(cup_path) if cup_path else None},
                )
            )

    def load_mask(self, sample: FundusSample) -> np.ndarray | None:
        cup_path = sample.extra.get("cup_path")
        if sample.mask_path is None or cup_path is None:
            return None
        disc = cv2.imread(str(sample.mask_path), cv2.IMREAD_GRAYSCALE)
        cup = cv2.imread(str(cup_path), cv2.IMREAD_GRAYSCALE)
        if disc is None or cup is None:
            return None
        return self.encode_multiclass_mask(disc, cup)

    def _iter_images(self, img_dir: Path):
        files: list[Path] = []
        for ext in (".png", ".jpg", ".jpeg", ".tif", ".bmp"):
            files.extend(img_dir.rglob(f"*{ext}"))
        files = [f for f in files if not self.is_hidden_or_resource(f)]
        return sorted(files, key=lambda p: p.stem)

    def _match_mask(self, mask_dir: Path, stem: str) -> Path | None:
        if not mask_dir.exists():
            return None
        for ext in (".png", ".bmp", ".jpg", ".tif"):
            p = mask_dir / f"{stem}{ext}"
            if p.exists():
                return p
        matches = [m for m in mask_dir.glob(f"{stem}*") if not self.is_hidden_or_resource(m)]
        return matches[0] if matches else None
