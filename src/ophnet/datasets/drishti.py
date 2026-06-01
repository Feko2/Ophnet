"""Drishti-GS dataset loader."""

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
    Alternative:
      root/Drishti-GS/...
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

    def _index_samples(self) -> None:
        img_dir = self._find_images_dir()
        disc_dir = self._find_mask_dir("disc")
        cup_dir = self._find_mask_dir("cup")

        if not img_dir.exists():
            return

        for img_path in sorted(img_dir.glob("*.png")) + sorted(img_dir.glob("*.jpg")):
            stem = img_path.stem
            disc_path = self._match_mask(disc_dir, stem)
            cup_path = self._match_mask(cup_dir, stem)
            image = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            mask = None
            if disc_path and cup_path:
                disc = cv2.imread(str(disc_path), cv2.IMREAD_GRAYSCALE)
                cup = cv2.imread(str(cup_path), cv2.IMREAD_GRAYSCALE)
                mask = self.encode_multiclass_mask(disc, cup)

            self.samples.append(
                FundusSample(
                    image_id=stem,
                    image_path=img_path,
                    image=image,
                    mask=mask,
                    laterality=None,
                    glaucoma_label=None,
                    cdr_vertical_gt=None,
                    source_dataset=self.dataset_name,
                    split=self.split,
                )
            )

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

    @staticmethod
    def _match_mask(mask_dir: Path, stem: str) -> Path | None:
        if not mask_dir.exists():
            return None
        for ext in (".png", ".bmp", ".jpg"):
            p = mask_dir / f"{stem}{ext}"
            if p.exists():
                return p
        # Drishti naming: gdrishtiXX_YY.png vs gdrishtiXX_odsegYY.png
        matches = list(mask_dir.glob(f"{stem}*"))
        return matches[0] if matches else None
