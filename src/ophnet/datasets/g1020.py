"""G1020 dataset loader."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from ophnet.datasets.base import BaseFundusDataset, FundusSample


class G1020Dataset(BaseFundusDataset):
    """
    Expected layout:
      root/images/
      root/masks/disc/
      root/masks/cup/
      root/labels.csv  (image_id, glaucoma, cdr_vertical, laterality)
    """

    @property
    def dataset_name(self) -> str:
        return "g1020"

    def _index_samples(self) -> None:
        img_dir = self.root / "images"
        if not img_dir.exists():
            img_dir = self.root / "Images"
        disc_dir = self.root / "masks" / "disc"
        cup_dir = self.root / "masks" / "cup"
        labels = self._load_labels_csv(self.root / "labels.csv")

        if not img_dir.exists():
            return

        for img_path in sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png")):
            stem = img_path.stem
            meta = labels.get(stem, {})
            disc_path = disc_dir / f"{stem}.png" if disc_dir.exists() else None
            cup_path = cup_dir / f"{stem}.png" if cup_dir.exists() else None
            if disc_path and not disc_path.exists():
                disc_path = next(disc_dir.glob(f"{stem}*"), None) if disc_dir.exists() else None
            if cup_path and not cup_path.exists():
                cup_path = next(cup_dir.glob(f"{stem}*"), None) if cup_dir.exists() else None

            image = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            mask = None
            if disc_path and cup_path and disc_path.exists() and cup_path.exists():
                disc = cv2.imread(str(disc_path), cv2.IMREAD_GRAYSCALE)
                cup = cv2.imread(str(cup_path), cv2.IMREAD_GRAYSCALE)
                mask = self.encode_multiclass_mask(disc, cup)

            glaucoma = meta.get("glaucoma")
            if glaucoma is not None:
                glaucoma = int(glaucoma)

            self.samples.append(
                FundusSample(
                    image_id=stem,
                    image_path=img_path,
                    image=image,
                    mask=mask,
                    laterality=meta.get("laterality"),
                    glaucoma_label=glaucoma,
                    cdr_vertical_gt=meta.get("cdr_vertical"),
                    source_dataset=self.dataset_name,
                    split=self.split,
                )
            )

    @staticmethod
    def _load_labels_csv(path: Path) -> dict[str, dict]:
        if not path.exists():
            return {}
        out: dict[str, dict] = {}
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                image_id = row.get("image_id") or row.get("id") or row.get("filename", "")
                image_id = Path(image_id).stem
                lat = row.get("laterality")
                cdr = row.get("cdr_vertical") or row.get("vCDR")
                glaucoma = row.get("glaucoma") or row.get("label")
                out[image_id] = {
                    "laterality": lat.lower() if lat else None,
                    "cdr_vertical": float(cdr) if cdr else None,
                    "glaucoma": glaucoma,
                }
        return out
