"""G1020 dataset loader (lazy-loading)."""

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

        for img_path in self._iter_images(img_dir):
            stem = img_path.stem
            meta = labels.get(stem, {})
            disc_path = self._match(disc_dir, stem)
            cup_path = self._match(cup_dir, stem)
            glaucoma = meta.get("glaucoma")
            self.samples.append(
                FundusSample(
                    image_id=stem,
                    image_path=img_path,
                    mask_path=disc_path,
                    laterality=meta.get("laterality"),
                    glaucoma_label=int(glaucoma) if glaucoma not in (None, "") else None,
                    cdr_vertical_gt=meta.get("cdr_vertical"),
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
        for ext in (".jpg", ".jpeg", ".png", ".bmp"):
            files.extend(img_dir.rglob(f"*{ext}"))
        files = [f for f in files if not self.is_hidden_or_resource(f)]
        return sorted(files, key=lambda p: p.stem)

    def _match(self, mask_dir: Path, stem: str) -> Path | None:
        if not mask_dir.exists():
            return None
        for ext in (".png", ".bmp", ".jpg"):
            p = mask_dir / f"{stem}{ext}"
            if p.exists():
                return p
        matches = [m for m in mask_dir.glob(f"{stem}*") if not self.is_hidden_or_resource(m)]
        return matches[0] if matches else None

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
