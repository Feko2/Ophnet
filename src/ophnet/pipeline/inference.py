"""End-to-end inference pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from omegaconf import DictConfig

from ophnet.config import get_device, load_config, resolve_path
from ophnet.detection.laterality import detect_laterality
from ophnet.detection.onh_detector import ONHDetector
from ophnet.metrics.cdr import compute_cdr
from ophnet.metrics.geometry import compute_geometry_metrics
from ophnet.preprocessing.quality import assess_image_quality
from ophnet.reporting.json_report import AnalysisReport, build_report, save_report
from ophnet.reporting.overlay import generate_overlay, save_overlay
from ophnet.segmentation.unet import UNetSegmenter
from ophnet.validation.anatomical import validate_anatomy
from ophnet.validation.confidence import compute_confidence_score


@dataclass
class PipelineResult:
    report: AnalysisReport
    overlay_rgb: np.ndarray
    disc_mask: np.ndarray
    cup_mask: np.ndarray


class OphNetPipeline:
    def __init__(self, cfg: DictConfig | None = None) -> None:
        self.cfg = cfg or load_config()
        device = get_device(self.cfg)

        det_cfg = self.cfg.detection
        self.onh_detector = ONHDetector(
            min_radius=int(det_cfg.min_onh_radius),
            max_radius=int(det_cfg.max_onh_radius),
            search_scale=float(det_cfg.search_scale),
        )

        seg_cfg = self.cfg.segmentation
        self.segmenter = UNetSegmenter(
            encoder=str(seg_cfg.encoder),
            encoder_weights=str(seg_cfg.encoder_weights) if seg_cfg.encoder_weights else None,
            classes=int(seg_cfg.classes),
            device=device,
            image_size=int(self.cfg.preprocessing.image_size),
        )

        ckpt_path = Path(str(self.cfg.inference.checkpoint))
        if ckpt_path.is_absolute():
            ckpt = ckpt_path
        else:
            ckpt = resolve_path(self.cfg, "paths.checkpoints_dir") / ckpt_path.name
            if not ckpt.exists():
                from ophnet.config import PROJECT_ROOT

                ckpt = PROJECT_ROOT / ckpt_path
        self.segmenter.load_weights(str(ckpt))

        self.crop_size = int(self.cfg.preprocessing.onh_crop_size)
        self.use_onh_crop = True

    def run(self, image_path: str | Path, output_dir: str | Path | None = None) -> PipelineResult:
        path = Path(image_path)
        image_id = path.stem
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        image_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        quality = assess_image_quality(image_rgb)
        onh = self.onh_detector.detect(image_rgb)
        onh_detected = onh is not None
        onh_conf = onh.confidence if onh else 0.0

        seg_input = image_rgb
        if onh and self.use_onh_crop:
            seg_input, _ = self.onh_detector.crop_onh(image_rgb, onh, self.crop_size)

        seg = self.segmenter.predict(seg_input)

        # Resize masks back to full image if cropped
        if seg_input.shape[:2] != image_rgb.shape[:2]:
            disc_mask = cv2.resize(
                seg.disc_mask.astype(np.uint8),
                (image_rgb.shape[1], image_rgb.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            cup_mask = cv2.resize(
                seg.cup_mask.astype(np.uint8),
                (image_rgb.shape[1], image_rgb.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        else:
            disc_mask, cup_mask = seg.disc_mask, seg.cup_mask

        cdr = compute_cdr(
            disc_mask,
            cup_mask,
            cdr_min=float(self.cfg.metrics.cdr_min),
            cdr_max=float(self.cfg.metrics.cdr_max),
        )
        geom = compute_geometry_metrics(disc_mask, cup_mask)
        anatomical = validate_anatomy(disc_mask, cup_mask, cdr, self.cfg)

        confidence, quality_flag = compute_confidence_score(
            image_quality_score=quality["quality_score"],
            onh_confidence=onh_conf,
            segmentation_confidence=seg.confidence,
            anatomical=anatomical,
            cfg=self.cfg,
        )

        all_warnings = list(anatomical.warnings)
        if quality["quality_score"] < 0.4:
            all_warnings.append("Low image quality")

        laterality, _ = detect_laterality(
            image_rgb,
            onh_center_x=onh.center_x if onh else None,
            image_id=image_id,
        )

        report = build_report(
            image_id=image_id,
            laterality=laterality,
            onh_detected=onh_detected,
            cdr_vertical=cdr.cdr_vertical,
            cdr_horizontal=cdr.cdr_horizontal,
            containment_ratio=geom["containment_ratio"],
            cup_disc_area_ratio=geom["cup_disc_area_ratio"],
            confidence_score=confidence,
            quality_flag=quality_flag,
            image_quality_score=quality["quality_score"],
            onh_confidence=onh_conf,
            segmentation_confidence=seg.confidence,
            warnings=all_warnings,
            extra={"image_path": str(path), "cdr_method": cdr.method},
        )

        onh_center = (onh.center_x, onh.center_y) if onh else None
        overlay = generate_overlay(image_rgb, disc_mask, cup_mask, cdr, onh_center)

        if output_dir:
            out = Path(output_dir)
            save_report(report, out / f"{image_id}_report.json")
            save_overlay(overlay, out / f"{image_id}_overlay.png")

        return PipelineResult(
            report=report,
            overlay_rgb=overlay,
            disc_mask=disc_mask,
            cup_mask=cup_mask,
        )
