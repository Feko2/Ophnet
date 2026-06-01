"""Anatomical plausibility checks."""

from __future__ import annotations

from dataclasses import dataclass, field

from omegaconf import DictConfig

from ophnet.metrics.cdr import CDRResult
from ophnet.metrics.geometry import compute_geometry_metrics


@dataclass
class AnatomicalValidation:
    passed: bool
    quality_flag: str
    warnings: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)


def validate_anatomy(
    disc_mask,
    cup_mask,
    cdr: CDRResult,
    cfg: DictConfig | None = None,
) -> AnatomicalValidation:
    warnings: list[str] = []
    scores: dict[str, float] = {}

    metrics_cfg = {}
    val_cfg = {}
    if cfg is not None:
        from omegaconf import OmegaConf

        metrics_cfg = OmegaConf.to_container(OmegaConf.select(cfg, "metrics") or {}, resolve=True)
        val_cfg = OmegaConf.to_container(OmegaConf.select(cfg, "validation") or {}, resolve=True)

    cdr_min = float(metrics_cfg.get("cdr_min", 0.1))
    cdr_max = float(metrics_cfg.get("cdr_max", 0.95))
    containment_min = float(val_cfg.get("containment_min", 0.85))
    area_ratio_max = float(val_cfg.get("cup_disc_area_ratio_max", 0.9))
    min_disc = float(metrics_cfg.get("min_disc_area", 500))
    min_cup = float(metrics_cfg.get("min_cup_area", 50))

    geom = compute_geometry_metrics(disc_mask, cup_mask)
    scores.update(geom)

    passed = True

    if geom["disc_area"] < min_disc:
        warnings.append("Disc mask area below minimum")
        passed = False

    if geom["cup_area"] < min_cup:
        warnings.append("Cup mask area below minimum")
        passed = False

    if geom["containment_ratio"] < containment_min:
        warnings.append("Cup not sufficiently contained within disc")
        passed = False

    if geom["cup_disc_area_ratio"] > area_ratio_max:
        warnings.append("Cup area unusually large relative to disc")
        passed = False

    if cdr.cdr_vertical is None or cdr.cdr_horizontal is None:
        warnings.append("CDR calculation failed")
        passed = False
    else:
        for name, val in [("vertical", cdr.cdr_vertical), ("horizontal", cdr.cdr_horizontal)]:
            if val < cdr_min:
                warnings.append(f"CDR {name} below plausible range ({val:.2f})")
                passed = False
            if val > cdr_max:
                warnings.append(f"CDR {name} above plausible range ({val:.2f})")
                passed = False

    anatomical_score = 1.0
    if warnings:
        anatomical_score = max(0.0, 1.0 - 0.2 * len(warnings))
    scores["anatomical_validity_score"] = anatomical_score

    if passed:
        quality_flag = "acceptable"
    elif anatomical_score > 0.5:
        quality_flag = "review_needed"
    else:
        quality_flag = "rejected"

    return AnatomicalValidation(
        passed=passed,
        quality_flag=quality_flag,
        warnings=warnings,
        scores=scores,
    )
