"""Composite confidence scoring."""

from __future__ import annotations

from omegaconf import DictConfig, OmegaConf

from ophnet.validation.anatomical import AnatomicalValidation


def compute_confidence_score(
    image_quality_score: float,
    onh_confidence: float,
    segmentation_confidence: float,
    anatomical: AnatomicalValidation,
    cfg: DictConfig | None = None,
) -> tuple[float, str]:
    """
    Weighted reliability score and final quality_flag.

    Returns:
        confidence_score: 0-1
        quality_flag: acceptable | review_needed | rejected
    """
    weights = {
        "image_quality": 0.15,
        "onh_detection": 0.20,
        "segmentation": 0.25,
        "anatomical": 0.40,
    }
    thresholds = {"acceptable": 0.7, "review": 0.45}

    if cfg is not None:
        w = OmegaConf.select(cfg, "validation.confidence_weights")
        if w:
            weights = OmegaConf.to_container(w, resolve=True)
        thresholds["acceptable"] = float(
            OmegaConf.select(cfg, "confidence.acceptable_threshold", default=0.7)
        )
        thresholds["review"] = float(
            OmegaConf.select(cfg, "confidence.review_threshold", default=0.45)
        )

    anatomical_score = anatomical.scores.get("anatomical_validity_score", 0.5)

    score = (
        weights.get("image_quality", 0.15) * image_quality_score
        + weights.get("onh_detection", 0.20) * onh_confidence
        + weights.get("segmentation", 0.25) * segmentation_confidence
        + weights.get("anatomical", 0.40) * anatomical_score
    )
    score = float(max(0.0, min(1.0, score)))

    if score >= thresholds["acceptable"] and anatomical.passed:
        flag = "acceptable"
    elif score >= thresholds["review"]:
        flag = "review_needed"
    else:
        flag = "rejected"

    # Anatomical failure caps flag
    if anatomical.quality_flag == "rejected":
        flag = "rejected"
    elif flag == "acceptable" and anatomical.quality_flag == "review_needed":
        flag = "review_needed"

    return score, flag
