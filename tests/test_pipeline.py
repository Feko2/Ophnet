"""Tests for validation and confidence."""

import numpy as np

from ophnet.metrics.cdr import compute_cdr
from ophnet.validation.anatomical import validate_anatomy
from ophnet.validation.confidence import compute_confidence_score


def _masks():
    size = 128
    yy, xx = np.ogrid[:size, :size]
    cy, cx = size // 2, size // 2
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= 50**2
    cup = (xx - cx) ** 2 + (yy - cy) ** 2 <= 25**2
    return disc, cup


def test_anatomical_validation_passes():
    disc, cup = _masks()
    cdr = compute_cdr(disc, cup)
    result = validate_anatomy(disc, cup, cdr, cfg=None)
    assert result.passed
    assert result.quality_flag == "acceptable"


def test_confidence_score_range():
    disc, cup = _masks()
    cdr = compute_cdr(disc, cup)
    anatomical = validate_anatomy(disc, cup, cdr, cfg=None)
    score, flag = compute_confidence_score(
        image_quality_score=0.8,
        onh_confidence=0.7,
        segmentation_confidence=0.75,
        anatomical=anatomical,
        cfg=None,
    )
    assert 0 <= score <= 1
    assert flag in {"acceptable", "review_needed", "rejected"}
