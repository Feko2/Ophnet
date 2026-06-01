"""Tests for CDR and geometry metrics."""

import numpy as np

from ophnet.metrics.cdr import compute_cdr
from ophnet.metrics.geometry import compute_geometry_metrics


def _synthetic_disc_cup(size=256, disc_r=80, cup_r=40):
    yy, xx = np.ogrid[:size, :size]
    cy, cx = size // 2, size // 2
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= disc_r**2
    cup = (xx - cx) ** 2 + (yy - cy) ** 2 <= cup_r**2
    return disc, cup


def test_geometry_containment():
    disc, cup = _synthetic_disc_cup()
    m = compute_geometry_metrics(disc, cup)
    assert m["containment_ratio"] > 0.95
    assert m["cup_disc_area_ratio"] < 0.5


def test_cdr_synthetic_ellipse():
    disc, cup = _synthetic_disc_cup(cup_r=35)
    cdr = compute_cdr(disc, cup)
    assert cdr.cdr_vertical is not None
    assert 0.3 < cdr.cdr_vertical < 0.6
    assert cdr.cdr_horizontal is not None
