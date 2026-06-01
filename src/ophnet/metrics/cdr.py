"""Cup-to-disc ratio calculation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ophnet.metrics.ellipse import EllipseFit, fit_ellipse_to_mask


@dataclass
class CDRResult:
    cdr_vertical: float | None
    cdr_horizontal: float | None
    disc_ellipse: EllipseFit | None
    cup_ellipse: EllipseFit | None
    method: str


def compute_cdr(
    disc_mask: np.ndarray,
    cup_mask: np.ndarray,
    cdr_min: float = 0.0,
    cdr_max: float = 1.0,
) -> CDRResult:
    """
    CDR from fitted ellipses: ratio of corresponding axis lengths.

    Vertical CDR: minor/major axis aligned with vertical (uses axis pair by angle).
    """
    disc_el = fit_ellipse_to_mask(disc_mask)
    cup_el = fit_ellipse_to_mask(cup_mask)

    if disc_el is None or cup_el is None:
        return CDRResult(None, None, disc_el, cup_el, "ellipse_failed")

    d_axes = sorted(disc_el.axes, reverse=True)
    c_axes = sorted(cup_el.axes, reverse=True)

    # Horizontal = larger diameter, vertical = smaller (typical fundus orientation)
    cdr_h = c_axes[0] / (d_axes[0] + 1e-6)
    cdr_v = c_axes[1] / (d_axes[1] + 1e-6)

    cdr_h = float(np.clip(cdr_h, cdr_min, cdr_max))
    cdr_v = float(np.clip(cdr_v, cdr_min, cdr_max))

    return CDRResult(
        cdr_vertical=cdr_v,
        cdr_horizontal=cdr_h,
        disc_ellipse=disc_el,
        cup_ellipse=cup_el,
        method="ellipse",
    )
