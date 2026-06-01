"""Mask postprocessing and cleanup."""

from __future__ import annotations

import cv2
import numpy as np

from ophnet.datasets.base import MaskLabels


def postprocess_masks(
    label_map: np.ndarray,
    probs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Clean disc/cup masks: largest component, morphology, enforce cup subset of disc.

    The label map encodes {0 bg, 1 rim, 2 cup}, so the full optic disc region is
    the union of the rim and cup classes.
    """
    disc = ((label_map == int(MaskLabels.OPTIC_DISC)) | (label_map == int(MaskLabels.OPTIC_CUP))).astype(np.uint8)
    cup = (label_map == int(MaskLabels.OPTIC_CUP)).astype(np.uint8)

    disc = _largest_component(disc)
    cup = _largest_component(cup)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    disc = cv2.morphologyEx(disc, cv2.MORPH_CLOSE, kernel)
    cup = cv2.morphologyEx(cup, cv2.MORPH_CLOSE, kernel)

    # Cup must be inside disc
    cup = cup & disc

    label_map = np.zeros_like(label_map, dtype=np.int64)
    label_map[disc > 0] = int(MaskLabels.OPTIC_DISC)
    label_map[cup > 0] = int(MaskLabels.OPTIC_CUP)

    return disc.astype(bool), cup.astype(bool), label_map


def _largest_component(mask: np.ndarray) -> np.ndarray:
    if mask.sum() == 0:
        return mask
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return mask
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == largest).astype(np.uint8)
