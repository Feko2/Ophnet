"""Tests for dataset encoding."""

import numpy as np

from ophnet.datasets.base import BaseFundusDataset, MaskLabels


def test_encode_multiclass_mask():
    disc = np.zeros((64, 64), dtype=np.uint8)
    cup = np.zeros((64, 64), dtype=np.uint8)
    disc[20:50, 20:50] = 255
    cup[28:42, 28:42] = 255
    label = BaseFundusDataset.encode_multiclass_mask(disc, cup)
    assert (label == int(MaskLabels.OPTIC_DISC)).sum() > 0
    assert (label == int(MaskLabels.OPTIC_CUP)).sum() > 0
    # Cup overwrites disc in cup region
    assert np.all(label[cup > 0] == int(MaskLabels.OPTIC_CUP))
