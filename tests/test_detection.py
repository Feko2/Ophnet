"""Tests for ONH detection."""

import numpy as np

from ophnet.detection.onh_detector import ONHDetector


def test_onh_detect_bright_blob():
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    # Bright disc-like region off-center
    cv2 = __import__("cv2")
    cv2.circle(img, (320, 256), 60, (200, 200, 180), -1)
    det = ONHDetector().detect(img)
    assert det is not None
    assert det.confidence > 0
