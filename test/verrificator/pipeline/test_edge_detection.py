import cv2
import numpy as np
import pytest

from src.parameters import EdgeDetectionParameters
from src.verificator.pipeline_stages.edge_detection import detect_edges_canny


def test_detect_edges_canny_uses_adaptive_thresholds_and_morph_closing():
    gray = np.full((120, 160), 140, dtype=np.uint8)
    cv2.ellipse(gray, (80, 60), (40, 25), 0.0, 0, 360, 40, 3)

    params = EdgeDetectionParameters(
        canny_sigma=0.33,
        min_lower_threshold=15,
        aperture_size=3,
        l2_gradient=True,
        use_morph_closing=True,
        morph_kernal_size=(3, 3),
    )

    edges = detect_edges_canny(gray, params)

    assert edges.shape == gray.shape
    assert edges.dtype == np.uint8
    assert np.count_nonzero(edges) > 50


def test_detect_edges_canny_invalid_inputs_raise():
    params = EdgeDetectionParameters()
    with pytest.raises(ValueError):
        detect_edges_canny(np.array([], dtype=np.uint8), params)
    with pytest.raises(ValueError):
        detect_edges_canny(np.zeros((20, 20), dtype=np.uint8), None)
