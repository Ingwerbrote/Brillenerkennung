import cv2
import numpy as np

from src.models import ImageCrop, VerificationResult
from src.parameters import VerificationParameters
from src.verificator.canny_overlay import overlay_canny_edges_on_original
from src.verificator.verificator import Verificator


def _create_synthetic_glasses_bgr(width: int = 700, height: int = 400) -> np.ndarray:
    img = np.full((height, width, 3), 235, dtype=np.uint8)
    cv2.ellipse(img, (220, 200), (85, 52), 0.0, 0, 360, (25, 25, 25), 8)
    cv2.ellipse(img, (480, 200), (85, 52), 0.0, 0, 360, (25, 25, 25), 8)
    cv2.line(img, (305, 185), (395, 185), (25, 25, 25), 8)
    cv2.line(img, (135, 185), (60, 165), (25, 25, 25), 7)
    cv2.line(img, (565, 185), (640, 165), (25, 25, 25), 7)
    return img


def test_verificator_returns_canny_edge_map_only_when_positive():
    params = VerificationParameters()
    verificator = Verificator(params)

    pos_bgr = _create_synthetic_glasses_bgr()
    pos_crop = ImageCrop(delta_x=0, delta_y=0, width=pos_bgr.shape[1], height=pos_bgr.shape[0])
    pos_res = verificator.verify_crop(pos_bgr, pos_crop)

    assert pos_res.is_glasses is True
    assert pos_res.canny_edge_map is not None
    assert pos_res.canny_edge_map.ndim == 2
    assert np.count_nonzero(pos_res.canny_edge_map) > 0

    neg_bgr = np.full((400, 700, 3), 180, dtype=np.uint8)
    neg_crop = ImageCrop(delta_x=0, delta_y=0, width=700, height=400)
    neg_res = verificator.verify_crop(neg_bgr, neg_crop)

    assert neg_res.is_glasses is False
    assert neg_res.canny_edge_map is None


def test_overlay_canny_edges_on_original_rescales_and_highlights_positive_only():
    orig = np.full((600, 900, 3), 40, dtype=np.uint8)
    small_edge_map = np.zeros((150, 200), dtype=np.uint8)
    cv2.ellipse(small_edge_map, (100, 75), (40, 25), 0.0, 0, 360, 255, 1)

    pos_result = VerificationResult(
        crop_info=ImageCrop(delta_x=100, delta_y=80, width=600, height=450),
        is_glasses=True,
        confidence_score=0.90,
        canny_edge_map=small_edge_map,
    )
    neg_result = VerificationResult(
        crop_info=ImageCrop(delta_x=0, delta_y=0, width=200, height=200),
        is_glasses=False,
        confidence_score=0.10,
        canny_edge_map=np.full((50, 50), 255, dtype=np.uint8),
    )

    color = (0, 255, 0)
    overlaid = overlay_canny_edges_on_original(orig, [pos_result, neg_result], edge_color_bgr=color)

    assert overlaid.shape == orig.shape
    # Negative ROI blieb unverändert
    assert np.all(overlaid[0:50, 0:50] == 40)
    # Positiver ROI enthält zurückskalierte knallige Kantenpixel
    roi_matches = np.all(overlaid[80:530, 100:700] == color, axis=2)
    assert np.count_nonzero(roi_matches) > np.count_nonzero(small_edge_map)
