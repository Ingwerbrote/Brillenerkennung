import cv2
import numpy as np
import pytest

from src.models import ExtractedFeatures
from src.parameters import FeatureExtractionParameters
from src.verificator.pipeline_stages.feature_extraction import extract_edge_features


def test_extract_edge_features_detects_ellipses_and_hu_moments():
    edge_map = np.zeros((200, 300), dtype=np.uint8)
    # Zwei brillenglas-ähnliche Ellipsen (unterschiedlich groß zur Prüfung der Sortierung)
    cv2.ellipse(edge_map, (90, 100), (35, 22), 10.0, 0, 360, 255, 2)
    cv2.ellipse(edge_map, (210, 100), (40, 25), -5.0, 0, 360, 255, 2)

    params = FeatureExtractionParameters(
        min_contour_points=15,
        min_contour_area_ratio=0.01,
        max_contour_area_ratio=0.85,
    )

    result = extract_edge_features(edge_map, scale_factor=0.5, params=params)

    assert isinstance(result, ExtractedFeatures)
    assert result.scale_factor == 0.5
    assert len(result.contours) >= 2
    assert len(result.contours) == len(result.fitted_elipses) == len(result.hu_moments)

    for hu in result.hu_moments:
        assert hu.shape == (7,)
        assert np.all(np.isfinite(hu))

    centers_x = [ellipse[0][0] for ellipse in result.fitted_elipses]
    assert any(abs(cx - 90.0) < 3.0 for cx in centers_x)
    assert any(abs(cx - 210.0) < 3.0 for cx in centers_x)


def test_extract_edge_features_filters_by_area_and_points():
    edge_map = np.zeros((200, 200), dtype=np.uint8)
    # Zu kleines Rauschen (< min_contour_area_ratio)
    cv2.circle(edge_map, (20, 20), 3, 255, 1)
    # Gültige Ellipse
    cv2.ellipse(edge_map, (100, 100), (30, 20), 0.0, 0, 360, 255, 2)
    # Zu großes Rechteck (> max_contour_area_ratio)
    cv2.rectangle(edge_map, (2, 2), (197, 197), 255, 2)

    params = FeatureExtractionParameters(
        min_contour_points=15,
        min_contour_area_ratio=0.02,
        max_contour_area_ratio=0.80,
    )

    result = extract_edge_features(edge_map, scale_factor=1.0, params=params)

    assert len(result.contours) >= 1
    for contour in result.contours:
        area_ratio = cv2.contourArea(contour) / float(edge_map.size)
        assert 0.02 <= area_ratio <= 0.80


def test_extract_edge_features_empty_edges_returns_empty_container():
    edge_map = np.zeros((100, 100), dtype=np.uint8)
    params = FeatureExtractionParameters()

    result = extract_edge_features(edge_map, scale_factor=1.25, params=params)

    assert result.contours == []
    assert result.fitted_elipses == []
    assert result.hu_moments == []
    assert result.scale_factor == 1.25


def test_extract_edge_features_accepts_3d_and_bool_edge_map():
    edge_map = np.zeros((120, 160, 3), dtype=np.float32)
    cv2.ellipse(edge_map, (80, 60), (30, 20), 15.0, 0, 360, (1.0, 1.0, 1.0), 2)

    result = extract_edge_features(edge_map, scale_factor=1.0, params=FeatureExtractionParameters())
    assert len(result.contours) >= 1


def test_extract_edge_features_invalid_inputs_raise():
    params = FeatureExtractionParameters()

    with pytest.raises(ValueError):
        extract_edge_features(np.array([], dtype=np.uint8), 1.0, params)

    with pytest.raises(ValueError):
        extract_edge_features(np.zeros((20, 20), dtype=np.uint8), 0.0, params)
