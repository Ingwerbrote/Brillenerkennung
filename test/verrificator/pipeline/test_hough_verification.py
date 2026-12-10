import cv2
import numpy as np
import pytest

from src.models import ExtractedFeatures
from src.parameters import FeatureExtractionParameters, HoughVerificationParameters
from src.verificator.pipeline_stages.feature_extraction import extract_edge_features
from src.verificator.pipeline_stages.hough_verification import (
    verify_hough_features,
    verify_with_hough_transform,
)


def _draw_synthetic_glasses(shape=(200, 350)) -> np.ndarray:
    edge_map = np.zeros(shape, dtype=np.uint8)
    # Linkes & rechtes Glas
    cv2.ellipse(edge_map, (110, 100), (42, 26), 0.0, 0, 360, 255, 2)
    cv2.ellipse(edge_map, (240, 100), (42, 26), 0.0, 0, 360, 255, 2)
    # Nasensteg + Oberrahmen-Verbindung
    cv2.line(edge_map, (152, 92), (198, 92), 255, 2)
    # Seitliche Bügelansätze
    cv2.line(edge_map, (68, 92), (30, 82), 255, 2)
    cv2.line(edge_map, (282, 92), (320, 82), 255, 2)
    return edge_map


def test_verify_hough_features_accepts_plausible_glasses():
    edge_map = _draw_synthetic_glasses()
    features = extract_edge_features(edge_map, 1.0, FeatureExtractionParameters())
    params = HoughVerificationParameters()

    is_glasses, score, notes = verify_hough_features(edge_map, features, params)

    assert is_glasses is True
    assert score >= params.verrification_thereshold
    assert "Brille verifiziert" in notes


def test_verify_hough_features_rejects_mismatched_lens_sizes():
    edge_map = np.zeros((220, 350), dtype=np.uint8)
    cv2.ellipse(edge_map, (95, 110), (20, 15), 0.0, 0, 360, 255, 2)
    cv2.ellipse(edge_map, (235, 110), (65, 45), 0.0, 0, 360, 255, 2)
    features = extract_edge_features(edge_map, 1.0, FeatureExtractionParameters())

    is_glasses, score, notes = verify_hough_features(
        edge_map, features, HoughVerificationParameters()
    )

    assert is_glasses is False
    assert score < 0.65
    assert "Keine Brille" in notes


def test_verify_hough_features_rejects_mismatched_orientations():
    edge_map = np.zeros((220, 350), dtype=np.uint8)
    cv2.ellipse(edge_map, (110, 110), (45, 18), 0.0, 0, 360, 255, 2)
    cv2.ellipse(edge_map, (240, 110), (45, 18), 65.0, 0, 360, 255, 2)
    features = extract_edge_features(edge_map, 1.0, FeatureExtractionParameters())

    is_glasses, score, _ = verify_hough_features(
        edge_map, features, HoughVerificationParameters()
    )

    assert is_glasses is False
    assert score < 0.65


def test_verify_hough_features_rejects_concentric_rings():
    edge_map = np.zeros((220, 220), dtype=np.uint8)
    cv2.circle(edge_map, (110, 110), 30, 255, 2)
    cv2.circle(edge_map, (110, 110), 50, 255, 2)
    features = extract_edge_features(edge_map, 1.0, FeatureExtractionParameters())

    is_glasses, score, _ = verify_hough_features(
        edge_map, features, HoughVerificationParameters()
    )

    assert is_glasses is False
    assert score <= 0.55


def test_verify_hough_features_rejects_single_lens_and_empty_map():
    single_map = np.zeros((200, 300), dtype=np.uint8)
    cv2.ellipse(single_map, (150, 100), (40, 25), 0.0, 0, 360, 255, 2)
    single_features = extract_edge_features(single_map, 1.0, FeatureExtractionParameters())

    is_glasses, score, _ = verify_hough_features(
        single_map, single_features, HoughVerificationParameters()
    )
    assert is_glasses is False
    assert score <= 0.55

    empty_map = np.zeros((100, 100), dtype=np.uint8)
    empty_features = ExtractedFeatures()
    is_glasses_empty, score_empty, _ = verify_hough_features(
        empty_map, empty_features, HoughVerificationParameters()
    )
    assert is_glasses_empty is False
    assert score_empty == 0.0


def test_verify_hough_features_supports_generalized_hough_and_two_tuple_alias():
    edge_map = np.zeros((200, 350), dtype=np.uint8)
    # Gestrichelte / unterbrochene Kreise (keine geschlossenen Konturen -> HoughCircles)
    for angle_start in range(0, 360, 45):
        cv2.ellipse(edge_map, (110, 100), (32, 32), 0.0, angle_start, angle_start + 22, 255, 2)
        cv2.ellipse(edge_map, (240, 100), (32, 32), 0.0, angle_start, angle_start + 22, 255, 2)
    cv2.line(edge_map, (142, 95), (208, 95), 255, 2)

    params = HoughVerificationParameters()
    params.use_generalized_hough = True

    is_glasses, score, notes = verify_with_hough_transform(
        edge_map, ExtractedFeatures(), params
    )
    assert is_glasses is True
    assert score >= params.verrification_thereshold
    assert "HoughCircles" in notes

    # 2-Tupel-Ellipsen-Kompatibilität gemäß models.py-Annotation
    two_tuple_features = ExtractedFeatures(
        fitted_elipses=[((110.0, 100.0), (80.0, 50.0)), ((240.0, 100.0), (80.0, 50.0))]
    )
    params_default = HoughVerificationParameters()
    is_glasses_2t, score_2t, _ = verify_hough_features(
        _draw_synthetic_glasses(), two_tuple_features, params_default
    )
    assert is_glasses_2t is True
    assert score_2t >= params_default.verrification_thereshold


def test_verify_hough_features_recovers_bisected_or_occluded_second_lens():
    edge_map = np.zeros((200, 350), dtype=np.uint8)
    # Rechtes Glas intakt
    cv2.ellipse(edge_map, (240, 100), (42, 26), 0.0, 0, 360, 255, 2)
    # Linkes Glas durch einen eingeklappten Bügel zerschnitten (offene Bögen + Querlinie)
    cv2.ellipse(edge_map, (110, 100), (42, 26), 0.0, 20, 165, 255, 2)
    cv2.ellipse(edge_map, (110, 100), (42, 26), 0.0, 200, 345, 255, 2)
    cv2.line(edge_map, (62, 102), (158, 98), 255, 2)
    # Nasensteg
    cv2.line(edge_map, (152, 92), (198, 92), 255, 2)

    # Nur das intakte rechte Glas als komplette Kontur vorhanden
    features = ExtractedFeatures(
        fitted_elipses=[((240.0, 100.0), (84.0, 52.0), 0.0)]
    )
    params = HoughVerificationParameters()
    is_glasses, score, notes = verify_hough_features(edge_map, features, params)

    assert is_glasses is True
    assert score >= params.verrification_thereshold
    assert "Symmetrie-Rekonstruktion" in notes


def test_verify_hough_features_rejects_dense_clutter_negative():
    rng = np.random.default_rng(42)
    edge_map = (rng.random((200, 350)) > 0.72).astype(np.uint8) * 255
    cv2.ellipse(edge_map, (240, 100), (40, 25), 0.0, 0, 360, 255, 2)
    features = ExtractedFeatures(
        fitted_elipses=[((240.0, 100.0), (80.0, 50.0), 0.0)]
    )

    is_glasses, score, _ = verify_hough_features(
        edge_map, features, HoughVerificationParameters()
    )
    assert is_glasses is False
    assert score < 0.65


def test_verify_hough_features_invalid_inputs_raise():
    params = HoughVerificationParameters()
    with pytest.raises(ValueError):
        verify_hough_features(np.array([], dtype=np.uint8), ExtractedFeatures(), params)
    with pytest.raises(ValueError):
        verify_hough_features(np.zeros((20, 20), dtype=np.uint8), None, params)


def test_verify_hough_features_rejects_high_aspect_ratio_and_out_of_bounds_bars():
    # Zwei schmale waagerechte Balken senkrecht übereinander (analog DSCF047rer7)
    edge_map = np.zeros((240, 350), dtype=np.uint8)
    cv2.rectangle(edge_map, (20, 30), (330, 50), 255, 2)
    cv2.rectangle(edge_map, (70, 170), (280, 210), 255, 2)
    features = ExtractedFeatures(
        fitted_elipses=[
            ((175.0, 40.0), (20.0, 310.0), 90.0),   # aspect = 15.5
            ((175.0, 190.0), (40.0, 210.0), 90.0),  # aspect = 5.25
        ]
    )

    is_glasses, score, _ = verify_hough_features(
        edge_map, features, HoughVerificationParameters()
    )
    assert is_glasses is False
    assert score < 0.65

    # Aus dem Bild ragende Randkontur ohne ausreichenden Support (analog DSCF03443453515)
    oob_map = np.zeros((180, 350), dtype=np.uint8)
    cv2.ellipse(oob_map, (280, 10), (40, 20), 0.0, 0, 360, 255, 2)
    cv2.ellipse(oob_map, (220, 95), (65, 12), 15.0, 0, 360, 255, 2)
    oob_features = ExtractedFeatures(
        fitted_elipses=[
            ((280.0, 10.0), (40.0, 80.0), 90.0),
            ((220.0, 95.0), (24.0, 130.0), 105.0),
        ]
    )
    is_glasses_oob, score_oob, _ = verify_hough_features(
        oob_map, oob_features, HoughVerificationParameters()
    )
    assert is_glasses_oob is False
    assert score_oob < 0.65


def test_verify_hough_features_recovers_rotated_and_perspective_glasses():
    # Hochkant ~90° gedrehte Brille mit zerteiltem oberem Glas
    vert_map = np.zeros((350, 260), dtype=np.uint8)
    cv2.ellipse(vert_map, (130, 240), (35, 50), 0.0, 0, 360, 255, 2)  # unteres intaktes Glas
    cv2.ellipse(vert_map, (130, 95), (35, 50), 0.0, 20, 160, 255, 2)   # oberes zerschnittenes Glas
    cv2.ellipse(vert_map, (130, 95), (35, 50), 0.0, 200, 340, 255, 2)
    cv2.line(vert_map, (85, 95), (175, 95), 255, 2)
    cv2.line(vert_map, (130, 145), (130, 190), 255, 2)  # Steg vertikal

    vert_features = ExtractedFeatures(
        fitted_elipses=[((130.0, 240.0), (70.0, 100.0), 0.0)]
    )
    params = HoughVerificationParameters()
    is_glasses_v, score_v, notes_v = verify_hough_features(vert_map, vert_features, params)
    assert is_glasses_v is True
    assert score_v >= params.verrification_thereshold
    assert "Symmetrie-Rekonstruktion" in notes_v

    # Diagonal ~36° gedrehte & perspektivisch leicht skalierte Brille
    diag_map = np.zeros((240, 350), dtype=np.uint8)
    cv2.ellipse(diag_map, (100, 65), (42, 24), 35.0, 0, 360, 255, 2)
    # Zweitglas ~36° diagonal versetzt und 1.15x perspektivisch vergrößert
    cv2.ellipse(diag_map, (220, 152), (48, 28), 35.0, 20, 160, 255, 2)
    cv2.ellipse(diag_map, (220, 152), (48, 28), 35.0, 200, 340, 255, 2)
    cv2.line(diag_map, (134, 90), (181, 124), 255, 2)  # diagonaler Steg

    diag_features = ExtractedFeatures(
        fitted_elipses=[((100.0, 65.0), (48.0, 84.0), 125.0)]
    )
    is_glasses_d, score_d, notes_d = verify_hough_features(diag_map, diag_features, params)
    assert is_glasses_d is True
    assert score_d >= params.verrification_thereshold
    assert "Symmetrie-Rekonstruktion" in notes_d
