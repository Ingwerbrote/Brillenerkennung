"""
Extraktion rotationsinvarianter Kanten- und Konturmerkmale aus einem binären Kantenbild.
"""

from typing import List, Optional, Tuple
import cv2
import numpy as np

from src.models import ExtractedFeatures
from src.parameters import FeatureExtractionParameters

EllipseTuple = Tuple[Tuple[float, float], Tuple[float, float], float]


def _prepare_binary_edge_map(edge_map: np.ndarray) -> np.ndarray:
    """Validiert das Kantenbild und normalisiert es auf ein binäres 8-Bit-Graubild."""
    if edge_map is None or edge_map.size == 0:
        raise ValueError("edge_map darf nicht leer sein.")

    if edge_map.ndim == 3:
        gray = cv2.cvtColor(edge_map, cv2.COLOR_BGR2GRAY)
    elif edge_map.ndim == 2:
        gray = edge_map
    else:
        raise ValueError(f"edge_map muss 2D oder 3D sein, erhalten: {edge_map.ndim}D.")

    return np.where(gray > 0, 255, 0).astype(np.uint8)


def _extract_single_contour_features(
        contour: np.ndarray,
    ) -> Optional[Tuple[EllipseTuple, np.ndarray]]:
    """Berechnet Ellipse und Hu-Momente für eine einzelne gültige Kontur."""
    moments = cv2.moments(contour)
    if moments["m00"] <= 0.0:
        return None

    try:
        (cx, cy), (width, height), angle = cv2.fitEllipse(contour)
    except cv2.error:
        return None

    if not np.isfinite([cx, cy, width, height, angle]).all() or width <= 0.0 or height <= 0.0:
        return None

    hu_moments = cv2.HuMoments(moments).flatten()
    ellipse: EllipseTuple = ((float(cx), float(cy)), (float(width), float(height)), float(angle))
    return ellipse, hu_moments


def extract_edge_features(
        edge_map: np.ndarray,
        scale_factor: float,
        params: FeatureExtractionParameters
    ) -> ExtractedFeatures:
    """
    Extrahiert Konturen, Ellipsen und Hu-Momente aus einem binären Kantenbild.

    Args:
        edge_map (np.ndarray): Das binäre Kantenbild.
        scale_factor (float): Der Skalierungsfaktor, der bei der Vorverarbeitung verwendet wurde.
        params (FeatureExtractionParameters): Die Parameter für die Merkmalserkennung.

    Returns:
        ExtractedFeatures: Ein Container mit den extrahierten Konturen, Elipsen und Momenten.
    """
    if scale_factor <= 0.0:
        raise ValueError("scale_factor muss größer als 0 sein.")
    if params is None:
        raise ValueError("params darf nicht None sein.")

    binary_edges = _prepare_binary_edge_map(edge_map)
    contours, _ = cv2.findContours(binary_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    image_area = float(binary_edges.shape[0] * binary_edges.shape[1])
    min_area = params.min_contour_area_ratio * image_area
    max_area = params.max_contour_area_ratio * image_area
    # cv2.fitEllipse benötigt mindestens 5 Punkte
    min_points = max(5, params.min_contour_points)

    filtered_with_area: List[Tuple[float, np.ndarray]] = []
    for contour in contours:
        if len(contour) < min_points:
            continue
        area = float(cv2.contourArea(contour))
        if area <= 0.0 or area < min_area or area > max_area:
            continue
        filtered_with_area.append((area, contour))

    filtered_with_area.sort(key=lambda item: item[0], reverse=True)

    valid_contours: List[np.ndarray] = []
    fitted_ellipses: List[EllipseTuple] = []
    hu_moments_list: List[np.ndarray] = []

    for _, contour in filtered_with_area:
        extracted = _extract_single_contour_features(contour)
        if extracted is None:
            continue
        ellipse, hu_moments = extracted
        valid_contours.append(contour)
        fitted_ellipses.append(ellipse)
        hu_moments_list.append(hu_moments)

    return ExtractedFeatures(
        contours=valid_contours,
        fitted_elipses=fitted_ellipses,
        hu_moments=hu_moments_list,
        scale_factor=float(scale_factor),
    )