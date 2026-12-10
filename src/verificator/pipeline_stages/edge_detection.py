"""
Adaptive Kantenerkennung nach dem Canny-Verfahren.
"""

from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np

from src.parameters import EdgeDetectionParameters


@dataclass
class EdgeDebugData:
    """Hält Zwischenbilder und Schwellwerte der Kantendetektion für Debug-Zwecke bereit."""
    lower_threshold: int
    upper_threshold: int
    raw_edges: np.ndarray
    closed_edges: np.ndarray


def detect_edges_canny(gray_crop: np.ndarray, params: EdgeDetectionParameters) -> np.ndarray:
    """
    Führt die Canny-Kantenerkennung auf einem gegebenen Grauwert-Bildausschnitt durch.

    Args:
        gray_crop (np.ndarray): Kontrastoptimiertes und geglättetes Graustufenbild.
        params (EdgeDetectionParameters): Die Parameter für die Kantenerkennung.

    Returns:
        np.ndarray: Das binäre Kantenbild.
    """
    if gray_crop is None or gray_crop.size == 0:
        raise ValueError("gray_crop darf nicht leer sein.")
    if params is None:
        raise ValueError("params darf nicht None sein.")

    # Graubild in uint8 konvertieren
    if gray_crop.ndim == 3:
        gray_crop = cv2.cvtColor(gray_crop, cv2.COLOR_BGR2GRAY)

    if gray_crop.dtype != np.uint8:
        gray_uint8 = cv2.normalize(
            gray_crop,
            None,
            0,
            255,
            cv2.NORM_MINMAX,
            cv2.CV_8U,
        )
    else:
        gray_uint8 = gray_crop

    explicit_low: Optional[int] = getattr(params, "low_threshold", getattr(params, "canny_low_threshold", None))
    explicit_high: Optional[int] = getattr(params, "high_threshold", getattr(params, "canny_high_threshold", None))

    if explicit_low is not None and explicit_high is not None:
        low_threshold = int(explicit_low)
        high_threshold = int(explicit_high)
    else:
        sigma = float(getattr(params, "canny_sigma", 0.33))
        min_lower = int(getattr(params, "min_lower_threshold", 15))
        median = float(np.median(gray_uint8))
        low_threshold = int(max(min_lower, (1.0 - sigma) * median))
        high_threshold = int(min(255, (1.0 + sigma) * median))
        if high_threshold <= low_threshold:
            high_threshold = min(255, low_threshold + 1)

    aperture_size = int(getattr(params, "aperture_size", 3))
    l2_gradient = bool(getattr(params, "l2_gradient", True))

    edges = cv2.Canny(
        gray_uint8,
        threshold1=low_threshold,
        threshold2=high_threshold,
        apertureSize=aperture_size,
        L2gradient=l2_gradient,
    )

    if getattr(params, "use_morph_closing", False):
        kx, ky = getattr(params, "morph_kernal_size", (3, 3))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (max(1, int(kx)), max(1, int(ky))),
        )
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    return edges