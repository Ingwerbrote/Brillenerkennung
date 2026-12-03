"""
Adaptive Kantenerkennung nach dem Canny-Verfahren.
"""
import numpy as np
from parameters import EdgeDetectionParameters

def detect_edges_canny(gray_crop: np.ndarray, params: EdgeDetectionParameters) -> np.ndarray:
    """
    Führt die Canny-Kantenerkennung auf einem gegebenen Grauwert-Bildausschnitt durch.

    Args:
        gray_crop (np.ndarray): Kontrasoptimiertes und geglättetes Graustufenbild.
        params (EdgeDetectionParameters): Die Parameter für die Kantenerkennung.

    Returns:
        np.ndarray: Das binäre Kantenbild.
    """

    return 