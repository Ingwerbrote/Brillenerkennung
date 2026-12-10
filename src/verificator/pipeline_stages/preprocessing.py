"""
Modulare vorverarbeitung und Grauwert-Optimierung fuer die Brillenerkennung.
Enthaelt Funktionen zur Rauschunterdrueckung udn Grauwertanpassung.
"""

from dataclasses import dataclass
import numpy as np
from typing import Optional
import cv2


from src.parameters import PreprocessingParameters


@dataclass
class PreprocessingDebugData:
    """
    Haellt Zwischenbilder der Vorverarbeitung für den Debug-View bereit.
    """
    resized_bgr: np.ndarray
    raw_gray: np.ndarray
    clahe_gray: np.ndarray
    filtered_gray: np.ndarray

def preprocess_crop(
        crop_bgr: np.ndarray,
        params: PreprocessingParameters,
        collect_debug: bool = True,
        ) -> tuple[np.ndarray, float, Optional[PreprocessingDebugData]]:
    """
    Fuehrt die Vorverarbeitung auf einem gegebenen BGR-Bildausschnitt durch.
    Dazu gehoeren Rauschunterdrueckung und Grauwertanpassung.

    Args:
        crop_bgr (np.ndarray): Der BGR-Bildausschnitt.
        params (PreprocessingParameters): Die Parameter fuer die Vorverarbeitung.

    Returns:
        Tuple[np.ndarray, float]: Das vorverarbeitete Grauwertbild und skalierungsfaktor.
    """

    original_height, original_width = crop_bgr.shape[:2]
    max_current_dimension = max(original_height, original_width)

    #1. proportionale Skalierung auf konstante Zielaufoesung
    if max_current_dimension != params.target_max_dim:
        scale_factor = params.target_max_dim / float(max_current_dimension)
        new_width = int(original_width * scale_factor)
        new_height = int(original_height * scale_factor)

        interpolated = cv2.INTER_AREA if scale_factor < 1.0 else cv2.INTER_CUBIC
        resized_bgr = cv2.resize(crop_bgr, (new_width, new_height), interpolation=interpolated)
    else:
        scale_factor = 1.0
        resized_bgr = crop_bgr

    #2. Umwandlung in Grauwertbild
    if resized_bgr.ndim == 3:
        raw_gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
    else:
        raw_gray = resized_bgr.copy()

    # Dynamische Anpassung der CLAHE-Kachelgroesse, falls ein Crop extrem schmal ist
    grid_x = max(1, min(params.clahe_tile_grid_size[0], raw_gray.shape[1] // 8))
    grid_y = max(1, min(params.clahe_tile_grid_size[1], raw_gray.shape[0] // 8))

    #3. Lokale Grauwertspreitzung mittels CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=params.clahe_clip_limit,
        tileGridSize=(grid_x,grid_y)
        )
    clahe_gray = clahe.apply(raw_gray)

    #4. Rauschunterdrueckung
    filtered_gray = cv2.bilateralFilter(
        src=clahe_gray,
        d=params.bilateral_diameter,
        sigmaColor=params.bilateral_sigma_color,
        sigmaSpace=params.bilateral_sigma_space
    )

    debug_data = None
    if collect_debug:
        debug_data = PreprocessingDebugData(
            resized_bgr= resized_bgr,
            raw_gray=raw_gray,
            clahe_gray=clahe_gray,
            filtered_gray=filtered_gray,
        )

    return filtered_gray, scale_factor, debug_data
