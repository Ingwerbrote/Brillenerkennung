"""
Modulare vorverarbeitung und Grauwert-Optimierung für die Brillenerkennung.
Enthält Funktionen zur Rauschunterdrückung udn Grauwertanpassung.
"""

import numpy as np
from parameters import PreprocessingParameters

def preprocess_crop(crop_bgr: np.ndarray, params: PreprocessingParameters) -> tuple[np.ndarray, float]:
    """
    Führt die Vorverarbeitung auf einem gegebenen BGR-Bildausschnitt durch.
    Dazu gehören Rauschunterdrückung und Grauwertanpassung.

    Args:
        crop_bgr (np.ndarray): Der BGR-Bildausschnitt.
        params (PreprocessingParameters): Die Parameter für die Vorverarbeitung.

    Returns:
        Tuple[np.ndarray, float]: Das vorverarbeitete Grauwertbild und skalierungsfaktor.
    """


    return 