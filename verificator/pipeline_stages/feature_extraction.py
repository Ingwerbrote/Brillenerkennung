"""
Extraktion rotationsinvarianter Kanten- und Konturmerkmale aus einem binären Kantenbild.
"""

import numpy as np
from models import ExtractedFeatures
from parameters import FeatureExtractionParameters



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

    return