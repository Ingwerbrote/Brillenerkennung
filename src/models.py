"""
Definiert alle Datensrtukturen für den Datenaustausch zwischen image_copper, Orchestrator, Verificator und den einzelnen Pipeline-Stufen)
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np

@dataclass(frozen=True)
class ImageCrop:
    """
    Repräsentiertden Begrenzungsramen eines potentiellen Brillenbereichs aus dem Modul image_cropper.
    """
    delta_x: int
    delta_y: int
    width: int
    height: int

@dataclass
class ExtractedFeatures:
    """
    Schnittstellen-Container für extrahierte geometrische Kantenmerkmale aus der Merkmalserkennung.
    Wird von feature_extraction.py erzeugt und an hough_verrification.py übergeben.
    """
    contours: List[np.ndarray] = field(default_factory=list)
    fitted_elipses: List[Tuple[Tuple[float,float], Tuple[float,float]]] = field(default_factory=list)
    hu_moments: List[np.ndarray] = field(default_factory=list)
    scale_factor: float = 1.0

@dataclass
class VerificationResult:
    """
    Ergebnis des verrificators für einen einzelnen Brillenbereich. Wird von hough_verrification.py erzeugt. 
    """
    crop_info: ImageCrop
    is_glasses: bool
    confidence_score: float
    notes: Optional[str] = None
    debug_panel_path: Optional[str] = None
    canny_edge_map: Optional[np.ndarray] = None
    