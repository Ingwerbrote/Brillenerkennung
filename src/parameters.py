"""
Bündelt alle Schwellwerte und Hyperparameter der der Verrifikation.
Kann standartmäßig initialisiert oder durch eine vorgeschaltete Kalibrierungspipeline dynamisch 
angepasst sowie als JSON-Datei gespeichert und geladen werden.
"""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Optional, Tuple


@dataclass
class DebugParams:
    """
    Steuert die Speicherung und Anzeige von Zwischenschritten für entwicklung und Dokumentation
    """
    enabled: bool = True
    output_dir: str = "debug_outputs"
    show_window_in_main: bool = True

@dataclass
class  PreprocessingParameters:
    """
    Parameter für Größenanpassung, lokale Kontrastspreizung und Glättung der Eingangsbilddaten.
    """
    target_max_dim: int = 350
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8 , 8)
    bilateral_diameter: int =2
    bilateral_sigma_color: float = 80.0
    bilateral_sigma_space: float = 80.0

@dataclass
class EdgeDetectionParameters:
    """
    Parameter für die Canny-Kantendetektion.
    """
    canny_sigma: float = 0.33
    min_lower_threshold: int = 15
    aperture_size: int = 3
    l2_gradient: bool = True
    use_morph_closing: bool = True
    morph_kernal_size: Tuple[int, int] = (3, 3)

@dataclass
class FeatureExtractionParameters:
    """
    Parameter für die Merkmalserkennung.
    """
    min_contour_points: int = 15
    min_contour_area_ratio: float = 0.01
    max_contour_area_ratio: float = 0.85
    reference_hu_moments: Optional[Tuple[float, ...]] =None

@dataclass
class HoughVerificationParameters:
    """
    Parameter für die Hough-Transformation paar-Geometrie und Entschiedungsschwelle.
    """
    use_generalized_hough: bool = False
    hough_lines_threshold: int = 30
    min_line_length: int = 20
    max_line_gap: int = 10
    max_lens_size_ratio: float = 2.0
    max_lens_aspect_ratio: float = 3.2
    min_pair_edge_support: float = 0.50
    max_contour_fit_error: float = 0.36
    max_orientation_diff: float = 25.0
    verrification_thereshold: float = 0.65  


@dataclass
class VerificationParameters:
    """
    Haubtkonfigurationsklasse, die von den Verrificator verwaltzet wird.
    """
    preprocessing: PreprocessingParameters = field(default_factory=PreprocessingParameters)
    edge_detection: EdgeDetectionParameters = field(default_factory=EdgeDetectionParameters)
    feature_extraction: FeatureExtractionParameters = field(default_factory=FeatureExtractionParameters)
    hough_verification: HoughVerificationParameters = field(default_factory=HoughVerificationParameters)
    debug: DebugParams = field(default_factory=DebugParams)

    def save_to_json(self, file_path: Path) -> None:
        """
        Speichert die Parameter als JSON-Datei.
        """
        with open(file_path, 'w') as f:
            json.dump(asdict(self), f, indent=4)

    @classmethod
    def load_from_json(cls, file_path: Path) -> 'VerificationParameters':
        """
        Lädt die Parameter aus einer JSON-Datei.
        """
        with open(file_path, 'r') as f:
            data = json.load(f)
        return cls(**data)