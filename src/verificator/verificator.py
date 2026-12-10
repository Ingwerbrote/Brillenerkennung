"""
Stellt die Verrifikation bereit, der für genau einen Brilleausschnitt alle Pipeline-Stufen
durchführt und die Ergebnisse zusammenfasst. 
Diese Klasse ist Thread-sicher und kann parallel für mehrere Bildausschnitte verwendet werden.
"""

import numpy as np

from src.models import ImageCrop, VerificationResult
from src.parameters import VerificationParameters
from src.verificator.pipeline_stages.preprocessing import preprocess_crop
from src.verificator.pipeline_stages.edge_detection import detect_edges_canny
from src.verificator.pipeline_stages.feature_extraction import extract_edge_features
from src.verificator.pipeline_stages.hough_verification import verify_with_hough_transform


class Verificator:
    """
    Kapselt den gesammten Verifikationsprozess für einen einzelnen Objektausschnitt.
    """

    def __init__(self, params: VerificationParameters):
        self.params = params

    def verify_crop(self, crop_image_bgr: np.ndarray, crop_info: ImageCrop) -> VerificationResult:
        """
        Führt die gesamte Verifikation für einen einzelnen Brillenbereich durch.

        Args:
            crop_image_bgr (np.ndarray): Der BGR-Bildausschnitt des potentiellen Brillenbereichs.
            crop_info (ImageCrop): Die Metadaten des Bildausschnitts.

        Returns:
            VerificationResult: binäre entscheidung, Konfidence-Score, Notizen und bei positivem Test das Canny-Binärbild.
        """

        if crop_image_bgr is None or crop_image_bgr.size == 0:
            return VerificationResult(
                crop_info=crop_info,
                is_glasses=False,
                confidence_score=0.0,
                notes="Leerer oder ungültiger Bildausschnitt.",
                canny_edge_map=None,
            )

        # 1. Vorverarbeitung
        preprocessed_gray, scalefactor, _ = preprocess_crop(
            crop_image_bgr, self.params.preprocessing, collect_debug=False
        )

        # 2. Kantenerkennung
        edge_map = detect_edges_canny(preprocessed_gray, self.params.edge_detection)

        # 3. Merkmalserkennung
        edge_features = extract_edge_features(edge_map, scalefactor, self.params.feature_extraction)

        # 4. Hough-Verifikation
        is_glasses, confidence_score, notes = verify_with_hough_transform(
            edge_map, edge_features, self.params.hough_verification
        )

        return VerificationResult(
            crop_info=crop_info,
            is_glasses=is_glasses,
            confidence_score=confidence_score,
            notes=notes,
            canny_edge_map=edge_map.copy() if is_glasses else None,
        )