"""
Zentraler Orchestrator: Läd das Ausgangsbild aus dem Eingabeordner, ruft die KI-gestützte image_croper ab,
und Verrifiziert die erkannten Brillenbereiche mit dem Verificator parrallel.  
"""

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional
import cv2 
import numpy as np

from models import ImageCrop, VerificationResult
from parameters import PipelineParameters
from verificator.verificator import Verificator
from image_croper.image_croper import detect_candidates_regions

class Orchestrator:
    """
    Koordiniert den gesamten Verifikationsprozess für ein einzelnes Bild.
    Lädt das Bild, ruft den Image Cropper auf, und führt die Verifikation der erkannten Brillenbereiche durch.
    """

    def __init__(
            self,
            input_dir:Path = Path("raw_inputs"),
            params: Optional[PipelineParameters] = None,
        )-> None:
            self.input_dir = input_dir
            self.params = params if params is not None else PipelineParameters()
            self.verificator = Verificator(self.params)
            self.detected_crops: List[ImageCrop] = []

    @staticmethod
    def _load_image(image_path: Path) -> np.ndarray:
        """
        Lädt ein Bild von einem gegebenen Pfad.

        Args:
            image_path (Path): Der Pfad zum Bild.

        Returns:
            np.ndarray: Das geladene Bild im BGR-Format.
        """
        if not image_path.exists():
            raise FileNotFoundError(f"Bilddatei existiert nicht: {image_path}")
        
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"Datei konnte nicht dekodiert werden: {image_path}")
        return image_bgr

    def process_image(self, image_path: Path) -> List[VerificationResult]:
        """
        Führt den gesamten Verifikationsprozess für ein einzelnes Bild durch.

        Args:
            image_path (Path): Der Pfad zum Bild.

        Returns:
            List[VerificationResult]: Eine Liste von Verifikationsergebnissen für jeden erkannten Brillenbereich.
        """
        # 1. Bild laden
        image_bgr = self._load_image(image_path)

        # 2. Kandidatenregionen erkennen
        self.detected_crops = detect_candidates_regions(image_bgr, self.params.image_croper)

        # 3. Parallele Verifikation der erkannten Brillenbereiche
        results: List[VerificationResult] = []
        with ThreadPoolExecutor() as executor:
            futures: List[Future] = [
                executor.submit(self.verificator.verify_crop, crop.image_bgr, crop)
                for crop in self.detected_crops
            ]
            for future in futures:
                results.append(future.result())

        return results