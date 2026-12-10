"""
Zentraler Orchestrator: Läd das Ausgangsbild aus dem Eingabeordner, ruft die KI-gestützte image_croper ab,
und Verrifiziert die erkannten Brillenbereiche mit dem Verificator parrallel.  
"""

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np

from src.models import ImageCrop, VerificationResult
from src.parameters import VerificationParameters
from src.verificator.canny_overlay import overlay_canny_edges_on_original
from src.verificator.verificator import Verificator

try:
    from src.image_croper.image_croper import detect_candidates_regions
except Exception:
    detect_candidates_regions = None


class Orchestrator:
    """
    Koordiniert den gesamten Verifikationsprozess für ein einzelnes Bild.
    Lädt das Bild, ruft den Image Cropper auf, und führt die Verifikation der erkannten Brillenbereiche durch.
    """

    def __init__(
            self,
            input_dir: Path = Path("raw_inputs"),
            params: Optional[VerificationParameters] = None,
        ) -> None:
        self.input_dir = input_dir
        self.params = params if params is not None else VerificationParameters()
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

    @staticmethod
    def _extract_crop_bgr(image_bgr: np.ndarray, crop: ImageCrop) -> np.ndarray:
        """Schneidet den durch ImageCrop beschriebenen Bereich sicher aus dem Originalbild aus."""
        img_h, img_w = image_bgr.shape[:2]
        x1 = max(0, int(crop.delta_x))
        y1 = max(0, int(crop.delta_y))
        x2 = min(img_w, int(crop.delta_x) + max(1, int(crop.width)))
        y2 = min(img_h, int(crop.delta_y) + max(1, int(crop.height)))
        if x2 <= x1 or y2 <= y1:
            return np.empty((0, 0, 3), dtype=image_bgr.dtype)
        return image_bgr[y1:y2, x1:x2]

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

        # 2. Kandidatenregionen erkennen (Fallback: Gesamtbild als Crop, falls Cropper noch nicht aktiv)
        if detect_candidates_regions is not None:
            self.detected_crops = detect_candidates_regions(image_bgr, self.params)
        else:
            img_h, img_w = image_bgr.shape[:2]
            self.detected_crops = [ImageCrop(delta_x=0, delta_y=0, width=img_w, height=img_h)]

        # 3. Parallele Verifikation der erkannten Brillenbereiche
        results: List[VerificationResult] = []
        with ThreadPoolExecutor() as executor:
            futures: List[Future] = [
                executor.submit(
                    self.verificator.verify_crop,
                    self._extract_crop_bgr(image_bgr, crop),
                    crop,
                )
                for crop in self.detected_crops
            ]
            for future in futures:
                results.append(future.result())

        return results

    @staticmethod
    def render_canny_overlay(
            image_bgr: np.ndarray,
            results: List[VerificationResult],
            edge_color_bgr: Tuple[int, int, int] = (0, 255, 0),
        ) -> np.ndarray:
        """
        Skaliert zurückgegebene Canny-Binärbilder positiver Ergebnisse auf Originalgröße zurück
        und überlagert sie in einer knalligen Farbe auf dem Originalbild.
        """
        return overlay_canny_edges_on_original(
            original_bgr=image_bgr,
            results=results,
            edge_color_bgr=edge_color_bgr,
        )

    def process_image_with_overlay(
            self,
            image_path: Path,
            edge_color_bgr: Tuple[int, int, int] = (0, 255, 0),
        ) -> Tuple[List[VerificationResult], np.ndarray]:
        """
        Führt die Verifikation durch und liefert zusätzlich das Originalbild mit
        zurückskaliertem, knallig überlagertem Canny-Umriss aller positiven Treffer.
        """
        image_bgr = self._load_image(image_path)
        results = self.process_image(image_path)
        overlaid_bgr = self.render_canny_overlay(
            image_bgr=image_bgr,
            results=results,
            edge_color_bgr=edge_color_bgr,
        )
        return results, overlaid_bgr