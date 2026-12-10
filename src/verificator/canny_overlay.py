"""
Hilfsfunktionen zum Zurückskalieren und Überlagern binärer Canny-Kantenbilder
auf das unveränderte Originalbild bei positiver Brillen-Verifikation.
"""

from typing import Sequence, Tuple
import cv2
import numpy as np

from src.models import VerificationResult


def overlay_canny_edges_on_original(
        original_bgr: np.ndarray,
        results: Sequence[VerificationResult],
        edge_color_bgr: Tuple[int, int, int] = (0, 255, 0),
        min_stroke_px: int = 2,
    ) -> np.ndarray:
    """
    Skaliert das binäre Canny-Kantenbild aller positiven Verifikationsergebnisse
    auf die Originalgröße des jeweiligen Crops zurück und legt es in einer
    knalligen Signalfarbe über das Originalbild.

    Args:
        original_bgr (np.ndarray): Das unveränderte Originalbild im BGR-Format.
        results (Sequence[VerificationResult]): Liste der Verifikationsergebnisse.
        edge_color_bgr (Tuple[int, int, int]): Knallige BGR-Farbe für die Umrisse
            (Standard: Neon-Grün (0, 255, 0)).
        min_stroke_px (int): Mindest-Linienstärke nach der Rückskalierung für klare Sichtbarkeit.

    Returns:
        np.ndarray: Kopie des Originalbildes mit überlagerten Canny-Umrissen bei positiven Tests.
    """
    if original_bgr is None or original_bgr.size == 0:
        raise ValueError("original_bgr darf nicht leer sein.")

    if original_bgr.ndim == 2:
        canvas = cv2.cvtColor(original_bgr, cv2.COLOR_GRAY2BGR)
    else:
        canvas = original_bgr.copy()

    orig_h, orig_w = canvas.shape[:2]

    for result in results:
        if not result.is_glasses or result.canny_edge_map is None:
            continue

        edge_map = result.canny_edge_map
        if edge_map.size == 0:
            continue
        if edge_map.ndim == 3:
            edge_map = cv2.cvtColor(edge_map, cv2.COLOR_BGR2GRAY)

        crop = result.crop_info
        target_w = max(1, int(crop.width))
        target_h = max(1, int(crop.height))

        # Binäres Canny-Bild exakt auf die Original-Crop-Auflösung zurückskalieren
        rescaled_edges = cv2.resize(
            np.where(edge_map > 0, 255, 0).astype(np.uint8),
            (target_w, target_h),
            interpolation=cv2.INTER_NEAREST,
        )

        # Falls nur geringfügig herunterskaliert wurde, Kanten leicht verstärken für klare Sichtbarkeit
        scale_up_ratio = max(target_w / float(max(edge_map.shape[1], 1)), target_h / float(max(edge_map.shape[0], 1)))
        if min_stroke_px > 1 and scale_up_ratio < float(min_stroke_px):
            kernel_size = max(2, int(min_stroke_px))
            kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
            rescaled_edges = cv2.dilate(rescaled_edges, kernel, iterations=1)

        x1 = max(0, int(crop.delta_x))
        y1 = max(0, int(crop.delta_y))
        x2 = min(orig_w, int(crop.delta_x) + target_w)
        y2 = min(orig_h, int(crop.delta_y) + target_h)
        if x2 <= x1 or y2 <= y1:
            continue

        roi_edge_slice = rescaled_edges[
            (y1 - int(crop.delta_y)):(y2 - int(crop.delta_y)),
            (x1 - int(crop.delta_x)):(x2 - int(crop.delta_x)),
        ]
        mask = roi_edge_slice > 0
        roi = canvas[y1:y2, x1:x2]
        roi[mask] = edge_color_bgr

    return canvas
