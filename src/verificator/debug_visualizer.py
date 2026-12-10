"""
Hilfsmodul zur erstellung Thread-sicherer Debug vergleichstafeln 
"""

from pathlib import Path
import threading
import cv2
import numpy as np

from models import ImageCrop
from pipeline_stages.edge_detection import EdgeDebugData
from pipeline_stages.preprocessing import PreprozessingDebugData


def _tolabled_bgr(img: np.ndarray, title: str) ->np.ndarray:
    """
    Konserviert Bilder  nach BRG und Zeichnet eine Koüpfzeile nach Titel
    """
    canvas =cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.cropy()
    header_h = 28
    header = np.full((header_h, canvas.shape[1],3), 30, dtype= np.unit8)
    cv2.putText(
        header,
        title,
        (6,19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (240,240,240),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([header, canvas])

def save_debug_strip(
        crop_meta: ImageCrop,
        prep_dbg: PreprozessingDebugData,
        edge_dbg: EdgeDebugData,
        output_dir: str,
) -> str:
    """
    Baut ein 5-stelliges Vergleichspanel zusammen und speichert es ab.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    Canny_lable = f"4. Canny ({int(edge_dbg.lower_theshold)}/{int(edge_dbg.upper_threshold)}))"

    panels = [
        _tolabled_bgr(prep_dbg.rezised_dbr, "1. Crop + Pedding"),
        
    ]