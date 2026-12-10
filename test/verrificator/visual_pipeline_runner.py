r"""
Test-Helper zur sequenziellen Verarbeitung und visuellen Auswertung der
klassischen Bildverarbeitungs-Pipeline auf Positiv- und Negativbildern.

Aufruf (vom Projekt-Root aus):
    .\.venv\Scripts\python.exe test/verrificator/visual_pipeline_runner.py
    .\.venv\Scripts\python.exe test/verrificator/visual_pipeline_runner.py --no-show --save-dir debug_outputs/batch
    .\.venv\Scripts\python.exe test/verrificator/visual_pipeline_runner.py --image glasses_verrification/raw_inputs/positive/DSCF0459.JPG
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import textwrap
import tkinter as tk
from tkinter import ttk
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
for path_entry in (str(PROJECT_ROOT), str(SRC_DIR)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

from src.models import ExtractedFeatures, ImageCrop, VerificationResult
from src.parameters import (
    EdgeDetectionParameters,
    FeatureExtractionParameters,
    HoughVerificationParameters,
    PreprocessingParameters,
    VerificationParameters,
)
from src.verificator.canny_overlay import overlay_canny_edges_on_original
from src.verificator.pipeline_stages.edge_detection import detect_edges_canny
from src.verificator.pipeline_stages.feature_extraction import extract_edge_features
from src.verificator.pipeline_stages.hough_verification import (
    HoughVerificationDetails,
    verify_hough_features_detailed,
)
from src.verificator.pipeline_stages.preprocessing import (
    PreprocessingDebugData,
    preprocess_crop,
)

DEFAULT_RAW_INPUTS_DIR = PROJECT_ROOT / "glasses_verrification" / "raw_inputs"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class PipelineRunRecord:
    """Kapselt Eingabe, Ground Truth und alle Zwischen-/Endergebnisse eines Bildes."""
    image_path: Path
    folder_label: str
    expected_is_glasses: Optional[bool]
    crop_info: ImageCrop
    scale_factor: float
    prep_debug: PreprocessingDebugData
    preprocessed_gray: np.ndarray
    edge_map: np.ndarray
    features: ExtractedFeatures
    hough_line_count: int
    result: VerificationResult
    feature_overlay_bgr: np.ndarray
    hough_overlay_bgr: np.ndarray
    original_canny_overlay_bgr: np.ndarray
    summary_text: str

    @property
    def outcome_code(self) -> str:
        if self.expected_is_glasses is None:
            return "N/A"
        if self.expected_is_glasses and self.result.is_glasses:
            return "TP"
        if not self.expected_is_glasses and not self.result.is_glasses:
            return "TN"
        if not self.expected_is_glasses and self.result.is_glasses:
            return "FP"
        return "FN"

    @property
    def is_correct(self) -> bool:
        return self.outcome_code in ("TP", "TN")


@dataclass
class BatchMetrics:
    """Aggregierte Auswertungsmetriken über alle verarbeiteten Bilder."""
    total: int
    tp: int
    tn: int
    fp: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    f1: float


def _load_bgr_image(
        image_path: Path,
        crop_rect: Optional[Tuple[int, int, int, int]],
    ) -> Tuple[np.ndarray, ImageCrop]:
    """Lädt das Eingabebild und schneidet optional einen Crop-Bereich zu."""
    if not image_path.exists():
        raise FileNotFoundError(f"Testbild wurde nicht gefunden: {image_path}")

    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Bild konnte nicht dekodiert werden: {image_path}")

    img_h, img_w = image_bgr.shape[:2]
    if crop_rect is None:
        crop_info = ImageCrop(delta_x=0, delta_y=0, width=img_w, height=img_h)
        return image_bgr, crop_info

    x, y, w, h = crop_rect
    x1 = max(0, min(x, img_w - 1))
    y1 = max(0, min(y, img_h - 1))
    x2 = max(x1 + 1, min(x + w, img_w))
    y2 = max(y1 + 1, min(y + h, img_h))
    cropped = image_bgr[y1:y2, x1:x2].copy()
    crop_info = ImageCrop(delta_x=x1, delta_y=y1, width=x2 - x1, height=y2 - y1)
    return cropped, crop_info


def _render_feature_overlay(base_bgr: np.ndarray, features: ExtractedFeatures) -> np.ndarray:
    """Zeichnet Konturen und gefittete Ellipsen auf das skalierte Bild."""
    canvas = base_bgr.copy()
    if features.contours:
        cv2.drawContours(canvas, features.contours, -1, (255, 160, 0), 1, cv2.LINE_AA)

    for idx, ellipse in enumerate(features.fitted_elipses):
        if len(ellipse) == 3:
            (cx, cy), (w, h), angle = ellipse
        else:
            (cx, cy), (w, h) = ellipse
            angle = 0.0
        center = (int(round(cx)), int(round(cy)))
        axes = (max(1, int(round(w / 2.0))), max(1, int(round(h / 2.0))))
        cv2.ellipse(canvas, center, axes, float(angle), 0, 360, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(canvas, center, 3, (0, 0, 255), -1)
        cv2.putText(
            canvas,
            f"#{idx}",
            (center[0] + 5, center[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _render_hough_overlay(
        base_bgr: np.ndarray,
        features: ExtractedFeatures,
        hough_details: HoughVerificationDetails,
        result: VerificationResult,
    ) -> Tuple[np.ndarray, int]:
    """Zeichnet die verifizierten Gläserfassungen sowie gefilterte Struktur-Hough-Linien (Steg/Bügel)."""
    if result.is_glasses and hough_details.verified_lenses:
        canvas = base_bgr.copy()
        for idx, ellipse in enumerate(hough_details.verified_lenses):
            (cx, cy), (w, h), angle = ellipse
            center = (int(round(cx)), int(round(cy)))
            axes = (max(1, int(round(w / 2.0))), max(1, int(round(h / 2.0))))
            is_reconstructed = idx in hough_details.reconstructed_indices
            color = (255, 255, 0) if is_reconstructed else (0, 255, 0)
            label = f"L{idx + 1} (Rek.)" if is_reconstructed else f"L{idx + 1}"
            cv2.ellipse(canvas, center, axes, float(angle), 0, 360, color, 2, cv2.LINE_AA)
            cv2.circle(canvas, center, 3, (0, 0, 255), -1)
            cv2.putText(
                canvas,
                label,
                (center[0] + 6, center[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
        if len(hough_details.verified_lenses) == 2:
            c0 = (int(round(hough_details.verified_lenses[0][0][0])), int(round(hough_details.verified_lenses[0][0][1])))
            c1 = (int(round(hough_details.verified_lenses[1][0][0])), int(round(hough_details.verified_lenses[1][0][1])))
            cv2.line(canvas, c0, c1, (255, 180, 0), 1, cv2.LINE_AA)
    else:
        canvas = _render_feature_overlay(base_bgr, features)

    for x1, y1, x2, y2 in hough_details.structural_lines:
        cv2.line(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 255), 2, cv2.LINE_AA)
    for x1, y1, x2, y2 in hough_details.bridge_lines:
        cv2.line(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 255), 2, cv2.LINE_AA)

    line_count = len(hough_details.structural_lines)

    banner_color = (40, 160, 40) if result.is_glasses else (40, 40, 200)
    status_text = (
        f"{'BRILLE' if result.is_glasses else 'KEINE BRILLE'} | "
        f"Score: {result.confidence_score:.2f}"
    )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), banner_color, -1)
    cv2.putText(
        canvas,
        status_text,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas, line_count


def _format_output_summary(
        image_path: Path,
        folder_label: str,
        expected_is_glasses: Optional[bool],
        crop_info: ImageCrop,
        prep_out: np.ndarray,
        scale_factor: float,
        prep_params: PreprocessingParameters,
        edge_map: np.ndarray,
        edge_params: EdgeDetectionParameters,
        features: ExtractedFeatures,
        feat_params: FeatureExtractionParameters,
        hough_line_count: int,
        hough_params: HoughVerificationParameters,
        result: VerificationResult,
    ) -> str:
    """Erstellt eine strukturierte Textübersicht aller Ausgabeparameter je Pipeline-Stufe."""
    edge_pixels = int(np.count_nonzero(edge_map))
    edge_ratio = (edge_pixels / float(edge_map.size)) * 100.0 if edge_map.size else 0.0
    soll_txt = (
        "Brille (positive)" if expected_is_glasses is True
        else ("Keine Brille (negative)" if expected_is_glasses is False else "Unbekannt")
    )

    lines: List[str] = [
        f"Bild: {image_path.name} ({folder_label}) | Soll: {soll_txt}",
        f"Crop: (x={crop_info.delta_x}, y={crop_info.delta_y}, {crop_info.width}x{crop_info.height})",
        "",
        "[1] Preprocessing (preprocess_crop)",
        f"  • Output Shape / Dtype : {prep_out.shape} / {prep_out.dtype}",
        f"  • scale_factor         : {scale_factor:.4f}",
        f"  • Grauwert Min/Max/Ø   : {int(prep_out.min())} / {int(prep_out.max())} / {prep_out.mean():.1f}",
        f"  • CLAHE / Bilateral    : clip={prep_params.clahe_clip_limit}, grid={prep_params.clahe_tile_grid_size}, d={prep_params.bilateral_diameter}",
        "",
        "[2] Edge Detection (detect_edges_canny)",
        f"  • Output Shape / Dtype : {edge_map.shape} / {edge_map.dtype}",
        f"  • Kantenpixel          : {edge_pixels} ({edge_ratio:.2f} %)",
        f"  • Canny-Parameter      : sigma={edge_params.canny_sigma}, aperture={edge_params.aperture_size}, closing={edge_params.use_morph_closing}",
        "",
        "[3] Feature Extraction (extract_edge_features)",
        f"  • Konturen / Ellipsen  : {len(features.contours)} / {len(features.fitted_elipses)} (scale={features.scale_factor:.4f})",
        f"  • Filter               : min_pts={feat_params.min_contour_points}, area=[{feat_params.min_contour_area_ratio}, {feat_params.max_contour_area_ratio}]",
    ]

    for idx, ellipse in enumerate(features.fitted_elipses[:5]):
        (cx, cy), (w, h), angle = ellipse
        hu_preview = ""
        if idx < len(features.hu_moments):
            hu_preview = f" | Hu[0..1]=({features.hu_moments[idx][0]:.2e}, {features.hu_moments[idx][1]:.2e})"
        lines.append(
            f"  • Ellipse #{idx}           : center=({cx:.1f}, {cy:.1f}), axes=({w:.1f}x{h:.1f}), ang={angle:.1f}°{hu_preview}"
        )
    if len(features.fitted_elipses) > 5:
        lines.append(f"  • ... weitere {len(features.fitted_elipses) - 5} Ellipsen")

    threshold = getattr(hough_params, "verrification_thereshold", 0.65)
    lines.extend([
        "",
        "[4] Hough Verification (verify_hough_features)",
        f"  • is_glasses           : {result.is_glasses}",
        f"  • confidence_score     : {result.confidence_score:.4f} (Schwelle: {threshold:.2f})",
        f"  • Hough-Linien         : {hough_line_count} (thresh={hough_params.hough_lines_threshold}, minLen={hough_params.min_line_length}, gap={hough_params.max_line_gap})",
        f"  • Gen. HoughCircles    : {hough_params.use_generalized_hough}",
        f"  • notes                : {result.notes}",
    ])
    return "\n".join(lines)


def _process_single_image(
        image_path: Path,
        folder_label: str,
        expected_is_glasses: Optional[bool],
        params: VerificationParameters,
        crop_rect: Optional[Tuple[int, int, int, int]] = None,
    ) -> PipelineRunRecord:
    """Führt alle 4 Pipeline-Stufen sequenziell für genau ein Bild aus."""
    crop_bgr, crop_info = _load_bgr_image(image_path, crop_rect)

    preprocessed_gray, scale_factor, prep_debug = preprocess_crop(
        crop_bgr, params.preprocessing, collect_debug=True
    )
    assert isinstance(prep_debug, PreprocessingDebugData)

    edge_map = detect_edges_canny(preprocessed_gray, params.edge_detection)
    edge_features = extract_edge_features(
        edge_map, scale_factor, params.feature_extraction
    )
    is_glasses, confidence_score, notes, hough_details = verify_hough_features_detailed(
        edge_map, edge_features, params.hough_verification
    )
    result = VerificationResult(
        crop_info=crop_info,
        is_glasses=is_glasses,
        confidence_score=confidence_score,
        notes=notes,
        canny_edge_map=edge_map.copy() if is_glasses else None,
    )

    feature_overlay = _render_feature_overlay(prep_debug.resized_bgr, edge_features)
    hough_overlay, hough_line_count = _render_hough_overlay(
        prep_debug.resized_bgr, edge_features, hough_details, result
    )
    original_canny_overlay = overlay_canny_edges_on_original(crop_bgr, [result])
    summary_text = _format_output_summary(
        image_path=image_path,
        folder_label=folder_label,
        expected_is_glasses=expected_is_glasses,
        crop_info=crop_info,
        prep_out=preprocessed_gray,
        scale_factor=scale_factor,
        prep_params=params.preprocessing,
        edge_map=edge_map,
        edge_params=params.edge_detection,
        features=edge_features,
        feat_params=params.feature_extraction,
        hough_line_count=hough_line_count,
        hough_params=params.hough_verification,
        result=result,
    )

    return PipelineRunRecord(
        image_path=image_path,
        folder_label=folder_label,
        expected_is_glasses=expected_is_glasses,
        crop_info=crop_info,
        scale_factor=scale_factor,
        prep_debug=prep_debug,
        preprocessed_gray=preprocessed_gray,
        edge_map=edge_map,
        features=edge_features,
        hough_line_count=hough_line_count,
        result=result,
        feature_overlay_bgr=feature_overlay,
        hough_overlay_bgr=hough_overlay,
        original_canny_overlay_bgr=original_canny_overlay,
        summary_text=summary_text,
    )


def _discover_labeled_images(input_dir: Path) -> List[Tuple[Path, str, bool]]:
    """Sammelt sequenziell alle Bilder aus positive/ (True) und negative/ (False)."""
    entries: List[Tuple[Path, str, bool]] = []
    for sub_name, expected in (("positive", True), ("negative", False)):
        folder = input_dir / sub_name
        if not folder.exists() or not folder.is_dir():
            continue
        files = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for file_path in files:
            entries.append((file_path, sub_name, expected))
    return entries


def _compute_metrics(records: Sequence[PipelineRunRecord]) -> BatchMetrics:
    """Berechnet Confusion-Matrix und Klassifikationsmetriken."""
    tp = sum(1 for r in records if r.outcome_code == "TP")
    tn = sum(1 for r in records if r.outcome_code == "TN")
    fp = sum(1 for r in records if r.outcome_code == "FP")
    fn = sum(1 for r in records if r.outcome_code == "FN")
    labeled_total = tp + tn + fp + fn

    accuracy = (tp + tn) / float(labeled_total) if labeled_total else 0.0
    precision = tp / float(tp + fp) if (tp + fp) else 0.0
    recall = tp / float(tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return BatchMetrics(
        total=len(records),
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def _build_dashboard_figure(record: PipelineRunRecord, figsize: Tuple[float, float] = (16, 8.8)) -> Figure:
    """Erstellt die 8-Panel-Gesamtübersicht am Ende aller Methoden für ein Bild."""
    fig = Figure(figsize=figsize, constrained_layout=True)
    soll_str = (
        "Soll: BRILLE" if record.expected_is_glasses is True
        else ("Soll: KEINE BRILLE" if record.expected_is_glasses is False else "Soll: -")
    )
    ist_str = "Ist: BRILLE" if record.result.is_glasses else "Ist: KEINE BRILLE"
    fig.suptitle(
        f"{record.image_path.name} ({record.folder_label}) | {soll_str} | {ist_str} | "
        f"Score={record.result.confidence_score:.2f} | [{record.outcome_code}]",
        fontsize=12,
        fontweight="bold",
    )
    grid = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15])

    panels = [
        (0, 0, cv2.cvtColor(record.prep_debug.resized_bgr, cv2.COLOR_BGR2RGB), "0. Input Crop (Resized)", None),
        (0, 1, record.prep_debug.clahe_gray, "1a. Preprocessing: CLAHE Gray", "gray"),
        (0, 2, record.preprocessed_gray, f"1b. Ende Preprocessing (scale={record.scale_factor:.3f})", "gray"),
        (0, 3, record.edge_map, f"2. Ende Edge Detection (Canny, {int(np.count_nonzero(record.edge_map))} px)", "gray"),
        (1, 0, cv2.cvtColor(record.feature_overlay_bgr, cv2.COLOR_BGR2RGB), f"3. Ende Feature Extraction ({len(record.features.fitted_elipses)} Ellipsen)", None),
        (1, 1, cv2.cvtColor(record.hough_overlay_bgr, cv2.COLOR_BGR2RGB), f"4. Ende Hough Verification ({record.hough_line_count} Linien)", None),
    ]

    for row, col, img_data, title, cmap in panels:
        ax = fig.add_subplot(grid[row, col])
        ax.imshow(img_data, cmap=cmap)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.axis("off")

    ax_hist = fig.add_subplot(grid[1, 2])
    histogram = cv2.calcHist([record.preprocessed_gray], [0], None, [256], [0, 256]).ravel()
    ax_hist.plot(histogram, color="#1f77b4", linewidth=1.3)
    ax_hist.fill_between(range(256), histogram, alpha=0.2, color="#1f77b4")
    ax_hist.set_title("1c. Grauwert-Histogramm", fontsize=9, fontweight="bold")
    ax_hist.set_xlabel("Grauwert")
    ax_hist.set_ylabel("Pixelanzahl")
    ax_hist.set_xlim([0, 255])
    ax_hist.grid(alpha=0.25)

    wrapped_lines = []
    for raw_line in record.summary_text.splitlines():
        if len(raw_line) > 58:
            wrapped_lines.extend(textwrap.wrap(raw_line, width=58, subsequent_indent="    "))
        else:
            wrapped_lines.append(raw_line)

    ax_params = fig.add_subplot(grid[1, 3])
    ax_params.axis("off")
    ax_params.set_title("Ausgabeparameter (Alle Stufen)", fontsize=9, fontweight="bold")
    ax_params.text(
        0.01,
        0.99,
        "\n".join(wrapped_lines),
        va="top",
        ha="left",
        family="monospace",
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f6f8fa", edgecolor="#d0d7de"),
    )
    return fig


def _build_stage_figure(record: PipelineRunRecord, stage_key: str) -> Figure:
    """Erstellt eine dedizierte Großansicht für das Ende einer einzelnen Pipeline-Stufe."""
    fig = Figure(figsize=(12, 6.8), constrained_layout=True)

    if stage_key == "preprocessing":
        grid = fig.add_gridspec(2, 3)
        views = [
            (0, 0, cv2.cvtColor(record.prep_debug.resized_bgr, cv2.COLOR_BGR2RGB), "Input (Resized BGR)", None),
            (0, 1, record.prep_debug.raw_gray, "Raw Gray", "gray"),
            (0, 2, record.prep_debug.clahe_gray, "CLAHE Gray", "gray"),
            (1, 0, record.preprocessed_gray, f"Ende Preprocessing (Bilateral, scale={record.scale_factor:.4f})", "gray"),
        ]
        for r, c, img, title, cmap in views:
            ax = fig.add_subplot(grid[r, c])
            ax.imshow(img, cmap=cmap)
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.axis("off")

        ax_hist = fig.add_subplot(grid[1, 1:])
        histogram = cv2.calcHist([record.preprocessed_gray], [0], None, [256], [0, 256]).ravel()
        ax_hist.plot(histogram, color="#1f77b4", linewidth=1.5)
        ax_hist.fill_between(range(256), histogram, alpha=0.2, color="#1f77b4")
        ax_hist.set_title("Grauwert-Histogramm (nach Preprocessing)", fontsize=10, fontweight="bold")
        ax_hist.set_xlim([0, 255])
        ax_hist.grid(alpha=0.25)
        return fig

    if stage_key == "edge_detection":
        grid = fig.add_gridspec(1, 2)
        ax_l = fig.add_subplot(grid[0, 0])
        ax_l.imshow(record.preprocessed_gray, cmap="gray")
        ax_l.set_title("Vorverarbeitetes Graubild", fontsize=10, fontweight="bold")
        ax_l.axis("off")

        ax_r = fig.add_subplot(grid[0, 1])
        ax_r.imshow(record.edge_map, cmap="gray")
        ax_r.set_title(
            f"Ende Edge Detection ({int(np.count_nonzero(record.edge_map))} Kantenpixel)",
            fontsize=10,
            fontweight="bold",
        )
        ax_r.axis("off")
        return fig

    if stage_key == "feature_extraction":
        grid = fig.add_gridspec(1, 2)
        ax_l = fig.add_subplot(grid[0, 0])
        ax_l.imshow(record.edge_map, cmap="gray")
        ax_l.set_title("Canny-Kantenbasis", fontsize=10, fontweight="bold")
        ax_l.axis("off")

        ax_r = fig.add_subplot(grid[0, 1])
        ax_r.imshow(cv2.cvtColor(record.feature_overlay_bgr, cv2.COLOR_BGR2RGB))
        ax_r.set_title(
            f"Ende Feature Extraction ({len(record.features.contours)} Konturen / {len(record.features.fitted_elipses)} Ellipsen)",
            fontsize=10,
            fontweight="bold",
        )
        ax_r.axis("off")
        return fig

    if stage_key == "hough_verification":
        grid = fig.add_gridspec(1, 2)
        ax_l = fig.add_subplot(grid[0, 0])
        ax_l.imshow(cv2.cvtColor(record.feature_overlay_bgr, cv2.COLOR_BGR2RGB))
        ax_l.set_title("Extrahierte Konturen & Ellipsen", fontsize=10, fontweight="bold")
        ax_l.axis("off")

        ax_r = fig.add_subplot(grid[0, 1])
        ax_r.imshow(cv2.cvtColor(record.hough_overlay_bgr, cv2.COLOR_BGR2RGB))
        ax_r.set_title(
            f"Ende Hough Verification (Score={record.result.confidence_score:.2f}, {record.hough_line_count} Linien)",
            fontsize=10,
            fontweight="bold",
        )
        ax_r.axis("off")
        return fig

    # stage_key == "canny_overlay"
    grid = fig.add_gridspec(1, 2)
    ax_l = fig.add_subplot(grid[0, 0])
    ax_l.imshow(record.edge_map, cmap="gray")
    ax_l.set_title(
        f"Canny Binärbild ({record.edge_map.shape[1]}x{record.edge_map.shape[0]})"
        if record.result.canny_edge_map is not None
        else "Kein positives Ergebnis (kein Canny-Overlay)",
        fontsize=10,
        fontweight="bold",
    )
    ax_l.axis("off")

    ax_r = fig.add_subplot(grid[0, 1])
    ax_r.imshow(cv2.cvtColor(record.original_canny_overlay_bgr, cv2.COLOR_BGR2RGB))
    ax_r.set_title(
        f"Originalbild + zurückskaliertes Canny-Overlay ({record.crop_info.width}x{record.crop_info.height})",
        fontsize=10,
        fontweight="bold",
    )
    ax_r.axis("off")
    return fig


def _build_overview_figure(records: Sequence[PipelineRunRecord], metrics: BatchMetrics) -> Figure:
    """Erstellt Confusion Matrix + Score-Verteilung für den Übersichts-Reiter."""
    fig = Figure(figsize=(6.2, 6.8), constrained_layout=True)
    grid = fig.add_gridspec(2, 1)

    ax_cm = fig.add_subplot(grid[0, 0])
    cm = np.array([[metrics.tp, metrics.fn], [metrics.fp, metrics.tn]], dtype=np.int32)
    ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_xticks([0, 1])
    ax_cm.set_xticklabels(["Ist: Brille", "Ist: Keine Brille"])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_yticklabels(["Soll: Positiv", "Soll: Negativ"])
    ax_cm.set_title(
        f"Confusion Matrix (Acc={metrics.accuracy * 100:.1f} %, F1={metrics.f1 * 100:.1f} %)",
        fontsize=10,
        fontweight="bold",
    )
    labels = [["TP", "FN"], ["FP", "TN"]]
    max_val = max(int(cm.max()), 1)
    for r in range(2):
        for c in range(2):
            val = int(cm[r, c])
            color = "white" if val > 0.55 * max_val else "black"
            ax_cm.text(c, r, f"{labels[r][c]}\n{val}", ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    ax_sc = fig.add_subplot(grid[1, 0])
    pos_scores = [r.result.confidence_score for r in records if r.expected_is_glasses is True]
    neg_scores = [r.result.confidence_score for r in records if r.expected_is_glasses is False]
    bins = np.linspace(0.0, 1.0, 21)
    if pos_scores:
        ax_sc.hist(pos_scores, bins=bins, alpha=0.65, color="#2da44e", label=f"Positive ({len(pos_scores)})")
    if neg_scores:
        ax_sc.hist(neg_scores, bins=bins, alpha=0.65, color="#cf222e", label=f"Negative ({len(neg_scores)})")
    ax_sc.axvline(0.65, color="#1f2328", linestyle="--", linewidth=1.4, label="Schwelle (0.65)")
    ax_sc.set_title("Score-Verteilung Positiv vs. Negativ", fontsize=10, fontweight="bold")
    ax_sc.set_xlabel("Confidence Score")
    ax_sc.set_ylabel("Anzahl Bilder")
    ax_sc.set_xlim([0.0, 1.0])
    ax_sc.grid(alpha=0.25)
    ax_sc.legend(loc="upper left", fontsize=8)
    return fig


class TabbedPipelineVisualizer:
    """Tkinter-Visualizer mit Reitersystem für Gesamtübersicht, Ordner-Tabs & Pipeline-Stufen."""

    def __init__(self, records: Sequence[PipelineRunRecord], metrics: BatchMetrics) -> None:
        self.records = list(records)
        self.metrics = metrics
        self.record_by_key: Dict[str, PipelineRunRecord] = {
            f"{r.folder_label}/{r.image_path.name}": r for r in self.records
        }

        self.root = tk.Tk()
        self.root.title("Brillenerkennung — Pipeline Test-Visualizer (Reiter-Ansicht)")
        self.root.geometry("1520x920")

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        self._build_overview_tab()
        self.pos_pane = self._build_category_tab(
            "Positive",
            [r for r in self.records if r.expected_is_glasses is True],
        )
        self.neg_pane = self._build_category_tab(
            "Negative",
            [r for r in self.records if r.expected_is_glasses is False],
        )
        self.err_pane = self._build_category_tab(
            "Fehler (FP/FN)",
            [r for r in self.records if r.outcome_code in ("FP", "FN")],
        )
        self.all_pane = self._build_category_tab("Alle Bilder", self.records)

    def _build_overview_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text=f"Übersicht & Auswertung ({len(self.records)})")

        # KPI-Kopfzeile
        kpi_frame = ttk.Frame(tab, padding=8)
        kpi_frame.pack(fill=tk.X)
        kpi_text = (
            f"Gesamt: {self.metrics.total}   |   "
            f"TP: {self.metrics.tp}   TN: {self.metrics.tn}   "
            f"FP: {self.metrics.fp}   FN: {self.metrics.fn}   |   "
            f"Accuracy: {self.metrics.accuracy * 100:.1f}%   "
            f"Precision: {self.metrics.precision * 100:.1f}%   "
            f"Recall: {self.metrics.recall * 100:.1f}%   "
            f"F1: {self.metrics.f1 * 100:.1f}%"
        )
        ttk.Label(kpi_frame, text=kpi_text, font=("Segoe UI", 11, "bold")).pack(side=tk.LEFT)
        ttk.Label(
            kpi_frame,
            text="Doppelklick auf eine Zeile öffnet das Bild im Reiter 'Alle Bilder'",
            foreground="#57606a",
        ).pack(side=tk.RIGHT)

        split = ttk.PanedWindow(tab, orient=tk.HORIZONTAL)
        split.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # Linke Seite: Tabelle mit Filter
        left_frame = ttk.Frame(split)
        split.add(left_frame, weight=3)

        filter_bar = ttk.Frame(left_frame)
        filter_bar.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(filter_bar, text="Filter:").pack(side=tk.LEFT, padx=(0, 6))
        self.filter_var = tk.StringVar(value="Alle")
        for label in ("Alle", "Positive", "Negative", "Nur Fehler (FP/FN)"):
            ttk.Radiobutton(
                filter_bar,
                text=label,
                value=label,
                variable=self.filter_var,
                command=self._populate_overview_tree,
            ).pack(side=tk.LEFT, padx=4)

        cols = ("folder", "file", "soll", "ist", "outcome", "score", "ellipses", "lines", "notes")
        self.tree = ttk.Treeview(left_frame, columns=cols, show="headings", selectmode="browse")
        headers = [
            ("folder", "Ordner", 80),
            ("file", "Datei", 170),
            ("soll", "Soll", 85),
            ("ist", "Ist", 85),
            ("outcome", "Status", 60),
            ("score", "Score", 70),
            ("ellipses", "Ellipsen", 65),
            ("lines", "Hough", 65),
            ("notes", "Notiz", 360),
        ]
        for cid, text, width in headers:
            self.tree.heading(cid, text=text)
            self.tree.column(cid, width=width, anchor=tk.W if cid in ("folder", "file", "notes") else tk.CENTER)

        self.tree.tag_configure("ok", background="#dafbe1")
        self.tree.tag_configure("err", background="#ffebe9")

        y_scroll = ttk.Scrollbar(left_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=y_scroll.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        y_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.bind("<Double-1>", self._on_tree_double_click)
        self._populate_overview_tree()

        # Rechte Seite: Confusion Matrix & Score-Histogramm
        right_frame = ttk.Frame(split)
        split.add(right_frame, weight=2)
        fig = _build_overview_figure(self.records, self.metrics)
        canvas = FigureCanvasTkAgg(fig, master=right_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _populate_overview_tree(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)

        mode = self.filter_var.get()
        for rec in self.records:
            if mode == "Positive" and rec.expected_is_glasses is not True:
                continue
            if mode == "Negative" and rec.expected_is_glasses is not False:
                continue
            if mode == "Nur Fehler (FP/FN)" and rec.outcome_code not in ("FP", "FN"):
                continue

            soll = "Brille" if rec.expected_is_glasses is True else ("Keine" if rec.expected_is_glasses is False else "-")
            ist = "Brille" if rec.result.is_glasses else "Keine"
            tag = "ok" if rec.is_correct else ("err" if rec.outcome_code in ("FP", "FN") else "")
            key = f"{rec.folder_label}/{rec.image_path.name}"
            self.tree.insert(
                "",
                tk.END,
                iid=key,
                values=(
                    rec.folder_label,
                    rec.image_path.name,
                    soll,
                    ist,
                    rec.outcome_code,
                    f"{rec.result.confidence_score:.3f}",
                    len(rec.features.fitted_elipses),
                    rec.hough_line_count,
                    rec.result.notes or "",
                ),
                tags=(tag,) if tag else (),
            )

    def _on_tree_double_click(self, _event: tk.Event) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        key = selected[0]
        rec = self.record_by_key.get(key)
        if rec is None:
            return
        self.notebook.select(4)  # Reiter "Alle Bilder"
        self.all_pane.select_record(rec)

    def _build_category_tab(self, title: str, subset: Sequence[PipelineRunRecord]) -> "_CategoryInspector":
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text=f"{title} ({len(subset)})")
        return _CategoryInspector(tab, subset)

    def run(self) -> None:
        self.root.update_idletasks()
        self.root.lift()
        self.root.focus_force()
        self.root.mainloop()


class _CategoryInspector:
    """Verwaltet Bildliste + Unter-Reitersystem (Dashboard, Stufen 1-4, Parameter) je Kategorie."""

    def __init__(self, parent: ttk.Frame, subset: Sequence[PipelineRunRecord]) -> None:
        self.subset = list(subset)
        self.current_idx = 0

        if not self.subset:
            ttk.Label(
                parent,
                text="Keine Bilder in dieser Kategorie vorhanden.",
                font=("Segoe UI", 12),
                padding=24,
            ).pack()
            return

        split = ttk.PanedWindow(parent, orient=tk.HORIZONTAL)
        split.pack(fill=tk.BOTH, expand=True)

        # Linke Bildliste + Navigation
        nav_frame = ttk.Frame(split, padding=6)
        split.add(nav_frame, weight=1)

        btn_bar = ttk.Frame(nav_frame)
        btn_bar.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(btn_bar, text="◀ Zurück", command=self._prev_image).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        ttk.Button(btn_bar, text="Weiter ▶", command=self._next_image).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))

        list_frame = ttk.Frame(nav_frame)
        list_frame.pack(fill=tk.BOTH, expand=True)
        self.listbox = tk.Listbox(list_frame, font=("Consolas", 9), exportselection=False, width=34)
        sb = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=sb.set)
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        for rec in self.subset:
            mark = "OK" if rec.is_correct else ("ERR" if rec.outcome_code in ("FP", "FN") else "---")
            self.listbox.insert(
                tk.END,
                f"[{mark}|{rec.result.confidence_score:.2f}] {rec.image_path.name}",
            )
        self.listbox.bind("<<ListboxSelect>>", self._on_select)

        # Rechte Seite: Unter-Reiter für das Ende jeder Methode + Parameter
        right_frame = ttk.Frame(split, padding=4)
        split.add(right_frame, weight=5)

        self.stage_notebook = ttk.Notebook(right_frame)
        self.stage_notebook.pack(fill=tk.BOTH, expand=True)

        self.stage_specs: List[Tuple[str, str, ttk.Frame]] = []
        for tab_title, key in (
            ("Alle Stufen (Dashboard)", "dashboard"),
            ("1. Ende Preprocessing", "preprocessing"),
            ("2. Ende Edge Detection", "edge_detection"),
            ("3. Ende Feature Extraction", "feature_extraction"),
            ("4. Ende Hough Verification", "hough_verification"),
            ("5. Canny-Overlay (Original)", "canny_overlay"),
            ("Ausgabeparameter (Text)", "text"),
        ):
            frame = ttk.Frame(self.stage_notebook)
            self.stage_notebook.add(frame, text=tab_title)
            self.stage_specs.append((tab_title, key, frame))

        self.stage_notebook.bind("<<NotebookTabChanged>>", lambda _e: self._render_active_stage())

        self.listbox.selection_set(0)
        self._render_active_stage()

    def _prev_image(self) -> None:
        if not self.subset:
            return
        self.current_idx = (self.current_idx - 1) % len(self.subset)
        self._sync_selection()

    def _next_image(self) -> None:
        if not self.subset:
            return
        self.current_idx = (self.current_idx + 1) % len(self.subset)
        self._sync_selection()

    def select_record(self, target: PipelineRunRecord) -> None:
        for idx, rec in enumerate(self.subset):
            if rec.image_path == target.image_path:
                self.current_idx = idx
                self._sync_selection()
                break

    def _sync_selection(self) -> None:
        self.listbox.selection_clear(0, tk.END)
        self.listbox.selection_set(self.current_idx)
        self.listbox.see(self.current_idx)
        self._render_active_stage()

    def _on_select(self, _event: tk.Event) -> None:
        sel = self.listbox.curselection()
        if not sel:
            return
        self.current_idx = int(sel[0])
        self._render_active_stage()

    def _render_active_stage(self) -> None:
        if not self.subset:
            return
        rec = self.subset[self.current_idx]
        tab_idx = self.stage_notebook.index(self.stage_notebook.select())
        _, stage_key, container = self.stage_specs[tab_idx]

        for child in container.winfo_children():
            child.destroy()

        if stage_key == "text":
            txt = tk.Text(container, font=("Consolas", 10), wrap=tk.WORD, padx=12, pady=12)
            txt.insert("1.0", rec.summary_text)
            txt.configure(state=tk.DISABLED)
            txt.pack(fill=tk.BOTH, expand=True)
            return

        fig = (
            _build_dashboard_figure(rec)
            if stage_key == "dashboard"
            else _build_stage_figure(rec, stage_key)
        )
        canvas = FigureCanvasTkAgg(fig, master=container)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, container, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.TOP, fill=tk.X)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)


def run_batch_pipeline(
        input_dir: Path,
        use_hough_circles: bool = False,
        show: bool = True,
        save_dir: Optional[Path] = None,
    ) -> Tuple[List[PipelineRunRecord], BatchMetrics]:
    """Verarbeitet alle Bilder aus positive/ und negative/ nacheinander."""
    entries = _discover_labeled_images(input_dir)
    if not entries:
        raise FileNotFoundError(
            f"Keine Bilder in '{input_dir / 'positive'}' oder '{input_dir / 'negative'}' gefunden."
        )

    params = VerificationParameters()
    if use_hough_circles:
        params.hough_verification.use_generalized_hough = True

    records: List[PipelineRunRecord] = []
    print("=" * 96)
    print(f"SEQUENZIELLER BATCH-TESTLAUF ({len(entries)} Bilder aus {input_dir})")
    print("=" * 96)

    for idx, (img_path, folder_label, expected) in enumerate(entries, start=1):
        rec = _process_single_image(img_path, folder_label, expected, params)
        records.append(rec)
        print(
            f"[{idx:02d}/{len(entries):02d}] {folder_label:<8} | {img_path.name:<24} | "
            f"Soll={str(expected):<5} | Ist={str(rec.result.is_glasses):<5} | "
            f"{rec.outcome_code:<2} | Score={rec.result.confidence_score:.3f} | "
            f"Ellipsen={len(rec.features.fitted_elipses)} | Linien={rec.hough_line_count}",
            flush=True,
        )

        if save_dir is not None:
            target_dir = save_dir / folder_label
            target_dir.mkdir(parents=True, exist_ok=True)
            fig = _build_dashboard_figure(rec, figsize=(18, 10))
            fig.savefig(target_dir / f"{img_path.stem}_dashboard.png", dpi=130)
            plt.close(fig)
            if rec.result.is_glasses and rec.result.canny_edge_map is not None:
                cv2.imwrite(
                    str(target_dir / f"{img_path.stem}_canny_overlay.png"),
                    rec.original_canny_overlay_bgr,
                )

    metrics = _compute_metrics(records)
    print("=" * 96)
    print(
        f"AUSWERTUNG: Gesamt={metrics.total} | TP={metrics.tp} TN={metrics.tn} "
        f"FP={metrics.fp} FN={metrics.fn} | "
        f"Accuracy={metrics.accuracy * 100:.1f}% | Precision={metrics.precision * 100:.1f}% | "
        f"Recall={metrics.recall * 100:.1f}% | F1={metrics.f1 * 100:.1f}%"
    )
    print("=" * 96)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        overview_fig = _build_overview_figure(records, metrics)
        overview_fig.savefig(save_dir / "batch_overview.png", dpi=150)
        plt.close(overview_fig)
        print(f"Dashboards & Übersicht gespeichert unter: {save_dir}")

    if show:
        app = TabbedPipelineVisualizer(records, metrics)
        app.run()

    return records, metrics


def run_visual_pipeline(
        image_path: Path,
        crop_rect: Optional[Tuple[int, int, int, int]] = None,
        use_hough_circles: bool = False,
        show: bool = True,
        save_path: Optional[Path] = None,
    ) -> PipelineRunRecord:
    """Einzelbild-Modus: verarbeitet genau ein Bild und zeigt es im Reiter-Visualizer."""
    params = VerificationParameters()
    if use_hough_circles:
        params.hough_verification.use_generalized_hough = True

    parent_name = image_path.parent.name.lower()
    expected = True if parent_name == "positive" else (False if parent_name == "negative" else None)
    rec = _process_single_image(image_path, image_path.parent.name, expected, params, crop_rect)

    print("=" * 80)
    print("PIPELINE TESTDURCHLAUF - AUSGABEPARAMETER")
    print("=" * 80)
    print(rec.summary_text)
    print("=" * 80)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig = _build_dashboard_figure(rec, figsize=(18, 10))
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"Visualizer-Dashboard gespeichert unter: {save_path}")
        if rec.result.is_glasses and rec.result.canny_edge_map is not None:
            overlay_path = save_path.with_name(f"{save_path.stem}_canny_overlay.png")
            cv2.imwrite(str(overlay_path), rec.original_canny_overlay_bgr)
            print(f"Originalbild + Canny-Overlay gespeichert unter: {overlay_path}")

    if show:
        metrics = _compute_metrics([rec])
        app = TabbedPipelineVisualizer([rec], metrics)
        app.run()

    return rec


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sequenzieller Testdurchlauf mit Reitersystem-Visualizer für Positiv-/Negativ-Ordner."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_RAW_INPUTS_DIR,
        help="Basisordner mit Unterordnern 'positive' und 'negative' (Standard: glasses_verrification/raw_inputs)",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional: Einzelbild-Modus statt Batch-Ordner",
    )
    parser.add_argument(
        "--crop",
        type=int,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
        default=None,
        help="Optionaler Bildausschnitt im Einzelbild-Modus (x y width height)",
    )
    parser.add_argument(
        "--use-hough-circles",
        action="store_true",
        help="Aktiviert HoughCircles-Fallback in der Hough-Verifikation",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Optionaler Zielordner zum Speichern aller Dashboards und der Batch-Übersicht",
    )
    parser.add_argument(
        "--save-path",
        type=Path,
        default=None,
        help="Optionaler Ausgabepfad für PNG im Einzelbild-Modus",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Deaktiviert die interaktive GUI-Anzeige (nur Konsole / Speichern)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.image is not None:
        crop_tuple = tuple(args.crop) if args.crop is not None else None
        run_visual_pipeline(
            image_path=args.image,
            crop_rect=crop_tuple,
            use_hough_circles=args.use_hough_circles,
            show=not args.no_show,
            save_path=args.save_path,
        )
    else:
        run_batch_pipeline(
            input_dir=args.input_dir,
            use_hough_circles=args.use_hough_circles,
            show=not args.no_show,
            save_dir=args.save_dir,
        )
