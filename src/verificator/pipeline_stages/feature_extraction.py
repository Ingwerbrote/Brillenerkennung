"""
Extraktion rotationsinvarianter, bügel- und schattenresistenter Kanten- und Konturmerkmale
aus einem binären Kantenbild.
"""

import math
from typing import List, Optional, Tuple
import cv2
import numpy as np

from src.models import ExtractedFeatures
from src.parameters import FeatureExtractionParameters

EllipseTuple = Tuple[Tuple[float, float], Tuple[float, float], float]


def _prepare_binary_edge_map(edge_map: np.ndarray) -> np.ndarray:
    """Validiert das Kantenbild und normalisiert es auf ein binäres 8-Bit-Graubild."""
    if edge_map is None or edge_map.size == 0:
        raise ValueError("edge_map darf nicht leer sein.")

    if edge_map.ndim == 3:
        gray = cv2.cvtColor(edge_map, cv2.COLOR_BGR2GRAY)
    elif edge_map.ndim == 2:
        gray = edge_map
    else:
        raise ValueError(f"edge_map muss 2D oder 3D sein, erhalten: {edge_map.ndim}D.")

    return np.where(gray > 0, 255, 0).astype(np.uint8)


def _contour_ellipse_fit_error(pts: np.ndarray, ellipse: EllipseTuple) -> float:
    """Mittlerer normierter radialer Abstand der Konturpunkte zur gefitteten Ellipse."""
    (cx, cy), (w, h), angle = ellipse
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    rad = math.radians(angle)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    xr = dx * cos_a + dy * sin_a
    yr = -dx * sin_a + dy * cos_a
    radial = np.sqrt((xr / max(0.5 * w, 1.0)) ** 2 + (yr / max(0.5 * h, 1.0)) ** 2)
    return float(np.mean(np.abs(radial - 1.0)))


def _ellipse_arc_coverage(pts: np.ndarray, ellipse: EllipseTuple, num_bins: int = 24) -> float:
    """Anteil der Winkel-Sektoren um den Ellipsenmittelpunkt, die durch Konturpunkte belegt sind."""
    (cx, cy), (w, h), angle = ellipse
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    rad = math.radians(angle)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    xr = (dx * cos_a + dy * sin_a) / max(0.5 * w, 1.0)
    yr = (-dx * sin_a + dy * cos_a) / max(0.5 * h, 1.0)
    angles = (np.arctan2(yr, xr) + math.pi) / (2.0 * math.pi) * num_bins
    bins = np.unique(np.clip(angles.astype(np.int32), 0, num_bins - 1))
    return len(bins) / float(num_bins)


def _ellipse_edge_support(
        ellipse: EllipseTuple,
        dist_map: np.ndarray,
        binary_edges: np.ndarray,
    ) -> float:
    """
    Bewertet den realen Canny-Kanten-Support der gefitteten Ellipse unter Prüfung
    von In-Bounds-Anteil (>= 80 %) und innerer Kantendichte (gegen dichte Schatten/Textur).
    """
    (cx, cy), (w, h), angle = ellipse
    img_h, img_w = binary_edges.shape[:2]
    poly = cv2.ellipse2Poly(
        center=(int(round(cx)), int(round(cy))),
        axes=(max(1, int(round(w * 0.5))), max(1, int(round(h * 0.5)))),
        angle=int(round(angle)),
        arcStart=0,
        arcEnd=360,
        delta=5,
    )
    if len(poly) == 0:
        return 0.0

    in_bounds = [(int(px), int(py)) for px, py in poly if 0 <= px < img_w and 0 <= py < img_h]
    if len(in_bounds) / float(len(poly)) < 0.80:
        return 0.0

    tol = max(2.8, 0.045 * 0.5 * (w + h))
    raw_support = sum(1 for px, py in in_bounds if dist_map[py, px] <= tol) / float(len(in_bounds))

    inner_axes = (int(round(w * 0.28)), int(round(h * 0.28)))
    if inner_axes[0] >= 3 and inner_axes[1] >= 3:
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.ellipse(mask, (int(round(cx)), int(round(cy))), inner_axes, float(angle), 0, 360, 255, -1)
        mask_area = int(np.count_nonzero(mask))
        if mask_area > 0:
            inner_density = int(np.count_nonzero(cv2.bitwise_and(binary_edges, mask))) / float(mask_area)
            if inner_density > 0.23:
                raw_support = max(0.0, raw_support - (inner_density - 0.23) / 0.16)

    return float(raw_support)


def _point_inside_ellipse(px: float, py: float, ellipse: EllipseTuple) -> bool:
    """Prüft, ob ein Punkt innerhalb einer Ellipse liegt."""
    (cx, cy), (w, h), angle = ellipse
    dx = px - cx
    dy = py - cy
    rad = math.radians(angle)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    xr = dx * cos_a + dy * sin_a
    yr = -dx * sin_a + dy * cos_a
    return (xr / max(0.5 * w, 1.0)) ** 2 + (yr / max(0.5 * h, 1.0)) ** 2 <= 1.0


def _order_points_as_contour(pts: np.ndarray, center: Tuple[float, float]) -> np.ndarray:
    """
    Ordnet zusammengeführte Bogenpunkte über Winkelsektoren zu einer glatten,
    überschneidungsfreien geschlossenen Kontur ohne Zickzack-Speichen.
    """
    cx, cy = center
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    angles = np.arctan2(dy, dx)
    radii = np.hypot(dx, dy)

    num_sectors = 64
    sector_idx = np.clip(((angles + math.pi) / (2.0 * math.pi) * num_sectors).astype(np.int32), 0, num_sectors - 1)
    ordered_pts: List[np.ndarray] = []
    for s in range(num_sectors):
        mask = sector_idx == s
        if not np.any(mask):
            continue
        sec_pts = pts[mask]
        sec_r = radii[mask]
        # Äußersten/repräsentativen Punkt im Sektor wählen, damit Innen-/Außenbögen nicht zickzacken
        best_i = int(np.argmax(sec_r))
        ordered_pts.append(sec_pts[best_i])

    if len(ordered_pts) < 5:
        order = np.argsort(angles)
        ordered = np.round(pts[order]).astype(np.int32)
        return ordered.reshape(-1, 1, 2)

    ordered = np.round(np.asarray(ordered_pts)).astype(np.int32)
    return ordered.reshape(-1, 1, 2)


def _build_straight_line_masks(binary_edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Erkennt lange gerade Segmente (typischerweise eingeklappte Bügel oder gerade
    Hintergrundkanten), um verschmolzene oder zerteilte Linsenränder freizulegen.
    """
    img_h, img_w = binary_edges.shape[:2]
    max_dim = max(img_h, img_w)
    min_len = max(26, int(0.13 * max_dim))

    lines = cv2.HoughLinesP(
        binary_edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=26,
        minLineLength=min_len,
        maxLineGap=5,
    )
    thin_mask = np.zeros_like(binary_edges)
    thick_mask = np.zeros_like(binary_edges)
    if lines is None or len(lines) == 0:
        return thin_mask, thick_mask

    dilated = cv2.dilate(binary_edges, np.ones((3, 3), dtype=np.uint8))
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        seg_len = math.hypot(x2 - x1, y2 - y1)
        num_samples = max(10, int(seg_len))
        xs = np.clip(np.round(np.linspace(x1, x2, num_samples)).astype(np.int32), 0, img_w - 1)
        ys = np.clip(np.round(np.linspace(y1, y2, num_samples)).astype(np.int32), 0, img_h - 1)
        if float(np.mean(dilated[ys, xs] > 0)) > 0.78:
            cv2.line(thin_mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 2)
            cv2.line(thick_mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 7)

    return thin_mask, thick_mask


def _extract_single_contour_features(
        contour: np.ndarray,
    ) -> Optional[Tuple[EllipseTuple, np.ndarray]]:
    """Berechnet Ellipse und Hu-Momente für eine einzelne gültige Kontur."""
    moments = cv2.moments(contour)
    if moments["m00"] <= 0.0:
        return None

    try:
        (cx, cy), (width, height), angle = cv2.fitEllipse(contour)
    except cv2.error:
        return None

    if not np.isfinite([cx, cy, width, height, angle]).all() or width <= 0.0 or height <= 0.0:
        return None

    hu_moments = cv2.HuMoments(moments).flatten()
    ellipse: EllipseTuple = ((float(cx), float(cy)), (float(width), float(height)), float(angle))
    return ellipse, hu_moments


def extract_edge_features(
        edge_map: np.ndarray,
        scale_factor: float,
        params: FeatureExtractionParameters
    ) -> ExtractedFeatures:
    """
    Extrahiert bereinigte Konturen, Ellipsen und Hu-Momente aus einem binären Kantenbild.
    Trennt durch Bügel zerteilte oder an Bügeln hängende Glasränder über Multi-Pass-
    Linienunterdrückung sowie Bogen-Zusammenführung und filtert Schatten-/Randartefakte heraus.

    Args:
        edge_map (np.ndarray): Das binäre Kantenbild.
        scale_factor (float): Der Skalierungsfaktor, der bei der Vorverarbeitung verwendet wurde.
        params (FeatureExtractionParameters): Die Parameter für die Merkmalserkennung.

    Returns:
        ExtractedFeatures: Ein Container mit den extrahierten Konturen, Elipsen und Momenten.
    """
    if scale_factor <= 0.0:
        raise ValueError("scale_factor muss größer als 0 sein.")
    if params is None:
        raise ValueError("params darf nicht None sein.")

    binary_edges = _prepare_binary_edge_map(edge_map)
    img_h, img_w = binary_edges.shape[:2]
    max_dim = max(img_h, img_w)
    image_area = float(img_h * img_w)
    min_area = params.min_contour_area_ratio * image_area
    max_area = params.max_contour_area_ratio * image_area
    # cv2.fitEllipse benötigt mindestens 5 Punkte
    min_points = max(5, params.min_contour_points)

    inv_edges = np.where(binary_edges > 0, 0, 255).astype(np.uint8)
    dist_map = cv2.distanceTransform(inv_edges, cv2.DIST_L2, 3)

    thin_line_mask, thick_line_mask = _build_straight_line_masks(binary_edges)
    edges_no_temples = cv2.bitwise_and(binary_edges, cv2.bitwise_not(thin_line_mask))

    contours_raw, _ = cv2.findContours(binary_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    contours_clean, _ = cv2.findContours(edges_no_temples, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    # (support, fit_err, ellipse_area, contour, ellipse, hu_moments)
    candidates: List[Tuple[float, float, float, np.ndarray, EllipseTuple, np.ndarray]] = []
    curved_fragments: List[np.ndarray] = []

    effective_max_area = min(max_area, 0.45 * image_area)
    frag_min_area = min(min_area, 0.004 * image_area)

    for contour_group in (contours_raw, contours_clean):
        for contour in contour_group:
            if len(contour) < min_points:
                continue

            _, _, bw, bh = cv2.boundingRect(contour)
            if max(bw, bh) > 0.65 * max_dim:
                continue

            area = float(cv2.contourArea(contour))
            pts_i = contour.reshape(-1, 2)

            if min_area <= area <= effective_max_area:
                extracted = _extract_single_contour_features(contour)
                if extracted is not None:
                    ellipse, hu_moments = extracted
                    (_, _), (ew, eh), _ = ellipse
                    aspect = max(ew, eh) / max(min(ew, eh), 1e-6)
                    if aspect <= 3.2 and max(ew, eh) <= 0.62 * max_dim:
                        pts_f = pts_i.astype(np.float64)
                        support = _ellipse_edge_support(ellipse, dist_map, binary_edges)
                        coverage = _ellipse_arc_coverage(pts_f, ellipse)
                        fit_err = _contour_ellipse_fit_error(pts_f, ellipse)
                        if support >= 0.60 and coverage >= 0.55 and fit_err <= 0.30:
                            candidates.append((support, fit_err, ew * eh, contour, ellipse, hu_moments))

            # Gekrümmte Bogenfragmente ohne gerade Bügelsegmente für Rekonstruktion sammeln
            if frag_min_area <= area <= effective_max_area:
                keep_mask = thick_line_mask[pts_i[:, 1], pts_i[:, 0]] == 0
                kept_pts = pts_i[keep_mask]
                if len(kept_pts) >= 14:
                    curved_fragments.append(kept_pts.astype(np.float64))

    # Bogen-Zusammenführung für durch Bügel zerteilte oder mit Bügeln verbundene Gläser
    for i in range(len(curved_fragments)):
        pts_a = curved_fragments[i]
        cent_a = pts_a.mean(axis=0)
        for j in range(i + 1, len(curved_fragments)):
            pts_b = curved_fragments[j]
            cent_b = pts_b.mean(axis=0)
            if math.hypot(cent_a[0] - cent_b[0], cent_a[1] - cent_b[1]) > 0.45 * max_dim:
                continue

            combined_pts = np.vstack([pts_a, pts_b])
            _, _, bw, bh = cv2.boundingRect(combined_pts.astype(np.int32))
            if max(bw, bh) > 0.58 * max_dim or min(bw, bh) < 15:
                continue

            try:
                (cx, cy), (ew, eh), ang = cv2.fitEllipse(combined_pts.astype(np.float32))
            except cv2.error:
                continue

            if not np.isfinite([cx, cy, ew, eh, ang]).all() or min(ew, eh) < 25.0:
                continue
            if max(ew, eh) > 0.58 * max_dim or (max(ew, eh) / min(ew, eh)) > 3.0:
                continue

            ellipse: EllipseTuple = ((float(cx), float(cy)), (float(ew), float(eh)), float(ang))
            support = _ellipse_edge_support(ellipse, dist_map, binary_edges)
            coverage = _ellipse_arc_coverage(combined_pts, ellipse)
            fit_err = _contour_ellipse_fit_error(combined_pts, ellipse)
            if support < 0.78 or coverage < 0.68 or fit_err > 0.18:
                continue

            ordered_contour = _order_points_as_contour(combined_pts, (float(cx), float(cy)))
            contour_area = float(cv2.contourArea(ordered_contour))
            if contour_area < min_area or contour_area > max_area:
                continue

            moments = cv2.moments(ordered_contour)
            if moments["m00"] <= 0.0:
                continue
            hu_moments = cv2.HuMoments(moments).flatten()
            candidates.append((support, fit_err, ew * eh, ordered_contour, ellipse, hu_moments))

    # Konzentrische und enthaltene Sub-Fragmente bereinigen:
    # Gut gestützte volle Glasfassungen (support >= 0.74) vor kleineren Fragmenten priorisieren
    candidates.sort(
        key=lambda item: (
            1 if item[0] >= 0.74 else 0,
            item[2] * max(0.3, 1.0 - item[1]) if item[0] >= 0.74 else item[0],
        ),
        reverse=True,
    )

    valid_contours: List[np.ndarray] = []
    fitted_ellipses: List[EllipseTuple] = []
    hu_moments_list: List[np.ndarray] = []

    for _, _, area, contour, ellipse, hu_moments in candidates:
        (cx, cy), (ew, eh), _ = ellipse
        diam = 0.5 * (ew + eh)

        is_redundant = False
        for kept_el in fitted_ellipses:
            (kcx, kcy), (kew, keh), _ = kept_el
            kdiam = 0.5 * (kew + keh)
            if math.hypot(cx - kcx, cy - kcy) < 0.45 * min(diam, kdiam):
                is_redundant = True
                break
            if area < 0.65 * (kew * keh) and _point_inside_ellipse(cx, cy, kept_el):
                is_redundant = True
                break

        if not is_redundant:
            valid_contours.append(contour)
            fitted_ellipses.append(ellipse)
            hu_moments_list.append(hu_moments)

    return ExtractedFeatures(
        contours=valid_contours,
        fitted_elipses=fitted_ellipses,
        hu_moments=hu_moments_list,
        scale_factor=float(scale_factor),
    )
