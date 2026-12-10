"""
Erkennung verdeckter Strukturen per Hough-Transformation & Gesamtverifikation.
"""

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple
import cv2
import numpy as np

from src.models import ExtractedFeatures
from src.parameters import HoughVerificationParameters

NormalizedEllipse = Tuple[Tuple[float, float], Tuple[float, float], float]


@dataclass(frozen=True)
class _PairEvaluation:
    """Bewertungsergebnis für das beste Linsenpaar."""
    score: float
    idx_a: int
    idx_b: int
    size_ratio: float
    orientation_diff: float
    center_distance: float
    hu_similarity: float


@dataclass(frozen=True)
class _SymmetryEvaluation:
    """Ergebnis einer symmetriebasierten Hypothesenprüfung bei Teilverdeckung."""
    score: float
    anchor_idx: int
    mirrored_ellipse: NormalizedEllipse
    anchor_support: float
    mirror_support: float
    center_distance: float


@dataclass(frozen=True)
class HoughVerificationDetails:
    """Strukturierte Zusatzdaten der Verifikation (verifizierte Fassungen & Struktur-Linien)."""
    verified_lenses: Tuple[NormalizedEllipse, ...]
    reconstructed_indices: Tuple[int, ...]
    bridge_lines: np.ndarray
    structural_lines: np.ndarray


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


def _normalize_ellipse(raw_ellipse: Tuple) -> Optional[NormalizedEllipse]:
    """Normalisiert 2-Tupel- oder 3-Tupel-Ellipsen auf ((cx, cy), (w, h), angle)."""
    if len(raw_ellipse) == 3:
        (cx, cy), (w, h), angle = raw_ellipse
    elif len(raw_ellipse) == 2:
        (cx, cy), (w, h) = raw_ellipse
        angle = 0.0
    else:
        return None

    vals = [float(cx), float(cy), float(w), float(h), float(angle)]
    if not np.isfinite(vals).all() or vals[2] <= 0.0 or vals[3] <= 0.0:
        return None

    return (vals[0], vals[1]), (vals[2], vals[3]), vals[4]


def _circular_angle_diff_deg(angle_a: float, angle_b: float) -> float:
    """Berechnet den kleinsten Achsenwinkel-Unterschied modulo 180 Grad."""
    diff = abs(angle_a - angle_b) % 180.0
    return min(diff, 180.0 - diff)


def _compute_edge_distance_map(binary_edges: np.ndarray) -> Tuple[np.ndarray, float]:
    """Berechnet die euklidische Distanzkarte zum nächsten Kantenpixel sowie die Kantendichte."""
    inv_edges = np.where(binary_edges > 0, 0, 255).astype(np.uint8)
    dist_map = cv2.distanceTransform(inv_edges, cv2.DIST_L2, 3)
    edge_density = float(np.count_nonzero(binary_edges)) / float(binary_edges.size)
    return dist_map, edge_density


def _sample_ellipse_hit_rate(
        cx: float,
        cy: float,
        w: float,
        h: float,
        angle: float,
        dist_map: np.ndarray,
        tol_px: float,
        min_in_bounds_ratio: float = 0.80,
    ) -> Optional[float]:
    """Misst den Anteil der Ellipsen-Stützpunkte innerhalb von tol_px um eine Kante."""
    poly = cv2.ellipse2Poly(
        center=(int(round(cx)), int(round(cy))),
        axes=(max(1, int(round(w * 0.5))), max(1, int(round(h * 0.5)))),
        angle=int(round(angle)),
        arcStart=0,
        arcEnd=360,
        delta=5,
    )
    if len(poly) == 0:
        return None

    img_h, img_w = dist_map.shape[:2]
    in_bounds = [
        (int(px), int(py))
        for px, py in poly
        if 0 <= px < img_w and 0 <= py < img_h
    ]
    if len(in_bounds) / float(len(poly)) < min_in_bounds_ratio:
        return None

    hits = sum(1 for px, py in in_bounds if dist_map[py, px] <= tol_px)
    return hits / float(len(in_bounds))


def _ellipse_interior_edge_density(
        ellipse: NormalizedEllipse,
        binary_edges: np.ndarray,
    ) -> float:
    """Misst die reale Kantenpixeldichte im inneren 60%-Kernbereich der Ellipse."""
    (cx, cy), (w, h), angle = ellipse
    axes = (int(round(w * 0.30)), int(round(h * 0.30)))
    if axes[0] < 3 or axes[1] < 3:
        return 0.0

    img_h, img_w = binary_edges.shape[:2]
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.ellipse(
        mask,
        (int(round(cx)), int(round(cy))),
        axes,
        float(angle),
        0,
        360,
        255,
        -1,
    )
    interior_area = int(np.count_nonzero(mask))
    if interior_area == 0:
        return 0.0
    interior_hits = int(np.count_nonzero(cv2.bitwise_and(binary_edges, mask)))
    return interior_hits / float(interior_area)


def _contour_ellipse_fit_error(
        contour: Optional[np.ndarray],
        ellipse: NormalizedEllipse,
    ) -> Optional[float]:
    """
    Berechnet den mittleren normierten radialen Abstand der Konturpunkte zur gefitteten Ellipse.
    Niedrige Werte (~0.02-0.20) zeigen echte elliptische Linsen an, hohe Werte unregelmäßige
    Spiegelungen oder eckige Ausreißer.
    """
    if contour is None or len(contour) < 5:
        return None

    pts = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 5:
        return None

    (cx, cy), (w, h), angle = ellipse
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    rad = math.radians(angle)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    xr = dx * cos_a + dy * sin_a
    yr = -dx * sin_a + dy * cos_a
    semi_a = max(0.5 * w, 1.0)
    semi_b = max(0.5 * h, 1.0)
    radial_norm = np.sqrt((xr / semi_a) ** 2 + (yr / semi_b) ** 2)
    return float(np.mean(np.abs(radial_norm - 1.0)))


def _ellipse_edge_support(
        ellipse: NormalizedEllipse,
        dist_map: np.ndarray,
        edge_density: float,
        binary_edges: Optional[np.ndarray] = None,
    ) -> float:
    """
    Misst, welcher Anteil des Ellipsenumfangs auf realen Canny-Kanten liegt.
    Prüft zusätzlich In-Bounds-Anteil (>= 80 %), Innenbereich-Kantendichte und globale
    Kantendichte, damit Randartefakte und dichtes Hintergrundrauschen ausgeschlossen werden.
    """
    (cx, cy), (w, h), angle = ellipse
    avg_diam = 0.5 * (w + h)
    tol_px = max(3.0, 0.05 * avg_diam)

    raw_support = _sample_ellipse_hit_rate(cx, cy, w, h, angle, dist_map, tol_px)
    if raw_support is None:
        return 0.0

    # Innenbereich prüfen: bei vorhandenem Binärbild über reale Pixeldichte im 60%-Kern,
    # sodass einzelne Bügel-/Innenrand-Linien nicht fälschlich als Textur-Clutter gelten.
    if binary_edges is not None:
        inner_density = _ellipse_interior_edge_density(ellipse, binary_edges)
        excess_interior = max(0.0, inner_density - 0.16) / 0.18
    else:
        inner_hit_rate = 0.0
        if min(w, h) * 0.20 >= 3.0:
            inner_tol = min(tol_px, max(2.0, 0.12 * min(w, h)))
            inner_rate = _sample_ellipse_hit_rate(
                cx, cy, w * 0.40, h * 0.40, angle, dist_map, inner_tol, min_in_bounds_ratio=0.50
            )
            if inner_rate is not None:
                inner_hit_rate = inner_rate
        excess_interior = max(0.0, inner_hit_rate - 0.30) / 0.70

    random_hit_prob = (
        1.0 - (1.0 - min(edge_density, 0.99)) ** (math.pi * tol_px * tol_px)
        if edge_density > 0.16
        else 0.0
    )
    clutter_penalty = max(excess_interior, random_hit_prob)
    return float(max(0.0, raw_support - clutter_penalty))


def _deduplicate_ellipses(
        ellipses: Sequence[NormalizedEllipse],
        hu_moments: Sequence[np.ndarray],
        dist_map: np.ndarray,
        edge_density: float,
        binary_edges: Optional[np.ndarray] = None,
        contours: Optional[Sequence[Optional[np.ndarray]]] = None,
        max_aspect_ratio: Optional[float] = None,
        max_fit_error: Optional[float] = None,
    ) -> Tuple[List[NormalizedEllipse], List[Optional[np.ndarray]], List[float], List[Optional[float]]]:
    """
    Filtert unplausible Kandidaten (Aspect-Ratio, Kontur-Fit-Qualität) und fasst nahezu
    konzentrische Ellipsen zu einem jeweils aussagekräftigsten Repräsentanten zusammen.
    """
    if not ellipses:
        return [], [], [], []

    candidates: List[Tuple[float, float, NormalizedEllipse, Optional[np.ndarray], Optional[float]]] = []
    for idx, ellipse in enumerate(ellipses):
        (w, h) = ellipse[1]
        aspect = max(w, h) / max(min(w, h), 1e-6)
        if max_aspect_ratio is not None and aspect > max_aspect_ratio:
            continue

        contour = contours[idx] if contours is not None and idx < len(contours) else None
        fit_error = _contour_ellipse_fit_error(contour, ellipse)
        if max_fit_error is not None and fit_error is not None and fit_error > max_fit_error:
            continue

        support = _ellipse_edge_support(ellipse, dist_map, edge_density, binary_edges=binary_edges)
        area = w * h
        hu = hu_moments[idx] if idx < len(hu_moments) else None
        candidates.append((support, area, ellipse, hu, fit_error))

    candidates.sort(key=lambda item: (round(item[0], 3), item[1]), reverse=True)

    kept_ellipses: List[NormalizedEllipse] = []
    kept_hu: List[Optional[np.ndarray]] = []
    kept_supports: List[float] = []
    kept_fit_errors: List[Optional[float]] = []

    for support, _, ellipse, hu, fit_error in candidates:
        (cx, cy), (w, h), _ = ellipse
        diam = 0.5 * (w + h)
        is_concentric_dup = False
        for (k_cx, k_cy), (k_w, k_h), _ in kept_ellipses:
            k_diam = 0.5 * (k_w + k_h)
            center_dist = math.hypot(cx - k_cx, cy - k_cy)
            if center_dist < 0.45 * min(diam, k_diam):
                is_concentric_dup = True
                break
        if not is_concentric_dup:
            kept_ellipses.append(ellipse)
            kept_hu.append(hu)
            kept_supports.append(support)
            kept_fit_errors.append(fit_error)

    return kept_ellipses, kept_hu, kept_supports, kept_fit_errors


def _hu_similarity_score(hu_a: Optional[np.ndarray], hu_b: Optional[np.ndarray]) -> float:
    """Berechnet einen normierten Ähnlichkeitswert [0, 1] aus zwei Hu-Moment-Vektoren."""
    if hu_a is None or hu_b is None or hu_a.size != 7 or hu_b.size != 7:
        return 0.5  # Neutralwert, falls keine Hu-Momente vorliegen

    def _log_hu(vec: np.ndarray) -> np.ndarray:
        safe = np.where(np.abs(vec) > 1e-12, vec, 1e-12)
        return -np.sign(safe) * np.log10(np.abs(safe))

    dist = float(np.linalg.norm(_log_hu(hu_a) - _log_hu(hu_b)))
    return float(math.exp(-dist / 4.0))


def _evaluate_ellipse_pair(
        ellipses: Sequence[NormalizedEllipse],
        hu_moments: Sequence[Optional[np.ndarray]],
        params: HoughVerificationParameters,
        image_shape: Tuple[int, int],
        supports: Optional[Sequence[float]] = None,
        fit_errors: Optional[Sequence[Optional[float]]] = None,
    ) -> Optional[_PairEvaluation]:
    """Sucht das geometrisch plausibelste Linsenpaar aus den extrahierten Ellipsen."""
    if len(ellipses) < 2:
        return None

    max_ratio = max(1.01, float(params.max_lens_size_ratio))
    max_aspect = max(1.2, float(getattr(params, "max_lens_aspect_ratio", 3.2)))
    min_support = max(0.0, float(getattr(params, "min_pair_edge_support", 0.50)))
    max_orient_diff = max(1.0, float(params.max_orientation_diff))
    img_diag = math.hypot(image_shape[1], image_shape[0])

    best: Optional[_PairEvaluation] = None

    for i in range(len(ellipses)):
        if supports is not None and i < len(supports) and supports[i] < min_support:
            continue
        (cx_a, cy_a), (w_a, h_a), ang_a = ellipses[i]
        aspect_a = max(w_a, h_a) / max(min(w_a, h_a), 1e-6)
        if aspect_a > max_aspect:
            continue
        area_a = w_a * h_a
        diam_a = 0.5 * (w_a + h_a)

        for j in range(i + 1, len(ellipses)):
            if supports is not None and j < len(supports) and supports[j] < min_support:
                continue
            (cx_b, cy_b), (w_b, h_b), ang_b = ellipses[j]
            aspect_b = max(w_b, h_b) / max(min(w_b, h_b), 1e-6)
            if aspect_b > max_aspect:
                continue
            area_b = w_b * h_b
            diam_b = 0.5 * (w_b + h_b)

            # Konzentrische Konturen (z. B. Innen-/Außenrand desselben Glases) ausschließen
            center_dist = math.hypot(cx_b - cx_a, cy_b - cy_a)
            avg_diam = 0.5 * (diam_a + diam_b)
            if center_dist < 0.6 * avg_diam:
                continue

            size_ratio = max(area_a, area_b) / max(min(area_a, area_b), 1e-6)
            if size_ratio > max_ratio:
                continue

            orient_diff = _circular_angle_diff_deg(ang_a, ang_b)
            # Bei nahezu kreisförmigen Gläsern ist der Ellipsenwinkel instabil; dort milder bewerten
            is_near_circle = aspect_a < 1.15 and aspect_b < 1.15
            if not is_near_circle and orient_diff > max_orient_diff:
                continue

            # Geometrie zwischen Ellipsen-Hauptachse und Paar-Verbindungsachse prüfen
            pair_axis_deg = math.degrees(math.atan2(cy_b - cy_a, cx_b - cx_a)) % 180.0
            maj_a_deg = (ang_a - 90.0) % 180.0
            maj_b_deg = (ang_b - 90.0) % 180.0
            maj_pair_diff_a = _circular_angle_diff_deg(maj_a_deg, pair_axis_deg)
            maj_pair_diff_b = _circular_angle_diff_deg(maj_b_deg, pair_axis_deg)

            # Zwei längliche Balken senkrecht übereinander (z. B. Skalenfenster + Streifen) ausschließen
            if aspect_a > 2.2 and aspect_b > 2.2 and min(maj_pair_diff_a, maj_pair_diff_b) > 65.0:
                continue

            # 1. Größenähnlichkeit
            size_score = 1.0 - min(1.0, (size_ratio - 1.0) / (max_ratio - 1.0))

            # 2. Orientierungs- und Achsen-Ausrichtung (horizontal oder entlang der eigenen Linsenachse)
            orient_score = 1.0 if is_near_circle else (1.0 - min(1.0, orient_diff / max_orient_diff))
            pair_tilt_norm = min(pair_axis_deg, 180.0 - pair_axis_deg)
            horiz_tilt_score = 1.0 - min(1.0, pair_tilt_norm / max(max_orient_diff * 1.5, 35.0))
            if aspect_a >= 1.35 and aspect_b >= 1.35:
                avg_maj_diff = 0.5 * (maj_pair_diff_a + maj_pair_diff_b)
                axis_align_score = 1.0 - min(1.0, avg_maj_diff / 40.0)
                tilt_score = max(horiz_tilt_score, 0.90 * axis_align_score)
            else:
                tilt_score = horiz_tilt_score

            # 3. Abstandsplausibilität (Steg zwischen Gläsern, weder überlappend noch extrem weit)
            rel_dist = center_dist / max(avg_diam, 1e-6)
            if 0.9 <= rel_dist <= 3.2:
                spacing_score = 1.0
            elif rel_dist < 0.9:
                spacing_score = max(0.0, (rel_dist - 0.6) / 0.3)
            else:
                spacing_score = max(0.0, 1.0 - (rel_dist - 3.2) / 2.5)

            # Spanne im Crop leicht berücksichtigen, um winzige Zufallspaare abzuwerten
            span_score = min(1.0, center_dist / max(0.25 * img_diag, 1.0))

            hu_a = hu_moments[i] if i < len(hu_moments) else None
            hu_b = hu_moments[j] if j < len(hu_moments) else None
            hu_score = _hu_similarity_score(hu_a, hu_b)

            # Kontur-Fit-Qualität (Elliptizität) einbeziehen, falls Konturdaten vorliegen
            fit_err_a = fit_errors[i] if fit_errors is not None and i < len(fit_errors) else None
            fit_err_b = fit_errors[j] if fit_errors is not None and j < len(fit_errors) else None
            fit_vals = [fe for fe in (fit_err_a, fit_err_b) if fe is not None]
            if fit_vals:
                avg_fit_err = sum(fit_vals) / float(len(fit_vals))
                fit_quality = 1.0 - min(1.0, avg_fit_err / 0.45)
            else:
                fit_quality = 0.85

            total_score = (
                0.28 * size_score
                + 0.19 * orient_score
                + 0.14 * tilt_score
                + 0.19 * spacing_score
                + 0.10 * hu_score
                + 0.05 * span_score
                + 0.05 * fit_quality
            )

            if best is None or total_score > best.score:
                best = _PairEvaluation(
                    score=float(total_score),
                    idx_a=i,
                    idx_b=j,
                    size_ratio=float(size_ratio),
                    orientation_diff=float(orient_diff),
                    center_distance=float(center_dist),
                    hu_similarity=float(hu_score),
                )

    return best


def _detect_hough_circle_ellipses(
        binary_edges: np.ndarray,
        existing_ellipses: Sequence[NormalizedEllipse],
    ) -> List[NormalizedEllipse]:
    """Ergänzt Linsenkandidaten per HoughCircles bei stark fragmentierten Konturen."""
    blurred = cv2.GaussianBlur(binary_edges, (5, 5), 1.2)
    min_dim = min(binary_edges.shape[:2])
    min_radius = max(8, int(0.06 * min_dim))
    max_radius = max(min_radius + 4, int(0.45 * min_dim))

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(12, int(0.15 * min_dim)),
        param1=100,
        param2=24,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        return []

    recovered: List[NormalizedEllipse] = []
    for x, y, r in circles[0]:
        cx, cy, diam = float(x), float(y), float(2.0 * r)
        # Duplikate zu bereits gefundenen Ellipsen vermeiden
        is_duplicate = any(
            math.hypot(cx - ex_c[0], cy - ex_c[1]) < 0.35 * diam
            for ex_c, _, _ in existing_ellipses
        )
        if not is_duplicate:
            recovered.append(((cx, cy), (diam, diam), 0.0))
    return recovered


def _is_segment_on_ellipse_rim(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        ellipses: Sequence[NormalizedEllipse],
    ) -> bool:
    """Prüft, ob ein Segment lediglich als Sehne/Tangente auf einem Linsenrand liegt."""
    if not ellipses:
        return False

    xs = np.linspace(x1, x2, 11)
    ys = np.linspace(y1, y2, 11)
    for (cx, cy), (w, h), angle in ellipses:
        rad = math.radians(angle)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        dx = xs - cx
        dy = ys - cy
        xr = dx * cos_a + dy * sin_a
        yr = -dx * sin_a + dy * cos_a
        semi_a = max(0.5 * w, 1.0)
        semi_b = max(0.5 * h, 1.0)
        radial_err = np.abs(np.sqrt((xr / semi_a) ** 2 + (yr / semi_b) ** 2) - 1.0)
        if float(np.mean(radial_err <= 0.16)) >= 0.65:
            return True
    return False


def _deduplicate_segments(segments: Sequence[Tuple[int, int, int, int]]) -> np.ndarray:
    """Fasst nahezu kollineare, nah beieinanderliegende Segmente zu einem Repräsentanten zusammen."""
    if not segments:
        return np.empty((0, 4), dtype=np.int32)

    ordered = sorted(
        segments,
        key=lambda s: math.hypot(s[2] - s[0], s[3] - s[1]),
        reverse=True,
    )
    kept: List[Tuple[int, int, int, int]] = []
    for x1, y1, x2, y2 in ordered:
        mx = 0.5 * (x1 + x2)
        my = 0.5 * (y1 + y2)
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
        seg_len = math.hypot(x2 - x1, y2 - y1)
        is_dup = False
        for kx1, ky1, kx2, ky2 in kept:
            kmx = 0.5 * (kx1 + kx2)
            kmy = 0.5 * (ky1 + ky2)
            kang = math.degrees(math.atan2(ky2 - ky1, kx2 - kx1)) % 180.0
            klen = math.hypot(kx2 - kx1, ky2 - ky1)
            if (
                _circular_angle_diff_deg(ang, kang) <= 10.0
                and math.hypot(mx - kmx, my - kmy) <= 0.35 * max(seg_len, klen, 10.0)
            ):
                is_dup = True
                break
        if not is_dup:
            kept.append((x1, y1, x2, y2))

    return np.asarray(kept, dtype=np.int32)


def _extract_hough_segments(
        binary_edges: np.ndarray,
        params: HoughVerificationParameters,
        ellipses: Optional[Sequence[NormalizedEllipse]] = None,
    ) -> np.ndarray:
    """
    Führt cv2.HoughLinesP aus, filtert auf echte gerade Struktursegmente
    (hoher gerader Kantensupport, keine gebogenen Linsenrand-Sehnen) und dedupliziert.
    """
    img_h, img_w = binary_edges.shape[:2]
    min_len = max(14, min(int(params.min_line_length), 20))
    max_gap = min(int(params.max_line_gap), 5)

    lines = cv2.HoughLinesP(
        binary_edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=max(1, min(int(params.hough_lines_threshold), 24)),
        minLineLength=min_len,
        maxLineGap=max(0, max_gap),
    )
    if lines is None or len(lines) == 0:
        return np.empty((0, 4), dtype=np.int32)

    dilated = cv2.dilate(binary_edges, np.ones((3, 3), dtype=np.uint8))
    valid_segments: List[Tuple[int, int, int, int]] = []

    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        seg_len = math.hypot(x2 - x1, y2 - y1)
        if seg_len < min_len:
            continue
        num_samples = max(10, int(seg_len))
        xs = np.clip(np.round(np.linspace(x1, x2, num_samples)).astype(np.int32), 0, img_w - 1)
        ys = np.clip(np.round(np.linspace(y1, y2, num_samples)).astype(np.int32), 0, img_h - 1)
        straight_hit = float(np.mean(dilated[ys, xs] > 0))
        if straight_hit < 0.72:
            continue
        if ellipses and _is_segment_on_ellipse_rim(x1, y1, x2, y2, ellipses):
            continue
        valid_segments.append((int(x1), int(y1), int(x2), int(y2)))

    return _deduplicate_segments(valid_segments)


def _classify_segments_for_pair(
        segments: np.ndarray,
        ellipse_a: NormalizedEllipse,
        ellipse_b: NormalizedEllipse,
        center_distance: float,
        params: HoughVerificationParameters,
    ) -> Tuple[float, int, np.ndarray, np.ndarray]:
    """Klassifiziert und bewertet echte Struktur-Linien (Steg, Rahmen, Bügel) für ein Linsenpaar."""
    line_count = len(segments)
    empty_segs = np.empty((0, 4), dtype=np.int32)
    if line_count == 0:
        return 0.0, 0, empty_segs, empty_segs

    (cx_a, cy_a), _, _ = ellipse_a
    (cx_b, cy_b), _, _ = ellipse_b

    pair_mid_x = 0.5 * (cx_a + cx_b)
    pair_mid_y = 0.5 * (cy_a + cy_b)
    pair_angle = math.degrees(math.atan2(cy_b - cy_a, cx_b - cx_a))

    bridge_list: List[Tuple[int, int, int, int]] = []
    structural_list: List[Tuple[int, int, int, int]] = []
    aligned_frame_hits = 0
    temple_hits = 0

    for x1, y1, x2, y2 in segments:
        seg_mid_x = 0.5 * (x1 + x2)
        seg_mid_y = 0.5 * (y1 + y2)
        seg_angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        angle_diff = _circular_angle_diff_deg(seg_angle, pair_angle)

        dist_to_bridge = math.hypot(seg_mid_x - pair_mid_x, seg_mid_y - pair_mid_y)
        if dist_to_bridge <= 0.75 * center_distance and angle_diff <= max(28.0, params.max_orientation_diff):
            bridge_list.append((int(x1), int(y1), int(x2), int(y2)))
            structural_list.append((int(x1), int(y1), int(x2), int(y2)))
        elif angle_diff <= max(20.0, params.max_orientation_diff):
            aligned_frame_hits += 1
            structural_list.append((int(x1), int(y1), int(x2), int(y2)))
        elif dist_to_bridge >= 0.45 * center_distance and angle_diff >= 35.0:
            temple_hits += 1
            structural_list.append((int(x1), int(y1), int(x2), int(y2)))

    bridge_hits = len(bridge_list)
    base_presence = min(1.0, line_count / 3.0) * 0.25
    bridge_score = 0.45 if bridge_hits >= 1 else 0.0
    frame_score = 0.15 if aligned_frame_hits >= 1 else 0.0
    temple_score = 0.15 if temple_hits >= 1 else 0.0

    hough_score = min(1.0, base_presence + bridge_score + frame_score + temple_score)
    bridge_arr = np.asarray(bridge_list, dtype=np.int32) if bridge_list else empty_segs
    structural_arr = np.asarray(structural_list, dtype=np.int32) if structural_list else empty_segs
    return float(hough_score), bridge_hits, bridge_arr, structural_arr


def _score_segments_for_pair(
        segments: np.ndarray,
        ellipse_a: NormalizedEllipse,
        ellipse_b: NormalizedEllipse,
        center_distance: float,
        params: HoughVerificationParameters,
    ) -> Tuple[float, int, int]:
    """Bewertet Hough-Linien relativ zu einem gegebenen Linsenpaar (Steg, Rahmen, Bügel)."""
    hough_score, bridge_hits, _, _ = _classify_segments_for_pair(
        segments=segments,
        ellipse_a=ellipse_a,
        ellipse_b=ellipse_b,
        center_distance=center_distance,
        params=params,
    )
    return hough_score, bridge_hits, len(segments)


def _dominant_hough_orientations(segments: np.ndarray, top_k: int = 2) -> List[float]:
    """Ermittelt die längengewichteten dominanten Orientierungen (0..180°) der Hough-Segmente."""
    if len(segments) == 0:
        return []

    bins = np.zeros(36, dtype=np.float64)  # 5°-Raster
    for x1, y1, x2, y2 in segments:
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = math.hypot(dx, dy)
        if length <= 1.0:
            continue
        ang = math.degrees(math.atan2(dy, dx)) % 180.0
        bin_idx = int(ang // 5.0) % 36
        bins[bin_idx] += length

    if float(bins.max()) <= 0.0:
        return []

    peaks: List[float] = []
    for bin_idx in np.argsort(bins)[::-1]:
        if bins[bin_idx] <= 0.0:
            break
        deg = (float(bin_idx) + 0.5) * 5.0
        if all(_circular_angle_diff_deg(deg, existing) >= 20.0 for existing in peaks):
            peaks.append(deg)
            if len(peaks) >= top_k:
                break
    return peaks


def _evaluate_symmetry_recovery(
        ellipses: Sequence[NormalizedEllipse],
        supports: Sequence[float],
        dist_map: np.ndarray,
        edge_density: float,
        segments: np.ndarray,
        params: HoughVerificationParameters,
        binary_edges: Optional[np.ndarray] = None,
    ) -> Optional[_SymmetryEvaluation]:
    """
    Prüft bei Teilverdeckung oder zerteilter Zweitlinse, ob die Spiegelprojektion
    einer starken Ankerlinse entlang ihrer Hauptachsen (rotationsinvariant) sowie der
    dominanten Hough-Rahmenorientierung und leichter Perspektiv-Skalierung hohen
    Kanten-Support + Stegbezug hat.
    """
    if not ellipses or len(segments) == 0:
        return None

    img_h, img_w = dist_map.shape[:2]
    max_img_dim = max(img_w, img_h)
    max_aspect = min(3.0, float(getattr(params, "max_lens_aspect_ratio", 3.2)))
    max_tilt = min(24.0, max(12.0, float(params.max_orientation_diff)))
    hough_axes = _dominant_hough_orientations(segments, top_k=2)
    best_sym: Optional[_SymmetryEvaluation] = None

    dist_factors = (1.15, 1.30, 1.45, 1.60, 1.80, 2.00, 2.25)
    fan_offsets = (0.0, -12.0, 12.0, -24.0, 24.0)
    perspective_scales = (1.0, 0.85, 1.15)

    for idx, anchor in enumerate(ellipses):
        anchor_support = supports[idx]
        (cx, cy), (w, h), ang = anchor
        avg_diam = 0.5 * (w + h)
        aspect = max(w, h) / max(min(w, h), 1e-6)

        if anchor_support < 0.62 or aspect > max_aspect:
            continue
        if avg_diam < 0.10 * max_img_dim or max(w, h) > 0.58 * max_img_dim:
            continue

        # Basis-Projektionsachsen: beide Hauptachsen der Anker-Ellipse + dominante Hough-Achsen
        base_axes: List[float] = [ang % 180.0, (ang + 90.0) % 180.0]
        if aspect < 1.25:
            base_axes.append(0.0)
        base_axes.extend(hough_axes)

        dedup_axes: List[float] = []
        for ax in base_axes:
            if all(_circular_angle_diff_deg(ax, prev) >= 12.0 for prev in dedup_axes):
                dedup_axes.append(ax)

        # Fächer um jede Basisachse aufbauen und nahe Duplikate vermeiden
        proj_candidates: List[Tuple[float, float]] = []  # (proj_deg_mod180, abs_fan_offset)
        for base_ax in dedup_axes:
            for offset in fan_offsets:
                if abs(offset) > max_tilt:
                    continue
                proj_deg = (base_ax + offset) % 180.0
                if all(_circular_angle_diff_deg(proj_deg, prev_deg) >= 6.0 for prev_deg, _ in proj_candidates):
                    proj_candidates.append((proj_deg, abs(offset)))

        rad_anchor = math.radians(ang)

        for proj_deg, fan_offset in proj_candidates:
            rad_proj = math.radians(proj_deg)
            ux = math.cos(rad_proj)
            uy = math.sin(rad_proj)

            # Projektionsdurchmesser der Anker-Ellipse entlang der aktuellen Suchachse
            rel_rad = rad_proj - rad_anchor
            proj_span = math.hypot(w * math.cos(rel_rad), h * math.sin(rel_rad))
            eff_span = max(proj_span, 0.75 * avg_diam)

            for direction in (-1.0, 1.0):
                dir_ux = direction * ux
                dir_uy = direction * uy

                for factor in dist_factors:
                    step_dist = factor * eff_span
                    if step_dist < 1.05 * avg_diam:
                        continue
                    cand_cx = cx + dir_ux * step_dist
                    cand_cy = cy + dir_uy * step_dist

                    if not (0.05 * img_w <= cand_cx <= 0.95 * img_w and 0.05 * img_h <= cand_cy <= 0.95 * img_h):
                        continue

                    mirror_ref_ang = (2.0 * proj_deg - ang) % 180.0
                    candidate_angles = (
                        (ang, mirror_ref_ang)
                        if _circular_angle_diff_deg(ang, mirror_ref_ang) >= 5.0
                        else (ang,)
                    )

                    for scale in perspective_scales:
                        cand_w = w * scale
                        cand_h = h * scale
                        for cand_ang in candidate_angles:
                            mirrored: NormalizedEllipse = ((cand_cx, cand_cy), (cand_w, cand_h), cand_ang)
                            mirror_support = _ellipse_edge_support(
                                mirrored, dist_map, edge_density, binary_edges=binary_edges
                            )
                            if mirror_support < 0.58:
                                continue

                            hough_score, bridge_hits, _ = _score_segments_for_pair(
                                segments=segments,
                                ellipse_a=anchor,
                                ellipse_b=mirrored,
                                center_distance=step_dist,
                                params=params,
                            )
                            if bridge_hits < 1:
                                continue

                            tilt_score = 1.0 - min(1.0, fan_offset / max(max_tilt, 1.0))
                            scale_factor_bonus = 1.0 if abs(scale - 1.0) < 1e-3 else 0.93
                            # Vollständige Ankerlinsen (moderate Exzentrizität & Größe) gegenüber schmalen Teil-Sicheln bevorzugen
                            anchor_shape_bonus = 1.0 if (aspect <= 2.2 and avg_diam >= 0.22 * max_img_dim) else 0.88
                            pair_sym_score = (
                                0.42 * anchor_support
                                + 0.43 * mirror_support
                                + 0.15 * tilt_score
                            ) * scale_factor_bonus * anchor_shape_bonus
                            combined = float(np.clip(0.65 * pair_sym_score + 0.35 * hough_score, 0.0, 1.0))

                            if best_sym is None or combined > best_sym.score:
                                best_sym = _SymmetryEvaluation(
                                    score=combined,
                                    anchor_idx=idx,
                                    mirrored_ellipse=mirrored,
                                    anchor_support=float(anchor_support),
                                    mirror_support=float(mirror_support),
                                    center_distance=float(step_dist),
                                )

    return best_sym


def verify_hough_features_detailed(
        edge_map: np.ndarray,
        edge_features: ExtractedFeatures,
        params: HoughVerificationParameters
    ) -> tuple[bool, float, str, HoughVerificationDetails]:
    """
    Wie verify_hough_features, liefert jedoch zusätzlich die verifizierten Gläserfassungen
    sowie die gefilterten strukturellen Hough-Linien (Steg, Rahmen, Bügel) zurück.
    """
    if edge_features is None:
        raise ValueError("edge_features darf nicht None sein.")
    if params is None:
        raise ValueError("params darf nicht None sein.")

    binary_edges = _prepare_binary_edge_map(edge_map)
    threshold = float(
        getattr(params, "verrification_thereshold", getattr(params, "verification_threshold", 0.65))
    )

    raw_ellipses: List[NormalizedEllipse] = []
    raw_hu: List[Optional[np.ndarray]] = []
    raw_contours: List[Optional[np.ndarray]] = []
    for idx, raw_ellipse in enumerate(edge_features.fitted_elipses):
        norm = _normalize_ellipse(raw_ellipse)
        if norm is None:
            continue
        raw_ellipses.append(norm)
        raw_hu.append(edge_features.hu_moments[idx] if idx < len(edge_features.hu_moments) else None)
        raw_contours.append(edge_features.contours[idx] if idx < len(edge_features.contours) else None)

    used_hough_circles = False
    if getattr(params, "use_generalized_hough", False) and len(raw_ellipses) < 2:
        extra_ellipses = _detect_hough_circle_ellipses(binary_edges, raw_ellipses)
        if extra_ellipses:
            used_hough_circles = True
            raw_ellipses.extend(extra_ellipses)
            raw_hu.extend([None] * len(extra_ellipses))
            raw_contours.extend([None] * len(extra_ellipses))

    dist_map, edge_density = _compute_edge_distance_map(binary_edges)
    max_aspect = float(getattr(params, "max_lens_aspect_ratio", 3.2))
    max_fit_error = float(getattr(params, "max_contour_fit_error", 0.36))
    ellipses, hu_moments, supports, fit_errors = _deduplicate_ellipses(
        raw_ellipses,
        raw_hu,
        dist_map,
        edge_density,
        binary_edges=binary_edges,
        contours=raw_contours,
        max_aspect_ratio=max_aspect,
        max_fit_error=max_fit_error,
    )

    segments = _extract_hough_segments(binary_edges, params, ellipses=ellipses)
    line_count = len(segments)
    empty_segs = np.empty((0, 4), dtype=np.int32)

    best_pair = _evaluate_ellipse_pair(
        ellipses=ellipses,
        hu_moments=hu_moments,
        params=params,
        image_shape=binary_edges.shape,
        supports=supports,
        fit_errors=fit_errors,
    )

    best_pair_score = 0.0
    best_pair_hough = 0.0
    best_pair_bridge = empty_segs
    best_pair_struct = empty_segs
    if best_pair is not None:
        best_pair_hough, _, best_pair_bridge, best_pair_struct = _classify_segments_for_pair(
            segments=segments,
            ellipse_a=ellipses[best_pair.idx_a],
            ellipse_b=ellipses[best_pair.idx_b],
            center_distance=best_pair.center_distance,
            params=params,
        )
        best_pair_score = float(np.clip(0.65 * best_pair.score + 0.35 * best_pair_hough, 0.0, 1.0))

    # Symmetrie-Prüfung bei Teilverdeckung oder stark gestörter Zweitkontur
    sym_eval: Optional[_SymmetryEvaluation] = None
    if best_pair is None or best_pair_score < max(threshold, 0.72):
        sym_eval = _evaluate_symmetry_recovery(
            ellipses=ellipses,
            supports=supports,
            dist_map=dist_map,
            edge_density=edge_density,
            segments=segments,
            params=params,
            binary_edges=binary_edges,
        )

    if sym_eval is not None and sym_eval.score > best_pair_score:
        confidence_score = sym_eval.score
        is_glasses = confidence_score >= threshold
        status = "Brille verifiziert" if is_glasses else "Keine Brille"
        extra_note = ", HoughCircles ergänzt" if used_hough_circles else ""
        anchor_el = ellipses[sym_eval.anchor_idx]
        _, _, sym_bridge, sym_struct = _classify_segments_for_pair(
            segments=segments,
            ellipse_a=anchor_el,
            ellipse_b=sym_eval.mirrored_ellipse,
            center_distance=sym_eval.center_distance,
            params=params,
        )
        notes = (
            f"{status} (Score: {confidence_score:.2f}, Schwelle: {threshold:.2f}; "
            f"Symmetrie-Rekonstruktion aktiv: Anker-Support={sym_eval.anchor_support:.2f}, "
            f"Spiegel-Support={sym_eval.mirror_support:.2f}, Struktur-Linien: {len(sym_struct)}{extra_note})."
        )
        details = HoughVerificationDetails(
            verified_lenses=(anchor_el, sym_eval.mirrored_ellipse) if is_glasses else (),
            reconstructed_indices=(1,) if is_glasses else (),
            bridge_lines=sym_bridge,
            structural_lines=sym_struct,
        )
        return is_glasses, confidence_score, notes, details

    if best_pair is not None:
        is_glasses = best_pair_score >= threshold
        status = "Brille verifiziert" if is_glasses else "Keine Brille"
        extra_note = ", HoughCircles ergänzt" if used_hough_circles else ""
        notes = (
            f"{status} (Score: {best_pair_score:.2f}, Schwelle: {threshold:.2f}; "
            f"Paar-Score: {best_pair.score:.2f}, Größenverhältnis: {best_pair.size_ratio:.2f}, "
            f"Winkeldiff: {best_pair.orientation_diff:.1f}°, Struktur-Linien: {len(best_pair_struct)}{extra_note})."
        )
        details = HoughVerificationDetails(
            verified_lenses=(ellipses[best_pair.idx_a], ellipses[best_pair.idx_b]) if is_glasses else (),
            reconstructed_indices=(),
            bridge_lines=best_pair_bridge,
            structural_lines=best_pair_struct,
        )
        return is_glasses, best_pair_score, notes, details

    if len(ellipses) == 1:
        fallback_hough = min(0.65, 0.25 + 0.1 * min(line_count, 4)) if line_count > 0 else 0.0
        confidence_score = float(np.clip(0.25 + 0.35 * fallback_hough, 0.0, 0.55))
        is_glasses = confidence_score >= threshold
        notes = (
            f"{'Brille verifiziert' if is_glasses else 'Keine Brille'} "
            f"(Score: {confidence_score:.2f}, Schwelle: {threshold:.2f}; "
            f"nur 1 Linsenkandidat gefunden, Struktur-Linien: {line_count})."
        )
        details = HoughVerificationDetails(
            verified_lenses=(),
            reconstructed_indices=(),
            bridge_lines=empty_segs,
            structural_lines=segments,
        )
        return is_glasses, confidence_score, notes, details

    if line_count > 0:
        fallback_hough = min(0.3, 0.05 * line_count)
        confidence_score = float(np.clip(0.30 * fallback_hough, 0.0, 0.30))
        is_glasses = confidence_score >= threshold
        notes = (
            f"{'Brille verifiziert' if is_glasses else 'Keine Brille'} "
            f"(Score: {confidence_score:.2f}, Schwelle: {threshold:.2f}; "
            f"kein Linsenpaar, nur {line_count} Struktur-Linien erkannt)."
        )
        details = HoughVerificationDetails(
            verified_lenses=(),
            reconstructed_indices=(),
            bridge_lines=empty_segs,
            structural_lines=segments,
        )
        return is_glasses, confidence_score, notes, details

    if len(ellipses) >= 2:
        notes = (
            f"Keine Brille (Score: 0.00, Schwelle: {threshold:.2f}; "
            f"kein geometrisch plausibles Linsenpaar unter {len(ellipses)} Kandidaten, "
            f"Struktur-Linien: {line_count})."
        )
        return False, 0.0, notes, HoughVerificationDetails(
            verified_lenses=(),
            reconstructed_indices=(),
            bridge_lines=empty_segs,
            structural_lines=segments,
        )

    empty_details = HoughVerificationDetails(
        verified_lenses=(),
        reconstructed_indices=(),
        bridge_lines=empty_segs,
        structural_lines=empty_segs,
    )
    return False, 0.0, "Keine ausreichenden Kontur- oder Hough-Merkmale erkannt.", empty_details


def verify_hough_features(
        edge_map: np.ndarray,
        edge_features: ExtractedFeatures,
        params: HoughVerificationParameters
    ) -> tuple[bool, float, str]:
    """
    Kombiniert Kantenmerkmale und Hough-Transformationen, um verdeckte Teile zu überbrücken
    und die Einzelteile zu einer plausiblen Brillen-Gesamtform zusammenzufügen.

    Args:
        edge_map (np.ndarray): Das binäre Kantenbild.
        edge_features (ExtractedFeatures): Die extrahierten Kantenmerkmale.
        params (HoughVerificationParameters): Die Parameter für die Hough-Verifikation.

    Returns:
        Tuple[bool, float, str]: Ein Tupel bestehend aus:
            - bool: True, wenn der Score den Schwellwert erreicht.
            - float: Die Verifikationsbewertung.
            - str: Eine Beschreibung des Verifikationsergebnisses.
    """
    is_glasses, confidence_score, notes, _ = verify_hough_features_detailed(
        edge_map=edge_map,
        edge_features=edge_features,
        params=params,
    )
    return is_glasses, confidence_score, notes


# Alias für Abwärtskompatibilität mit verificator.py
verify_with_hough_transform = verify_hough_features
