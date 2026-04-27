from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

import cv2
import numpy as np

from .logging_utils import log_tag

PIECES = ["P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]
logger = logging.getLogger(__name__)


@dataclass
class PieceClassification:
    board_symbols: list[str]
    confidence: float
    square_confidences: list[float]


def _initial_piece_index_map() -> dict[str, list[int]]:
    # Squares are in a8..h1 order.
    return {
        "r": [0, 7],
        "n": [1, 6],
        "b": [2, 5],
        "q": [3],
        "k": [4],
        "p": list(range(8, 16)),
        "P": list(range(48, 56)),
        "R": [56, 63],
        "N": [57, 62],
        "B": [58, 61],
        "Q": [59],
        "K": [60],
    }


def _piece_lightmap(square_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(square_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    margin_h = max(1, gray.shape[0] // 8)
    margin_w = max(1, gray.shape[1] // 8)
    border = np.concatenate(
        [
            gray[:margin_h, :].ravel(),
            gray[-margin_h:, :].ravel(),
            gray[:, :margin_w].ravel(),
            gray[:, -margin_w:].ravel(),
        ]
    )
    bg = float(np.median(border))
    diff = np.abs(gray - bg)
    return cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def save_initial_piece_dataset(squares: list[np.ndarray], data_dir: str = "data") -> dict[str, int]:
    if len(squares) != 64:
        raise ValueError("Expected 64 squares for initial piece dataset export.")

    root = Path(data_dir)
    samples_dir = root / "samples"
    lightmaps_dir = root / "lightmaps"
    samples_dir.mkdir(parents=True, exist_ok=True)
    lightmaps_dir.mkdir(parents=True, exist_ok=True)

    index_map = _initial_piece_index_map()
    saved_counts: dict[str, int] = {}

    for piece, indices in index_map.items():
        piece_dir = samples_dir / piece
        piece_dir.mkdir(parents=True, exist_ok=True)
        maps: list[np.ndarray] = []
        for n, idx in enumerate(indices, start=1):
            square = squares[idx]
            cv2.imwrite(str(piece_dir / f"{piece}_{n:02d}.png"), square)
            maps.append(_piece_lightmap(square))
        if maps:
            avg_map = np.mean(np.stack(maps, axis=0), axis=0).astype(np.uint8)
            cv2.imwrite(str(lightmaps_dir / f"{piece}_lightmap.png"), avg_map)
        saved_counts[piece] = len(indices)
    return saved_counts


def _load_lightmaps(data_dir: str) -> dict[str, np.ndarray]:
    lightmaps_dir = Path(data_dir) / "lightmaps"
    loaded: dict[str, np.ndarray] = {}
    if not lightmaps_dir.exists():
        return loaded
    for piece in PIECES:
        path = lightmaps_dir / f"{piece}_lightmap.png"
        if not path.exists():
            continue
        lm = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if lm is not None:
            loaded[piece] = lm
    return loaded


def _best_lightmap_piece(square_bgr: np.ndarray, lightmaps: dict[str, np.ndarray]) -> tuple[str | None, float]:
    if not lightmaps:
        return None, 0.0
    sq_map = _piece_lightmap(square_bgr)
    best_piece = None
    best_score = -1.0
    for piece, lm in lightmaps.items():
        resized = cv2.resize(lm, (sq_map.shape[1], sq_map.shape[0]), interpolation=cv2.INTER_LINEAR)
        diff = cv2.absdiff(sq_map, resized)
        mean_diff = float(np.mean(diff))
        intensity_score = max(0.0, 1.0 - (mean_diff / 255.0))

        _, sq_mask = cv2.threshold(sq_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, lm_mask = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        intersection = float(np.count_nonzero((sq_mask > 0) & (lm_mask > 0)))
        union = float(np.count_nonzero((sq_mask > 0) | (lm_mask > 0)))
        overlap_score = intersection / union if union > 0 else 0.0

        score = 0.6 * overlap_score + 0.4 * intensity_score
        if score > best_score:
            best_score = score
            best_piece = piece
    return best_piece, best_score


def _square_occupancy(square_bgr: np.ndarray) -> tuple[bool, float]:
    gray = cv2.cvtColor(square_bgr, cv2.COLOR_BGR2GRAY)
    center = gray[gray.shape[0] // 4 : 3 * gray.shape[0] // 4, gray.shape[1] // 4 : 3 * gray.shape[1] // 4]
    variation = float(np.std(center))
    occupied = variation > 18.0
    if occupied:
        # Stronger center texture => more like a piece; used with lightmap score when occupied.
        confidence = min(1.0, max(0.1, variation / 60.0))
    else:
        # Flat center => confident empty. Do not reuse variation/60 (caps at 0.3 for empties),
        # or the mean over 64 squares looks ~0.33 and flags false "low piece confidence".
        confidence = min(1.0, max(0.55, 1.0 - variation / 40.0))
    return occupied, confidence


def _infer_piece_type(rank: int) -> str:
    # Heuristic fallback: assume standard setup if piece type cannot be inferred.
    if rank in (1, 6):
        return "P"
    if rank in (0, 7):
        return "R"
    return "P"


def _square_algebraic(idx: int) -> str:
    file_char = chr(ord("a") + (idx % 8))
    rank = 8 - (idx // 8)
    return f"{file_char}{rank}"


def _interior_mask_from_lightmap(lm_gray: np.ndarray, height: int, width: int) -> np.ndarray:
    resized = cv2.resize(lm_gray, (width, height), interpolation=cv2.INTER_LINEAR)
    _, binary = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def _deep_interior_mask(silhouette_mask: np.ndarray, piece_type_upper: str) -> tuple[np.ndarray, int, int]:
    """
    Restrict sampling to pixels far from the silhouette edge.

    Crowns (queen) and thin parts pull the mean toward board/background; the
    distance transform keeps the thick stem / body where material brightness is stable.
    """
    m = (silhouette_mask > 0).astype(np.uint8)
    raw_px = int(m.sum())
    if raw_px == 0:
        return silhouette_mask, 0, 0

    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    dmax = float(np.max(dist))
    if dmax <= 0:
        return silhouette_mask, raw_px, raw_px

    h, w = m.shape
    scale = float(min(h, w))
    # Queen: require deeper inset (drop narrow crown tips); other pieces slightly milder.
    if piece_type_upper == "Q":
        frac_of_peak = 0.26
        floor_px = max(1.8, 0.028 * scale)
    elif piece_type_upper in ("K", "B", "N"):
        frac_of_peak = 0.18
        floor_px = max(1.35, 0.022 * scale)
    else:
        frac_of_peak = 0.12
        floor_px = max(1.0, 0.018 * scale)

    thr = max(floor_px, frac_of_peak * dmax)
    deep = (dist >= thr).astype(np.uint8) * 255
    deep_px = int(np.count_nonzero(deep))

    if deep_px < 6:
        thr_loose = max(0.55, 0.055 * dmax, 0.09 * scale)
        deep = (dist >= thr_loose).astype(np.uint8) * 255
        deep_px = int(np.count_nonzero(deep))

    if deep_px == 0:
        return silhouette_mask, raw_px, raw_px

    return deep, raw_px, deep_px


def _sample_interior_brightness(
    gray: np.ndarray,
    mask: np.ndarray,
    n_samples: int,
) -> tuple[np.ndarray, int]:
    """Return (brightness values at up to n_samples interior points, total mask pixels)."""
    ys, xs = np.where(mask > 0)
    total = int(len(ys))
    if total == 0:
        return np.array([], dtype=np.float32), 0
    n = min(max(1, n_samples), total)
    if n < total:
        pick = np.linspace(0, total - 1, n, dtype=int)
        ys, xs = ys[pick], xs[pick]
    vals = gray[ys, xs].astype(np.float32)
    return vals, total


def _fen_letter_for_color(piece_type_upper: str, is_black: bool) -> str:
    u = piece_type_upper.upper()
    return u.lower() if is_black else u


def _detect_piece_color_from_shape(
    square_bgr: np.ndarray,
    shape_template_key: str,
    lightmaps: dict[str, np.ndarray],
    n_samples: int,
    brightness_threshold: float,
    square_name: str,
    matched_lightmap_piece: str | None,
) -> tuple[str, str, str]:
    """
    Infer piece color from brightness samples inside the piece silhouette.

    Uses a deep-interior mask (distance from edge) so complex shapes (queen crown)
    do not dominate; decision uses median brightness (robust to outliers).

    Returns (fen_char, color_label 'black'|'white', detection_mode).
    """
    gray = cv2.cvtColor(square_bgr, cv2.COLOR_BGR2GRAY)
    piece_type_upper = (matched_lightmap_piece or shape_template_key).upper()
    interior_budget = n_samples

    if shape_template_key in lightmaps:
        silhouette = _interior_mask_from_lightmap(
            lightmaps[shape_template_key], gray.shape[0], gray.shape[1]
        )
        mask, silhouette_pixels, deep_pixels = _deep_interior_mask(silhouette, piece_type_upper)
        # Queens benefit from more samples on the (smaller) deep-interior region.
        interior_budget = max(n_samples, 28) if piece_type_upper == "Q" else n_samples
        vals, mask_pixels = _sample_interior_brightness(gray, mask, interior_budget)
        mode = "shape_template_deep_interior"
        if vals.size == 0:
            logger.warning(
                "%s piece_color square=%s shape_key=%s mode=%s empty_mask; defaulting white",
                log_tag("PIECE_COLOR"),
                square_name,
                shape_template_key,
                mode,
            )
            return _fen_letter_for_color(piece_type_upper, False), "white", mode
    else:
        h, w = gray.shape[:2]
        y0, y1 = h // 4, 3 * h // 4
        x0, x1 = w // 4, 3 * w // 4
        patch = gray[y0:y1, x0:x1]
        vals = patch.reshape(-1).astype(np.float32)
        mask_pixels = int(vals.size)
        n = min(max(1, n_samples), mask_pixels)
        if vals.size > n:
            pick = np.linspace(0, vals.size - 1, n, dtype=int)
            vals = vals[pick]
        silhouette_pixels = mask_pixels
        deep_pixels = mask_pixels

    mean_b = float(np.mean(vals)) if vals.size else 0.0
    median_b = float(np.median(vals)) if vals.size else 0.0
    p25 = float(np.percentile(vals, 25)) if vals.size else 0.0
    p75 = float(np.percentile(vals, 75)) if vals.size else 0.0
    # Median resists bright crown tips / holes skewing the queen (and similar shapes).
    is_black = median_b < brightness_threshold
    color_label = "black" if is_black else "white"
    fen_char = _fen_letter_for_color(piece_type_upper, is_black)
    sample_list = [round(float(v), 2) for v in vals.tolist()]
    logger.debug(
        "%s piece_color square=%s matched_lightmap_piece=%s shape_template_key=%s "
        "piece_type=%s brightness_threshold=%.1f n_requested=%d interior_sample_budget=%d n_used=%d "
        "silhouette_pixels=%d deep_interior_pixels=%d sample_mask_pixels=%d "
        "sample_brightness=%s mean_brightness=%.2f median_brightness=%.2f p25=%.2f p75=%.2f "
        "detected_color=%s fen_char=%s mode=%s",
        log_tag("PIECE_COLOR"),
        square_name,
        matched_lightmap_piece,
        shape_template_key,
        piece_type_upper,
        brightness_threshold,
        n_samples,
        interior_budget,
        int(vals.size),
        silhouette_pixels,
        deep_pixels,
        mask_pixels,
        sample_list,
        mean_b,
        median_b,
        p25,
        p75,
        color_label,
        fen_char,
        mode,
    )
    return fen_char, color_label, mode


def classify_squares(
    squares: list[np.ndarray],
    data_dir: str = "data",
    shape_color_n: int = 16,
    shape_brightness_threshold: float = 128.0,
) -> PieceClassification:
    lightmaps = _load_lightmaps(data_dir)
    symbols: list[str] = []
    confs: list[float] = []
    for idx, square in enumerate(squares):
        occupied, occ_conf = _square_occupancy(square)
        if not occupied:
            symbols.append("")
            confs.append(occ_conf)
            continue
        sq_name = _square_algebraic(idx)
        lm_piece, lm_score = _best_lightmap_piece(square, lightmaps)
        if lm_piece is not None:
            fen_char, _color, _mode = _detect_piece_color_from_shape(
                square,
                lm_piece,
                lightmaps,
                shape_color_n,
                shape_brightness_threshold,
                sq_name,
                lm_piece,
            )
            symbols.append(fen_char)
            confs.append(min(0.99, 0.6 * occ_conf + 0.4 * lm_score))
            continue
        rank = idx // 8
        base_piece = _infer_piece_type(rank)
        fen_char, _color, _mode = _detect_piece_color_from_shape(
            square,
            base_piece,
            lightmaps,
            shape_color_n,
            shape_brightness_threshold,
            sq_name,
            None,
        )
        symbols.append(fen_char)
        confs.append(min(0.85, occ_conf))

    return PieceClassification(
        board_symbols=symbols,
        confidence=float(sum(confs) / len(confs)) if confs else 0.0,
        square_confidences=confs,
    )
