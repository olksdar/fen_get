from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

import cv2
import numpy as np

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
    confidence = min(1.0, max(0.1, variation / 60.0))
    return occupied, confidence


def _infer_piece_type(rank: int) -> str:
    # Heuristic fallback: assume standard setup if piece type cannot be inferred.
    if rank in (1, 6):
        return "P"
    if rank in (0, 7):
        return "R"
    return "P"


def classify_squares(
    squares: list[np.ndarray],
    data_dir: str = "data",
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
        lm_piece, lm_score = _best_lightmap_piece(square, lightmaps)
        if lm_piece is not None:
            symbols.append(lm_piece)
            confs.append(min(0.99, 0.6 * occ_conf + 0.4 * lm_score))
            continue
        rank = idx // 8
        base_piece = _infer_piece_type(rank)
        symbols.append(base_piece)
        confs.append(min(0.85, occ_conf))

    return PieceClassification(
        board_symbols=symbols,
        confidence=float(sum(confs) / len(confs)) if confs else 0.0,
        square_confidences=confs,
    )
