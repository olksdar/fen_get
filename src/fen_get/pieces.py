from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PIECES = ["P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]


@dataclass
class PieceClassification:
    board_symbols: list[str]
    confidence: float
    square_confidences: list[float]


def _square_occupancy(square_bgr: np.ndarray) -> tuple[bool, float]:
    gray = cv2.cvtColor(square_bgr, cv2.COLOR_BGR2GRAY)
    center = gray[gray.shape[0] // 4 : 3 * gray.shape[0] // 4, gray.shape[1] // 4 : 3 * gray.shape[1] // 4]
    variation = float(np.std(center))
    occupied = variation > 18.0
    confidence = min(1.0, max(0.1, variation / 60.0))
    return occupied, confidence


def _piece_color(square_bgr: np.ndarray) -> str:
    hsv = cv2.cvtColor(square_bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    center = v[v.shape[0] // 4 : 3 * v.shape[0] // 4, v.shape[1] // 4 : 3 * v.shape[1] // 4]
    border = np.concatenate(
        [v[: v.shape[0] // 6, :].ravel(), v[-v.shape[0] // 6 :, :].ravel(), v[:, : v.shape[1] // 6].ravel(), v[:, -v.shape[1] // 6 :].ravel()]
    )
    return "white" if float(np.mean(center)) > float(np.mean(border)) else "black"


def _infer_piece_type(rank: int) -> str:
    # Heuristic fallback: assume standard setup if piece type cannot be inferred.
    if rank in (1, 6):
        return "P"
    if rank in (0, 7):
        return "R"
    return "P"


def classify_squares(squares: list[np.ndarray]) -> PieceClassification:
    symbols: list[str] = []
    confs: list[float] = []
    for idx, square in enumerate(squares):
        occupied, occ_conf = _square_occupancy(square)
        if not occupied:
            symbols.append("")
            confs.append(occ_conf)
            continue
        rank = idx // 8
        base_piece = _infer_piece_type(rank)
        side = _piece_color(square)
        symbol = base_piece.upper() if side == "white" else base_piece.lower()
        symbols.append(symbol)
        confs.append(min(0.85, occ_conf))

    return PieceClassification(
        board_symbols=symbols,
        confidence=float(sum(confs) / len(confs)) if confs else 0.0,
        square_confidences=confs,
    )
