from __future__ import annotations

from .board import detect_and_warp_board, split_squares
from .fen import encode_board_to_fen
from .models import FenResult
from .orientation import infer_orientation, orient_squares
from .pieces import classify_squares


def image_to_fen(image_bgr) -> FenResult:
    detection = detect_and_warp_board(image_bgr)
    orientation_decision = infer_orientation(image_bgr)

    squares = split_squares(detection.warped_board)
    oriented = orient_squares(squares, orientation_decision.orientation)
    piece_classification = classify_squares(oriented)
    fen = encode_board_to_fen(piece_classification.board_symbols, side_to_move="w")

    note = None
    if (
        detection.confidence < 0.35
        or orientation_decision.confidence < 0.35
        or piece_classification.confidence < 0.35
    ):
        note = "Low confidence parse; verify board orientation and piece mapping."

    return FenResult(
        fen=fen,
        orientation=orientation_decision.orientation,
        board_confidence=detection.confidence,
        orientation_confidence=orientation_decision.confidence,
        piece_confidence=piece_classification.confidence,
        note=note,
    )
