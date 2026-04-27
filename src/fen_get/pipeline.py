from __future__ import annotations

import logging
from pathlib import Path

import cv2

from .board import detect_and_warp_board, detect_board_boundary, split_squares
from .fen import encode_board_to_fen
from .models import FenResult
from .orientation import infer_orientation, orient_squares
from .pieces import classify_squares

logger = logging.getLogger(__name__)


def _index_to_square(index: int) -> str:
    file_char = chr(ord("a") + (index % 8))
    rank = 8 - (index // 8)
    return f"{file_char}{rank}"


def _dump_squares(squares: list, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for i, square in enumerate(squares):
        square_name = _index_to_square(i)
        destination = output_dir / f"{square_name}.png"
        cv2.imwrite(str(destination), square)


def _dump_input_image(image_bgr, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "input_clipboard.png"), image_bgr)


def _dump_input_with_grid(image_bgr, corners, x_lines, y_lines, output_dir: Path) -> None:
    annotated = image_bgr.copy()
    h, w = annotated.shape[:2]
    if x_lines and y_lines:
        for x in x_lines:
            xx = int(max(0, min(w - 1, x)))
            cv2.line(annotated, (xx, 0), (xx, h - 1), (0, 0, 255), 1)
        for y in y_lines:
            yy = int(max(0, min(h - 1, y)))
            cv2.line(annotated, (0, yy), (w - 1, yy), (0, 0, 255), 1)
    else:
        for point in corners:
            x, y = int(point[0]), int(point[1])
            cv2.circle(annotated, (x, y), 3, (0, 0, 255), -1)
    cv2.imwrite(str(output_dir / "input_clipboard_corners.png"), annotated)


def image_to_fen(image_bgr, output_dir: str = "out") -> FenResult:
    logger.info("Starting image_to_fen pipeline")
    output_path = Path(output_dir)
    _dump_input_image(image_bgr, output_path)
    boundary = detect_board_boundary(image_bgr)
    logger.info(
        "Detected board boundary x=%d y=%d w=%d h=%d confidence=%.2f",
        boundary.x,
        boundary.y,
        boundary.width,
        boundary.height,
        boundary.confidence,
    )
    detection = detect_and_warp_board(image_bgr)
    _dump_input_with_grid(image_bgr, detection.corners, detection.x_lines, detection.y_lines, output_path)
    orientation_decision = infer_orientation(
        image_bgr,
        x_lines=detection.x_lines,
        y_lines=detection.y_lines,
    )

    squares = split_squares(detection.warped_board)
    oriented = orient_squares(squares, orientation_decision.orientation)
    _dump_squares(oriented, output_path)
    piece_classification = classify_squares(oriented)
    fen = encode_board_to_fen(piece_classification.board_symbols, side_to_move="w")
    uncertain_squares = [
        _index_to_square(i)
        for i, confidence in enumerate(piece_classification.square_confidences)
        if confidence < 0.45
    ]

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
        uncertain_squares=uncertain_squares,
        note=note,
    )
