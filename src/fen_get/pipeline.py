from __future__ import annotations

import logging
from pathlib import Path

import cv2

from .board import detect_and_warp_board, split_squares
from .fen import encode_board_to_fen
from .logging_utils import log_tag
from .models import FenResult, OrientationDecision
from .orientation import infer_orientation, orient_squares, Orientation
from .pieces import classify_squares, save_initial_piece_dataset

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


def _dump_input_with_grid(image_bgr, corners, x_lines, y_lines, probe_box, output_dir: Path) -> None:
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
    if probe_box is not None:
        x1, y1, x2, y2 = probe_box
        x1 = max(0, min(w - 1, x1))
        x2 = max(x1 + 1, min(w, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(y1 + 1, min(h, y2))
        cv2.rectangle(annotated, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 0), 2)
    else:
        logger.warning("%s missing; green rectangle not drawn", log_tag("probe_draw"))
    cv2.imwrite(str(output_dir / "input_clipboard_corners.png"), annotated)


def image_to_fen(
    image_bgr,
    output_dir: str = "out",
    save_initial_maps: bool = False,
    data_dir: str = "data",
    shape_color_n: int = 16,
    shape_brightness_threshold: float = 128.0,
    force_side: str | None = None,
) -> FenResult:
    logger.info("%s image_to_fen", log_tag("pipeline_start"))
    output_path = Path(output_dir)
    _dump_input_image(image_bgr, output_path)
    detection = detect_and_warp_board(image_bgr)
    if force_side is None:
        orientation_decision = infer_orientation(
            image_bgr,
            x_lines=detection.x_lines,
            y_lines=detection.y_lines,
        )
    else:
        forced_orientation = Orientation.WHITE_BOTTOM if force_side == "white" else Orientation.BLACK_BOTTOM
        orientation_decision = OrientationDecision(
            orientation=forced_orientation,
            confidence=1.0,
            reason=f"Forced side via CLI: {force_side}",
            probe_box=None,
        )
        logger.info("%s forced orientation side=%s", log_tag("orient_override"), force_side)
    _dump_input_with_grid(
        image_bgr,
        detection.corners,
        detection.x_lines,
        detection.y_lines,
        orientation_decision.probe_box,
        output_path,
    )

    squares = split_squares(detection.warped_board)
    oriented = orient_squares(squares, orientation_decision.orientation)
    _dump_squares(oriented, output_path)
    if save_initial_maps:
        saved = save_initial_piece_dataset(oriented, data_dir=data_dir)
        logger.info("%s saved initial piece dataset in %s counts=%s", log_tag("data_export"), data_dir, saved)
    piece_classification = classify_squares(
        oriented,
        data_dir=data_dir,
        shape_color_n=shape_color_n,
        shape_brightness_threshold=shape_brightness_threshold,
    )
    fen = encode_board_to_fen(piece_classification.board_symbols, side_to_move= "b" if orientation_decision.orientation == Orientation.BLACK_BOTTOM else "w")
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
