from __future__ import annotations

import logging

import cv2
import numpy as np
import pytesseract

from .logging_utils import log_tag
from .models import OcrHint, Orientation, OrientationDecision

logger = logging.getLogger(__name__)


def _find_labels(image_bgr: np.ndarray, targets, probe_box: tuple[int, int, int, int]) -> list[OcrHint]:
    x1, y1, x2, y2 = probe_box
    h, w = image_bgr.shape[:2]
    x1 = max(0, min(w - 1, x1))
    x2 = max(x1 + 1, min(w, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(y1 + 1, min(h, y2))

    logger.debug("%s runningin box=(%d,%d,%d,%d)", log_tag("ocr"), x1, y1, x2, y2)
    portion = image_bgr[y1:y2, x1:x2]
    portion = cv2.bitwise_not(portion)
    data = pytesseract.image_to_data(portion, 
                                    output_type=pytesseract.Output.DICT, 
                                    config="--psm 6 --oem 3")

    results = []
    n_boxes = len(data['level'])
    for i in range(n_boxes):
        text = data['text'][i].strip().lower()
        conf = data['conf'][i]

        if text in targets and conf >= 50:
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            results.append(OcrHint(text, x, y, w, h, conf))

    return results


def _orientation_from_label(label: OcrHint, y_axis: list[int]) -> Orientation | None:
    if len(y_axis) != 9:
        return None
    if label.text not in ("1", "8"):
        return None
    y_center = float(label.y) + float(label.h) / 2.0
    board_mid = (float(y_axis[0]) + float(y_axis[-1])) / 2.0
    is_bottom_half = y_center > board_mid
    if label.text == "1":
        return Orientation.WHITE_BOTTOM if is_bottom_half else Orientation.BLACK_BOTTOM
    return Orientation.BLACK_BOTTOM if is_bottom_half else Orientation.WHITE_BOTTOM


def decide_side(labels: list[OcrHint], x_axis: list[int], y_axis: list[int]) -> Orientation | None:
    """
    Decide board side from OCR labels.

    - One label: use that label's position.
    - Two labels: decide from first label, verify with second.
      If second contradicts, return None.
    """
    _ = x_axis  # kept for API symmetry / future checks
    first = _orientation_from_label(labels[0], y_axis)
    if first is None:
        return None
    if len(labels) == 1:
        return first
    second = _orientation_from_label(labels[1], y_axis)
    if second is not None and second != first:
        return None
    return first


def infer_orientation(
    image_bgr: np.ndarray,
    x_lines: list[int] | None = None,
    y_lines: list[int] | None = None,
) -> OrientationDecision:

    logger.debug("%s inferring orientation", log_tag("orient"))
    default_orientation_decision = OrientationDecision(
            orientation=Orientation.WHITE_BOTTOM,
            confidence=0.2,
            reason="Defaulting to white_bottom",
            )

    if not x_lines or not y_lines or len(x_lines) != 9 or len(y_lines) != 9:
        logger.warning("%s mesh lines unavailable; cannot build probe region", log_tag("orient_mesh_skip"))
        return default_orientation_decision
    probe_box = (0, 0, int(max(1.0, float(x_lines[0]))), int(image_bgr.shape[0]))

    try:
        labels = _find_labels(image_bgr,targets=['1', '8'], probe_box=probe_box)
    except Exception as exc:
        logger.warning("%s defaulting white_bottom: %s", log_tag("orient_ocr_fail"), exc)
        return default_orientation_decision

    logger.debug("%s found %d labels", log_tag("orient"), len(labels))
    if not labels:
        logger.warning("%s defaulting white_bottom: no labels found", log_tag("orient_ocr_fail"))
        return default_orientation_decision

    orientation = decide_side(labels, x_lines, y_lines)
    if orientation is None:
        logger.warning("%s defaulting white_bottom: contradictory/invalid labels", log_tag("orient_ocr_fail"))
        return default_orientation_decision

    probe_box = (labels[0].x, labels[0].y, labels[0].w, labels[0].h)
    confidence = float(sum(l.confidence for l in labels) / (100.0 * len(labels)))
    logger.debug("%s orientation is %s", log_tag("orient"), orientation)
    return OrientationDecision(
        orientation=orientation,
        confidence=confidence,
        reason="OCR success",
        probe_box=probe_box,
    )
    


def orient_squares(squares: list[np.ndarray], orientation: Orientation) -> list[np.ndarray]:
    if orientation == Orientation.WHITE_BOTTOM:
        return squares
    mapped = [None] * 64
    for idx, sq in enumerate(squares):
        rank = idx // 8
        file = idx % 8
        flipped = (7 - rank) * 8 + (7 - file)
        mapped[flipped] = sq
    return mapped  # type: ignore[return-value]
