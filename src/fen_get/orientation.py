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

    if not labels or len(labels) != 2:
        logger.warning("%s defaulting white_bottom: no labels", log_tag("orient_ocr_fail"))
        return default_orientation_decision

    # if the label with text 1 position y less then other label position, then orientation is 
    # black otherwise orientation is white,
    # confidence is average of the two label confidences
    # probe box position is the position of the fist label from the bottom
    probe_box_1 = labels[0].x, labels[0].y, labels[0].w, labels[0].h
    probe_box_2 = labels[1].x, labels[1].y, labels[1].w, labels[1].h
    probe_box = probe_box_1

    logger.debug("%s labels 0 is %s y is %d", log_tag("orient"), labels[0].text, labels[0].y)
    logger.debug("%s labels 1 is %s y is %d", log_tag("orient"), labels[1].text, labels[1].y)
    if labels[0].text == '1':
        if labels[0].y > labels[1].y:
            orientation = Orientation.WHITE_BOTTOM
        else:
            orientation = Orientation.BLACK_BOTTOM
            probe_box = probe_box_2
    elif labels[0].text == '8':
        if labels[0].y > labels[1].y:
            orientation = Orientation.BLACK_BOTTOM
        else:
            orientation = Orientation.WHITE_BOTTOM
            probe_box = probe_box_2
    else:
        logger.warning("%s defaulting white_bottom: no labels", log_tag("orient_ocr_fail"))
    logger.debug("%s orientation is %s", log_tag("orient"), orientation)

    return OrientationDecision(
        orientation=orientation,
        confidence=0.01*(labels[0].confidence + labels[1].confidence) / 2,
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
