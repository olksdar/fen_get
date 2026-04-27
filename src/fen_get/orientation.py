from __future__ import annotations

import logging

import cv2
import numpy as np
import pytesseract

from .models import OcrHint, Orientation, OrientationDecision

logger = logging.getLogger(__name__)


def _ocr_hints(image_bgr: np.ndarray) -> list[OcrHint]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    out = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT, config="--psm 11")
    hints: list[OcrHint] = []
    for i, txt in enumerate(out["text"]):
        text = (txt or "").strip().lower()
        if not text:
            continue
        conf = float(out["conf"][i]) if out["conf"][i] not in ("", "-1") else 0.0
        x = float(out["left"][i] + out["width"][i] / 2)
        y = float(out["top"][i] + out["height"][i] / 2)
        hints.append(OcrHint(text=text, x=x, y=y, confidence=max(0.0, conf / 100.0)))
    return hints


def _infer_from_mesh_label(
    hints: list[OcrHint],
    x_lines: list[int] | None,
    y_lines: list[int] | None,
) -> OrientationDecision | None:
    if not x_lines or not y_lines or len(x_lines) != 9 or len(y_lines) != 9:
        return None

    # 4th diagonal square from center corner toward lower-left is [x0..x1, y7..y8].
    x_left = float(x_lines[0])
    y_top = float(y_lines[7])
    y_bottom = float(y_lines[8])
    y_center = 0.5 * (y_top + y_bottom)
    band_half_height = max(8.0, (y_bottom - y_top) * 0.7)
    left_margin = max(12.0, abs(x_lines[1] - x_lines[0]) * 1.2)

    rank_hints = [h for h in hints if h.text in {"1", "8"}]
    candidates = [
        h
        for h in rank_hints
        if (x_left - left_margin) <= h.x <= x_left and abs(h.y - y_center) <= band_half_height
    ]
    if not candidates:
        return None

    best = max(candidates, key=lambda h: h.confidence)
    logger.info(
        "Mesh orientation probe label=%s conf=%.2f at (%.1f, %.1f)",
        best.text,
        best.confidence,
        best.x,
        best.y,
    )
    if best.text == "1":
        return OrientationDecision(
            orientation=Orientation.WHITE_BOTTOM,
            confidence=min(0.98, 0.55 + best.confidence * 0.4),
            reason="Mesh rule: left label near target diagonal square is 1 -> a1",
        )

    return OrientationDecision(
        orientation=Orientation.BLACK_BOTTOM,
        confidence=min(0.98, 0.55 + best.confidence * 0.4),
        reason="Mesh rule: left label near target diagonal square is 8 -> h8",
    )


def infer_orientation(
    image_bgr: np.ndarray,
    x_lines: list[int] | None = None,
    y_lines: list[int] | None = None,
) -> OrientationDecision:
    try:
        hints = _ocr_hints(image_bgr)
    except Exception:
        return OrientationDecision(
            orientation=Orientation.WHITE_BOTTOM,
            confidence=0.2,
            reason="OCR unavailable; defaulting to white_bottom",
        )

    mesh_decision = _infer_from_mesh_label(hints, x_lines, y_lines)
    if mesh_decision is not None:
        return mesh_decision

    files = set("abcdefgh")
    ranks = set("12345678")
    h, _ = image_bgr.shape[:2]
    top_score = 0.0
    bottom_score = 0.0
    for hint in hints:
        if hint.text in files or hint.text in ranks:
            if hint.y < h / 2:
                top_score += hint.confidence
            else:
                bottom_score += hint.confidence

    if top_score == 0.0 and bottom_score == 0.0:
        return OrientationDecision(
            orientation=Orientation.WHITE_BOTTOM,
            confidence=0.25,
            reason="No coordinate labels recognized; defaulting to white_bottom",
        )

    # If labels are stronger near bottom edge, board is likely shown from white side.
    if bottom_score >= top_score:
        confidence = min(0.95, 0.5 + (bottom_score - top_score) * 0.5)
        return OrientationDecision(
            orientation=Orientation.WHITE_BOTTOM,
            confidence=confidence,
            reason="Detected coordinate labels near bottom edge",
        )

    confidence = min(0.95, 0.5 + (top_score - bottom_score) * 0.5)
    return OrientationDecision(
        orientation=Orientation.BLACK_BOTTOM,
        confidence=confidence,
        reason="Detected coordinate labels near top edge",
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
