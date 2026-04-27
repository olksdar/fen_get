from __future__ import annotations

import cv2
import numpy as np
import pytesseract

from .models import OcrHint, Orientation, OrientationDecision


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


def infer_orientation(image_bgr: np.ndarray) -> OrientationDecision:
    try:
        hints = _ocr_hints(image_bgr)
    except Exception:
        return OrientationDecision(
            orientation=Orientation.WHITE_BOTTOM,
            confidence=0.2,
            reason="OCR unavailable; defaulting to white_bottom",
        )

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
