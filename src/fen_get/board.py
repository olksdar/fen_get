from __future__ import annotations

import cv2
import numpy as np

from .models import BoardDetection


def _order_points(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]  # top-left
    ordered[2] = pts[np.argmax(s)]  # bottom-right
    ordered[1] = pts[np.argmin(diff)]  # top-right
    ordered[3] = pts[np.argmax(diff)]  # bottom-left
    return ordered


def detect_and_warp_board(image_bgr: np.ndarray, size: int = 800) -> BoardDetection:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = gray.shape
    image_area = float(height * width)

    best_quad = None
    best_score = 0.0
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4:
            continue
        area = cv2.contourArea(approx)
        if area < image_area * 0.15:
            continue
        rect = cv2.minAreaRect(approx)
        rect_w, rect_h = rect[1]
        if rect_h == 0 or rect_w == 0:
            continue
        aspect = max(rect_w, rect_h) / min(rect_w, rect_h)
        square_score = max(0.0, 1.0 - abs(1.0 - aspect))
        area_score = min(1.0, area / image_area)
        score = 0.6 * square_score + 0.4 * area_score
        if score > best_score:
            best_score = score
            best_quad = approx.reshape(4, 2).astype(np.float32)

    if best_quad is None:
        margin = int(min(height, width) * 0.05)
        best_quad = np.array(
            [
                [margin, margin],
                [width - margin, margin],
                [width - margin, height - margin],
                [margin, height - margin],
            ],
            dtype=np.float32,
        )
        best_score = 0.2

    ordered = _order_points(best_quad)
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(image_bgr, matrix, (size, size))
    return BoardDetection(warped_board=warped, corners=ordered, confidence=float(best_score))


def split_squares(warped_board: np.ndarray) -> list[np.ndarray]:
    size = warped_board.shape[0]
    step = size // 8
    squares: list[np.ndarray] = []
    for rank in range(8):
        for file in range(8):
            y1 = rank * step
            y2 = (rank + 1) * step
            x1 = file * step
            x2 = (file + 1) * step
            squares.append(warped_board[y1:y2, x1:x2].copy())
    return squares
