from __future__ import annotations

import logging

import cv2
import numpy as np
import pytesseract

from .models import BoardBoundary, BoardDetection

logger = logging.getLogger(__name__)


def _order_points(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]  # top-left
    ordered[1] = pts[np.argmin(diff)]  # top-right
    ordered[2] = pts[np.argmax(s)]  # bottom-right
    ordered[3] = pts[np.argmax(diff)]  # bottom-left
    return ordered


def _intersect_lines(line_a: tuple[float, float], line_b: tuple[float, float]) -> np.ndarray | None:
    rho1, theta1 = line_a
    rho2, theta2 = line_b
    det = np.cos(theta1) * np.sin(theta2) - np.sin(theta1) * np.cos(theta2)
    if abs(det) < 1e-6:
        return None
    x = (rho1 * np.sin(theta2) - rho2 * np.sin(theta1)) / det
    y = (-rho1 * np.cos(theta2) + rho2 * np.cos(theta1)) / det
    return np.array([x, y], dtype=np.float32)


def _cluster_rho_thetas(lines: np.ndarray, rho_tol: float = 12.0) -> list[tuple[float, float]]:
    if lines.size == 0:
        return []
    normalized = []
    for rho, theta in lines:
        if rho < 0:
            rho = -rho
            theta = (theta + np.pi) % np.pi
        normalized.append((float(rho), float(theta)))
    normalized.sort(key=lambda x: x[0])

    clusters: list[list[tuple[float, float]]] = []
    for rho, theta in normalized:
        if not clusters or abs(rho - clusters[-1][-1][0]) > rho_tol:
            clusters.append([(rho, theta)])
        else:
            clusters[-1].append((rho, theta))

    out = []
    for cl in clusters:
        rho = float(sum(c[0] for c in cl) / len(cl))
        theta = float(sum(c[1] for c in cl) / len(cl))
        out.append((rho, theta))
    return out


def _local_maxima(values: np.ndarray, min_gap: int, top_k: int = 64) -> list[int]:
    if len(values) == 0:
        return []
    order = np.argsort(values)[::-1]
    chosen: list[int] = []
    for idx in order:
        i = int(idx)
        if any(abs(i - c) < min_gap for c in chosen):
            continue
        chosen.append(i)
        if len(chosen) >= top_k:
            break
    return sorted(chosen)


def _fit_axis_grid(
    strength: np.ndarray,
    approx_center: int,
    axis_len: int,
    name: str,
) -> tuple[list[int] | None, float]:
    approx_center = int(np.clip(approx_center, 0, max(0, axis_len - 1)))
    min_gap = max(8, axis_len // 80)
    candidates = _local_maxima(strength, min_gap=min_gap, top_k=96)
    if not candidates:
        return None, 0.0
    center_candidates = sorted(candidates, key=lambda i: abs(i - approx_center))[:8]
    if not center_candidates:
        center_candidates = [approx_center]

    min_step = max(8, axis_len // 16)
    max_step = max(min_step + 2, axis_len // 5)
    best_score = -1.0
    best_grid: list[int] | None = None

    max_strength = float(max(np.max(strength), 1.0))
    for center in center_candidates:
        for step in range(min_step, max_step + 1):
            positions = [center + (i - 4) * step for i in range(9)]
            if positions[0] < 0 or positions[-1] >= axis_len:
                continue
            samples = [float(strength[p]) / max_strength for p in positions]
            diffs = np.diff(positions)
            uniformity = float(1.0 - (np.std(diffs) / max(1.0, np.mean(diffs))))
            score = float(np.mean(samples)) * 0.75 + max(0.0, uniformity) * 0.25
            if score > best_score:
                best_score = score
                best_grid = positions

    if best_grid is None:
        return None, 0.0
    logger.info(
        "Grid fit axis=%s center=%d step=%d score=%.3f lines=%s",
        name,
        best_grid[4],
        best_grid[5] - best_grid[4],
        best_score,
        best_grid,
    )
    return best_grid, float(max(0.0, min(1.0, best_score)))


def _find_mesh_grid(gray: np.ndarray) -> tuple[np.ndarray | None, list[int] | None, list[int] | None, float]:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    grad_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    col_strength = np.mean(np.abs(grad_x), axis=0)
    row_strength = np.mean(np.abs(grad_y), axis=1)
    height, width = gray.shape

    x_lines, x_score = _fit_axis_grid(col_strength, width // 2, width, "x")
    y_lines, y_score = _fit_axis_grid(row_strength, height // 2, height, "y")
    if x_lines is None or y_lines is None:
        return None, None, None, 0.0

    corners = np.array(
        [
            [x_lines[0], y_lines[0]],
            [x_lines[-1], y_lines[0]],
            [x_lines[-1], y_lines[-1]],
            [x_lines[0], y_lines[-1]],
        ],
        dtype=np.float32,
    )
    confidence = 0.5 * x_score + 0.5 * y_score
    return _order_points(corners), x_lines, y_lines, float(confidence)


def _find_contour_quad(gray: np.ndarray) -> tuple[np.ndarray | None, float]:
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
    return best_quad, float(best_score)


def detect_and_warp_board(image_bgr: np.ndarray, size: int = 800) -> BoardDetection:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape

    grid_quad, x_lines, y_lines, grid_score = _find_mesh_grid(gray)
    contour_quad, contour_score = _find_contour_quad(gray)

    if grid_quad is not None and grid_score >= contour_score:
        best_quad = grid_quad
        best_score = grid_score
        best_x_lines = x_lines
        best_y_lines = y_lines
    elif contour_quad is not None:
        best_quad = contour_quad
        best_score = contour_score
        best_x_lines = None
        best_y_lines = None
    else:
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
        best_x_lines = None
        best_y_lines = None

    ordered = _order_points(best_quad)
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(image_bgr, matrix, (size, size))
    logger.info(
        "Board detection method=%s confidence=%.3f corners=%s",
        "mesh" if best_x_lines is not None and best_y_lines is not None else "contour/fallback",
        best_score,
        ordered.tolist(),
    )
    return BoardDetection(
        warped_board=warped,
        corners=ordered,
        confidence=float(best_score),
        x_lines=best_x_lines,
        y_lines=best_y_lines,
    )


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


def _ocr_left_edge_seed(gray: np.ndarray) -> int | None:
    height, width = gray.shape
    try:
        data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT, config="--psm 11")
    except Exception:
        return None

    rightmost_rank_label = -1
    for i, text in enumerate(data["text"]):
        token = (text or "").strip()
        if token not in {"1", "2", "3", "4", "5", "6", "7", "8"}:
            continue
        x = int(data["left"][i])
        w = int(data["width"][i])
        if x > int(width * 0.45):
            continue
        rightmost_rank_label = max(rightmost_rank_label, x + w)

    if rightmost_rank_label < 0:
        return None
    return min(width - 1, rightmost_rank_label + max(4, width // 200))


def _strongest_line_index(values: np.ndarray, start: int, stop: int) -> int:
    start = max(0, start)
    stop = min(len(values), stop)
    if stop <= start:
        return 0
    idx = int(np.argmax(values[start:stop]))
    return start + idx


def detect_board_boundary(image_bgr: np.ndarray) -> BoardBoundary:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    grad_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    col_strength = np.mean(np.abs(grad_x), axis=0)

    height, width = gray.shape
    left_seed = _ocr_left_edge_seed(gray)

    left = _strongest_line_index(col_strength, 0, int(width))
    logger.info("Boundary detection left=%d (seed=%s, width=%d)", left, left_seed, width)
    if left_seed is not None:
        span = max(20, width // 12)
        left = _strongest_line_index(col_strength, left_seed - span, left_seed + span)
    right = _strongest_line_index(col_strength, left + max(20, width // 4), width)

    band = np.abs(grad_y[:, max(0, left) : min(width, right + 1)])
    row_strength = np.mean(band, axis=1) if band.size else np.mean(np.abs(grad_y), axis=1)

    top = _strongest_line_index(row_strength, 0, int(height * 0.6))
    bottom = _strongest_line_index(row_strength, top + max(20, height // 4), int(height))

    x = int(max(0, left))
    y = int(max(0, top))
    w = int(max(1, min(width, right - x)))
    h = int(max(1, min(height, bottom - y)))

    c_left = float(col_strength[min(width - 1, x)]) if width > 0 else 0.0
    c_right = float(col_strength[min(width - 1, x + w - 1)]) if width > 0 else 0.0
    c_top = float(row_strength[min(height - 1, y)]) if height > 0 else 0.0
    c_bottom = float(row_strength[min(height - 1, y + h - 1)]) if height > 0 else 0.0
    max_c = float(max(np.max(col_strength), np.max(row_strength), 1.0))
    confidence = min(1.0, max(0.0, (c_left + c_right + c_top + c_bottom) / (4.0 * max_c)))

    return BoardBoundary(x=x, y=y, width=w, height=h, confidence=confidence)
