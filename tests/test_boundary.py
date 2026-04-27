import cv2
import numpy as np

from fen_get.board import detect_and_warp_board, detect_board_boundary


def test_detect_board_boundary_on_high_contrast_rectangle():
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    # Simulate a high-contrast board border.
    cv2.rectangle(image, (150, 100), (650, 500), (255, 255, 255), thickness=6)

    boundary = detect_board_boundary(image)

    assert abs(boundary.x - 150) < 25
    assert abs(boundary.y - 100) < 25
    assert abs((boundary.x + boundary.width) - 650) < 25
    assert abs((boundary.y + boundary.height) - 500) < 25
    assert 0.0 <= boundary.confidence <= 1.0


def test_detect_and_warp_board_prefers_grid_lines():
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    # Draw board-like grid with clear boundary.
    x0, y0, side = 180, 80, 400
    for i in range(9):
        x = x0 + i * (side // 8)
        y = y0 + i * (side // 8)
        cv2.line(image, (x, y0), (x, y0 + side), (255, 255, 255), 2)
        cv2.line(image, (x0, y), (x0 + side, y), (255, 255, 255), 2)

    detection = detect_and_warp_board(image)
    corners = detection.corners

    assert abs(corners[0][0] - x0) < 30
    assert abs(corners[0][1] - y0) < 30
    assert abs(corners[2][0] - (x0 + side)) < 30
    assert abs(corners[2][1] - (y0 + side)) < 30
    assert detection.confidence > 0.3
