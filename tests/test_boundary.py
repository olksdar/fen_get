import cv2
import numpy as np

from fen_get.board import detect_and_warp_board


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
