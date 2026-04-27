import cv2
import numpy as np

from fen_get.pieces import classify_squares


def test_classify_uses_lightmaps_when_available(tmp_path):
    data_dir = tmp_path / "data"
    lightmaps = data_dir / "lightmaps"
    lightmaps.mkdir(parents=True, exist_ok=True)

    template = np.zeros((16, 16), dtype=np.uint8)
    cv2.circle(template, (8, 8), 5, 220, -1)
    cv2.imwrite(str(lightmaps / "K_lightmap.png"), template)

    square = np.full((16, 16, 3), 127, dtype=np.uint8)
    cv2.circle(square, (8, 8), 5, (230, 230, 230), -1)
    cv2.line(square, (5, 5), (11, 11), (20, 20, 20), 1)
    squares = [square for _ in range(64)]

    result = classify_squares(squares, data_dir=str(data_dir))
    assert result.board_symbols[0] == "K"
