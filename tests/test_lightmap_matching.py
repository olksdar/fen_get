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


def test_classify_piece_color_black_from_dark_interior(tmp_path):
    """Mean brightness inside silhouette below threshold => lowercase FEN."""
    data_dir = tmp_path / "data"
    lightmaps = data_dir / "lightmaps"
    lightmaps.mkdir(parents=True, exist_ok=True)

    template = np.zeros((16, 16), dtype=np.uint8)
    cv2.circle(template, (8, 8), 5, 220, -1)
    cv2.imwrite(str(lightmaps / "K_lightmap.png"), template)

    square = np.full((16, 16, 3), 200, dtype=np.uint8)
    cv2.circle(square, (8, 8), 5, (25, 25, 25), -1)
    squares = [square for _ in range(64)]

    result = classify_squares(
        squares,
        data_dir=str(data_dir),
        shape_brightness_threshold=128.0,
        shape_color_n=16,
    )
    assert result.board_symbols[0] == "k"


def test_queen_color_deep_interior_ignores_bright_crown(tmp_path):
    """Crown-heavy silhouette: bright tips must not flip a dark queen to white."""
    data_dir = tmp_path / "data"
    lightmaps = data_dir / "lightmaps"
    lightmaps.mkdir(parents=True, exist_ok=True)

    h = w = 48
    template = np.zeros((h, w), dtype=np.uint8)
    # Thin crown + stem (low distance-transform depth); heavy base carries true color.
    cv2.line(template, (24, 3), (24, 14), 220, 2)
    cv2.line(template, (16, 8), (32, 8), 220, 2)
    cv2.circle(template, (24, 34), 11, 220, -1)
    cv2.imwrite(str(lightmaps / "Q_lightmap.png"), template)

    square = np.full((h, w, 3), 127, dtype=np.uint8)
    gray_bright = (245, 245, 245)
    gray_dark = (35, 35, 35)
    crown = np.zeros((h, w), dtype=np.uint8)
    cv2.line(crown, (24, 3), (24, 14), 255, 2)
    cv2.line(crown, (16, 8), (32, 8), 255, 2)
    body = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(body, (24, 34), 11, 255, -1)
    for c in range(3):
        ch = square[:, :, c]
        ch[crown > 0] = gray_bright[c]
        ch[body > 0] = gray_dark[c]

    squares = [square for _ in range(64)]
    result = classify_squares(
        squares,
        data_dir=str(data_dir),
        shape_brightness_threshold=128.0,
        shape_color_n=24,
    )
    assert result.board_symbols[0] == "q"
