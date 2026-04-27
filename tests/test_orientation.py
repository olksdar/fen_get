import numpy as np

from fen_get.models import OcrHint, Orientation
from fen_get.orientation import infer_orientation, orient_squares


def test_orient_squares_white_bottom_identity():
    squares = [np.full((2, 2, 3), i, dtype=np.uint8) for i in range(64)]
    out = orient_squares(squares, Orientation.WHITE_BOTTOM)
    assert int(out[0][0, 0, 0]) == 0
    assert int(out[63][0, 0, 0]) == 63


def test_orient_squares_black_bottom_flip():
    squares = [np.full((2, 2, 3), i, dtype=np.uint8) for i in range(64)]
    out = orient_squares(squares, Orientation.BLACK_BOTTOM)
    assert int(out[0][0, 0, 0]) == 63
    assert int(out[63][0, 0, 0]) == 0


def test_infer_orientation_from_mesh_label_one(monkeypatch):
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    x_lines = [20, 40, 60, 80, 100, 120, 140, 160, 180]
    y_lines = [20, 40, 60, 80, 100, 120, 140, 160, 180]

    def fake_hints(_):
        return [OcrHint(text="1", x=15, y=170, confidence=0.9)]

    monkeypatch.setattr("fen_get.orientation._ocr_hints", fake_hints)
    decision = infer_orientation(image, x_lines=x_lines, y_lines=y_lines)
    assert decision.orientation == Orientation.WHITE_BOTTOM


def test_infer_orientation_from_mesh_label_eight(monkeypatch):
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    x_lines = [20, 40, 60, 80, 100, 120, 140, 160, 180]
    y_lines = [20, 40, 60, 80, 100, 120, 140, 160, 180]

    def fake_hints(_):
        return [OcrHint(text="8", x=15, y=170, confidence=0.9)]

    monkeypatch.setattr("fen_get.orientation._ocr_hints", fake_hints)
    decision = infer_orientation(image, x_lines=x_lines, y_lines=y_lines)
    assert decision.orientation == Orientation.BLACK_BOTTOM
