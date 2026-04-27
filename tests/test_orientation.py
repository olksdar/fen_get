import numpy as np

from fen_get.models import Orientation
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

    class DummyHint:
        def __init__(self, text, y, confidence=0.9):
            self.text = text
            self.x = 0
            self.y = y
            self.w = 1
            self.h = 1
            self.confidence = confidence

    def fake_labels(_, targets, probe_box):
        assert targets == ["1", "8"]
        assert probe_box == (0, 0, 20, 200)
        return [DummyHint("1", 170), DummyHint("8", 20)]

    monkeypatch.setattr("fen_get.orientation._find_labels", fake_labels)
    decision = infer_orientation(image, x_lines=x_lines, y_lines=y_lines)
    assert decision.orientation == Orientation.WHITE_BOTTOM


def test_infer_orientation_from_mesh_label_eight(monkeypatch):
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    x_lines = [20, 40, 60, 80, 100, 120, 140, 160, 180]
    y_lines = [20, 40, 60, 80, 100, 120, 140, 160, 180]

    class DummyHint:
        def __init__(self, text, y, confidence=0.9):
            self.text = text
            self.x = 0
            self.y = y
            self.w = 1
            self.h = 1
            self.confidence = confidence

    def fake_labels(_, targets, probe_box):
        assert targets == ["1", "8"]
        assert probe_box == (0, 0, 20, 200)
        return [DummyHint("8", 170), DummyHint("1", 20)]

    monkeypatch.setattr("fen_get.orientation._find_labels", fake_labels)
    decision = infer_orientation(image, x_lines=x_lines, y_lines=y_lines)
    assert decision.orientation == Orientation.BLACK_BOTTOM
