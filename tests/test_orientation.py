import numpy as np

from fen_get.models import Orientation
from fen_get.orientation import orient_squares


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
