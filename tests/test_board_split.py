import numpy as np

from fen_get.board import split_squares


def test_split_squares_returns_64():
    board = np.zeros((800, 800, 3), dtype=np.uint8)
    squares = split_squares(board)
    assert len(squares) == 64
    assert squares[0].shape == (100, 100, 3)
