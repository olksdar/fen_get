from fen_get.fen import encode_board_to_fen


def test_encode_empty_board():
    board = [""] * 64
    assert encode_board_to_fen(board) == "8/8/8/8/8/8/8/8 w - - 0 1"


def test_encode_mixed_board():
    board = [""] * 64
    board[0] = "r"
    board[4] = "k"
    board[60] = "K"
    board[63] = "R"
    assert encode_board_to_fen(board) == "r3k3/8/8/8/8/8/8/4K2R w - - 0 1"
