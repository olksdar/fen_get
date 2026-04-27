from __future__ import annotations


def encode_board_to_fen(board_symbols: list[str], side_to_move: str = "w") -> str:
    if len(board_symbols) != 64:
        raise ValueError("board_symbols must contain 64 entries.")

    ranks: list[str] = []
    for rank in range(8):
        row = board_symbols[rank * 8 : (rank + 1) * 8]
        fen_row = []
        empty = 0
        for symbol in row:
            if not symbol:
                empty += 1
                continue
            if empty:
                fen_row.append(str(empty))
                empty = 0
            fen_row.append(symbol)
        if empty:
            fen_row.append(str(empty))
        ranks.append("".join(fen_row))

    board_fen = "/".join(ranks)
    return f"{board_fen} {side_to_move} - - 0 1"
