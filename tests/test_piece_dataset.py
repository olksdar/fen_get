import numpy as np

from fen_get.pieces import save_initial_piece_dataset


def test_save_initial_piece_dataset(tmp_path):
    squares = [np.full((16, 16, 3), i, dtype=np.uint8) for i in range(64)]
    counts = save_initial_piece_dataset(squares, data_dir=str(tmp_path / "data"))

    assert counts["P"] == 8
    assert counts["p"] == 8
    assert counts["K"] == 1
    assert counts["k"] == 1

    assert (tmp_path / "data" / "samples" / "P" / "P_01.png").exists()
    assert (tmp_path / "data" / "samples" / "k" / "k_01.png").exists()
    assert (tmp_path / "data" / "lightmaps" / "P_lightmap.png").exists()
    assert (tmp_path / "data" / "lightmaps" / "k_lightmap.png").exists()
