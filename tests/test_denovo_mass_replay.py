import numpy as np

from casmi.denovo.tokens import Vocab
from scripts.denovo.mass_replay import collect_paths


def test_tape_union_trims_eos_and_tracks_multiplicity():
    vocab = Vocab.build({"C", "N"})
    c, n = vocab.index["C"], vocab.index["N"]
    tapes = np.array([[vocab.bos, c, vocab.eos, vocab.eos],
                      [vocab.bos, c, vocab.eos, vocab.pad],
                      [vocab.bos, n, n, n],
                      [vocab.bos, n, vocab.eos, vocab.eos]], dtype=np.uint8)
    cached = [(tapes[0, :3].tobytes(), 21, True), (tapes[3, :3].tobytes(), 22, False)]
    rows, rejected = collect_paths(8, tapes, [-2, -3, -4, -np.inf], cached, vocab)
    assert rejected == 1
    assert rows == [
        (8, tapes[0, :3].tobytes(), 3, True, 2, -3., 1., 21, True),
        (8, tapes[2].tobytes(), 4, False, 1, -4., 0., None, False),
        (8, tapes[3, :3].tobytes(), 3, True, 0, None, None, 22, False),
    ]


def test_partition_separates_traversals_and_key_aliases():
    import polars as pl

    from scripts.denovo.mass_partition import grouped_mass

    rows = pl.DataFrame({
        "qid": [1, 1, 1],
        "key": ["same", "same", "same"],
        "identity": ["metric:same", "metric:same", "metric:same"],
        "canonical": ["drawing-1", "drawing-1", "drawing-2"],
        "canonical_path": [True, False, False],
        "teacher": np.log([.05, .25, .10]),
        "incremental": np.log([.05, .25, .10]),
        "draws": [1, 10, 2],
    })
    drawings, keys = grouped_mass(rows)
    key = keys.row(0, named=True)
    assert key["paths"] == 3
    assert key["draws"] == 13
    assert np.isclose(key["mass"], .4)
    assert np.isclose(key["alias_share"], .25)
    assert np.isclose(key["alternate_traversal_share"], .125)
    assert np.isclose(drawings.filter(pl.col("paths") == 2)["canonical_path_share"].item(), 1 / 6)
