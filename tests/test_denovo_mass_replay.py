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


def test_truth_partition_counts_overlap_once(tmp_path):
    import polars as pl

    from scripts.denovo.mass_partition import truth_partition

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    pl.DataFrame({"mol_id": [10, 11], "key": ["truth", "another"]}).write_parquet(corpus / "structures.parquet")
    plan = pl.DataFrame({"qid": [10, 11], "pool": ["z_np", "z_other"]})
    tape = pl.DataFrame({
        "qid": [10, 10, 10, 10, 11],
        "key": ["truth", None, "truth", "rival", None],
        "canonical": ["drawing", None, "drawing", "rival-drawing", None],
        "d1_row": [1000, 1001, None, None, 2000],
        "d1_canonical": [True, False, False, False, True],
        "draws": [2, 0, 1, 10, 0],
        "incremental": [np.log(.10), None, np.log(.30), np.log(.05), None],
        "teacher": np.log([.10, .20, .30, .05, .20]),
    })
    first, second = truth_partition(tape, plan, tmp_path).rows(named=True)
    assert np.isclose(first["d1_mass"], .30)
    assert np.isclose(first["sampled_truth_mass"], .40)
    assert np.isclose(first["overlap_mass"], .10)
    assert np.isclose(first["union_mass"], .60)
    assert first["sampled_truth_draws"] == 3
    assert first["overlap_paths"] == 1
    assert second["sampled_truth_paths"] == 0
    assert np.isclose(second["union_mass"], .20)
