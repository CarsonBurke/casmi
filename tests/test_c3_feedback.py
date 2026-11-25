import numpy as np
import polars as pl
import pytest

from casmi.aligned.feedback import parents, scaffold_slot
from casmi.denovo.tokens import Vocab
from casmi.inverse.annotate import formula_counts


def test_feedback_uses_same_supported_rows_and_never_uses_held_keys():
    queries = pl.DataFrame({"panel": ["z", "w"], "qid": [0, 0], "formula": ["C2H6O", "C2H6O"]})
    proposals = pl.DataFrame({
        "panel": ["z"] * 5, "qid": [0] * 5, "formula": ["C2H6O"] * 5,
        "mkey": [c * 14 for c in "ABCDE"], "smiles": ["CCO", "COC", "CCO", "COC", "CCO"],
        "writer": [8.0, 9.0, 10.0, 11.0, 12.0],
        "spectral": [8.0, 7.0, 10.0, float("nan"), 12.0], "explained": [.8, .7, 1.0, .5, 2.0],
    })
    selected = parents(queries, proposals, pl.Series(["C" * 14]))
    assert selected.select("lane", "mkey").rows() == [("writer", "B" * 14), ("verifier", "A" * 14)]


def test_feedback_fails_on_invalid_candidate_bindings():
    queries = pl.DataFrame({"panel": ["z"], "qid": [0], "formula": ["C2H6O"]})
    proposals = pl.DataFrame({"panel": ["z"], "qid": [0], "formula": ["CH4"], "mkey": ["A" * 14],
                              "smiles": ["C"], "writer": [1.], "spectral": [1.], "explained": [1.]})
    with pytest.raises(ValueError, match="bind"):
        parents(queries, proposals, pl.Series([], dtype=pl.String))


def test_scaffold_context_only_replaces_final_slot():
    vocab = Vocab.build({"C", "O"})
    counts = formula_counts(["C2H6O", "CH4"])
    context = {
        "c_tok": np.ones((2, 4, 7), dtype=np.uint8),
        "c_formula": np.ones((2, 4, counts.shape[1]), dtype=np.int16),
        "c_feat": np.ones((2, 4, 4), dtype=np.float32),
        "p_analog": np.ones((2, 3, 4, 4), dtype=np.float32),
    }
    applied = scaffold_slot(context, ["CCO", "X"], ["C2H6O", "CH4"], vocab)
    assert applied.tolist() == [True, False]
    assert vocab.decode(context["c_tok"][0, -1]) == "CCO"
    np.testing.assert_array_equal(context["c_formula"][0, -1], counts[0])
    assert context["c_feat"][0, -1].sum() == context["p_analog"][0, :, -1].sum() == 0
    for key in ("c_tok", "c_formula", "c_feat"):
        assert (context[key][0, :-1] == 1).all()
        assert (context[key][1] == 1).all()
    assert (context["p_analog"][0, :, :-1] == 1).all() and (context["p_analog"][1] == 1).all()


def test_project_peaks_matches_measurements_and_preserves_writer_order():
    from casmi.aligned.feedback import project_peaks

    packed = np.zeros((4, 1, 7), np.float32)
    packed[2, 0, 1:3] = [.25, -.3]
    packed[2, 0, 3:5] = [.1, .5]
    packed[2, 0, 5:7] = [.8, -.4]
    packed[3, 0, 1] = .9
    result = project_peaks(
        np.array([8, 7, 5, -1, 7]), np.array([20., 19., 20., 20., 20.], np.float32),
        np.array([5, 5, 7, 8]), np.array([20., 20., 20., 20.]), packed,
    )
    np.testing.assert_allclose(result[0, 0], [.9, 0., 0., 0.])
    assert (result[1:4] == 0).all()
    np.testing.assert_allclose(result[4, 0], [.25, -.3, .8, -.4])


def test_context_requires_fit_binding_and_common_spellable_support(tmp_path):
    from casmi import receipt
    from scripts.editsearch.c3_feedback_context import context_for_lane

    vocab = Vocab.build({"C", "O"})
    counts = formula_counts(["C2H6O", "C2H6O"])
    root = tmp_path / "measured"
    root.mkdir()
    bundle = root / "context.npz"
    np.savez(bundle, qids=np.array([0, 1]), formula=counts,
             c_tok=np.full((2, 4, 8), vocab.pad, np.uint8),
             c_formula=np.zeros((2, 4, counts.shape[1]), np.int16),
             c_feat=np.zeros((2, 4, 4), np.float32),
             p_analog=np.zeros((2, 3, 4, 4), np.float32))
    binding = {"c3": {"sha256": "c3"}, "queries": {"sha256": "queries"}}
    receipt.write(root / "context.json", {
        "inputs": binding, "config": {"vocab": vocab.tokens, "output": receipt.file_digest(bundle)},
    })
    draws = tmp_path / "parents.parquet"
    pl.DataFrame({
        "panel": ["clean_z"] * 4, "qid": [0, 0, 1, 1],
        "lane": ["writer", "verifier"] * 2, "formula": ["C2H6O"] * 4,
        "smiles": ["CCO", "COC", "X", "CCO"],
    }).write_parquet(draws)
    receipt.write(tmp_path / "parents.json", {
        "inputs": binding, "config": {"outputs": {draws.name: receipt.file_digest(draws)}},
    })
    empty = context_for_lane(root, tmp_path, vocab, "empty")
    assert (empty["c_tok"] == vocab.pad).all()
    with pytest.raises(ValueError, match="admitted writer fit"):
        context_for_lane(root, tmp_path, vocab, "verifier")
    for lane, expected in (("writer", "CCO"), ("verifier", "COC")):
        context = context_for_lane(root, tmp_path, vocab, lane, development=True)
        assert vocab.decode(context["c_tok"][0, -1]) == expected
        assert (context["c_tok"][1, -1] == vocab.pad).all()


def test_feedback_keeps_independently_scored_drawings_of_one_metric_key():
    key = "A" * 14
    queries = pl.DataFrame({"panel": ["z"], "qid": [10], "formula": ["C2H6O"]})
    proposals = pl.DataFrame({
        "panel": ["z", "z"], "qid": [10, 10], "formula": ["C2H6O", "C2H6O"],
        "mkey": [key, key], "smiles": ["CCO", "OCC"],
        "writer": [4.0, 1.0], "spectral": [0.1, 0.9], "explained": [0.2, 0.7],
    })
    picked = parents(queries, proposals, pl.Series([], dtype=pl.String))
    assert picked.select("lane", "smiles").rows() == [("writer", "CCO"), ("verifier", "OCC")]
