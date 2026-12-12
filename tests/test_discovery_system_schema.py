"""Disconnected checks on what a system predictor may see and how its scores are issued."""

import numpy as np
import polars as pl
import pytest

from scripts.discovery import system_assembly, system_donors, system_grade


@pytest.mark.xfail(strict=True, reason="masks accepts per-target eligibility in place of one donor vector")
def test_donor_mask_rejects_extra_axis():
    old = np.array([[True, False], [False, True]])
    with pytest.raises(ValueError):
        system_donors.masks([["x"], ["y"]], [["a"], ["b"]], old, np.eye(2, dtype=bool))


def test_donor_projection_intersects_global_mask_with_every_acquisition_source():
    old = np.array([[False, True, False], [True, False, False]])
    projection = system_donors.masks(
        [["x", "y"], ["z"], ["y", "x"]],
        [["x"], ["z"], ["w"]],
        old,
        np.array([True, True, False]),
    )
    np.testing.assert_array_equal(projection["matched"], old[[0, 1, 0]])
    np.testing.assert_array_equal(projection["historical"][projection["group"]], [0, 1, 0])


@pytest.mark.parametrize("bad", ["A" * 15, "A" * 13 + "1", "a" * 14, "A" * 14 + "\n", ""])
def test_invalid_key_below_cutoff_cannot_be_hidden_by_truncation(bad):
    keys = np.array([letter * 14 for letter in "ABCDEFGHIJKLMNOPQRSTUVWXY"] + [bad])
    with pytest.raises(ValueError, match="Direct support"):
        system_grade.order(np.array([0]), keys, -np.arange(26, dtype=float))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint64, np.int64, np.bool_, np.complex64])
def test_nonfloating_scores_are_rejected_before_negation(dtype):
    keys = np.array(["A" * 14, "B" * 14])
    with pytest.raises(ValueError, match="invalid incumbent slots"):
        system_grade.order(np.array([0]), keys, np.array([0, 1], dtype=dtype))


@pytest.mark.parametrize("start", [np.array([0.0]), np.array([0], np.uint64), np.array([[0]])])
def test_invalid_start_axis_rejected_before_indexing(start):
    with pytest.raises(ValueError, match="invalid incumbent slots"):
        system_grade.order(start, np.array(["A" * 14]), np.array([1.0]))


def test_negative_logits_are_descending_per_owner_and_never_broadcast():
    keys = np.array([c * 14 for c in "ACBBA"])
    scores = np.array([-4.0, -1.0, -3.0, -2.0, -5.0])
    starts = np.array([0, 3])
    ranked = system_grade.order(starts, keys, scores)
    assert ranked.tolist() == [
        [keys[1], keys[2], keys[0]] + [""] * 22,
        [keys[3], keys[4]] + [""] * 23,
    ]
    for malformed in (scores[:, None], scores[None, :], scores[:1]):
        with pytest.raises(ValueError, match="incumbent slots"):
            system_grade.order(starts, keys, malformed)


def test_assembly_physical_logit_overcomes_vote_only_when_half_gap_exceeds_log_two(monkeypatch):
    original = system_assembly.original
    monkeypatch.setattr(original, "features", original.features.py_func)
    mz = np.array([32.0])
    spectrum = mz, np.ones(1), np.zeros(1, int), np.searchsorted(mz, np.arange(650) / 20)
    graphs = {
        name: (name.encode(), np.array([mass * 1_000_000 << 8], np.int64).tobytes())
        for name, mass in (("CCO", 40), ("COC", 32))
    }
    weights = np.zeros(original.N_FEATURES)
    for gap, first in ((1.0, "CCO"), (2.0, "COC")):
        weights[0] = gap / np.arcsinh(1)
        result = system_assembly.predict([["CCO", "COC"], [], [], []], spectrum, weights, graphs)
        assert result["graph"][0] == "CCO"
        assert result["physical"][0] == "COC"
        assert result["joint"][0] == first


def test_assembly_rejects_eligibility_before_prediction(tmp_path, monkeypatch):
    monkeypatch.setattr(system_assembly, "predict", lambda *args: pytest.fail("reached predictor"))
    offers = {"molecule_id": ["opaque"], **{k: [[None] * 25] for k in system_assembly.ROLES}}
    pl.DataFrame(offers).write_ipc(tmp_path / "offers.arrow")
    scans = pl.DataFrame({k: ["opaque"] for k in system_assembly.FIELDS})
    scans.with_columns(eligible=True).write_ipc(tmp_path / "test.arrow")
    pl.DataFrame({"smiles": [], "code": [], "paths": []}).write_ipc(tmp_path / "graphs.arrow")
    np.save(tmp_path / "weights.npy", np.zeros(system_assembly.original.N_FEATURES))
    with pytest.raises(ValueError, match="wrong fields"):
        system_assembly.issue(tmp_path)
