import polars as pl
import pytest

from casmi.absent.slotfill import Weights
from scripts.c2_next.replay import arm_slots, issuance_ranks


@pytest.fixture
def raw():
    return pl.DataFrame({
        "qid": [1] * 6,
        "ik14": ["member", "a", "foreign", "b", "missing", "c"],
        "smiles": ["C", "CC", "CCC", "CCCC", "CCCCC", "CCCCCC"],
        "release": [-1., -2., -3., -4., -5., -6.],
        "written": [False, False, False, True, False, False],
        "member": [True, False, False, False, False, False],
        "generated": [False] * 6,
        "s": [None] * 6,
        "q": [12., 11., 9., 8., None, 7.],
        "prior": [5., 5., None, 5., 5., 5.],
        "sampled": [None] * 6,
        "w_rank": [None] * 6,
        "a": [None] * 6,
        "f0": [None] * 6,
        "in_scope": [False, True, False, True, True, True],
    })


@pytest.fixture
def weights():
    return Weights("fixture", ("q_gap", "pmi_gap"), (1., -.1), (1., -.1), (0., 0.), (1., 1.), 0., {})


def score_rows(*keys, delta):
    return pl.DataFrame({"qid": [1] * len(keys), "ik14": list(keys), "q_delta": [delta] * len(keys)})


def by_key(frame):
    return dict(frame.select("ik14", "score").iter_rows())


def test_zero_q_correction_preserves_literal_slots(raw, weights):
    base, trial, support = arm_slots(raw, weights, scores=score_rows("a", "b", "c", delta=0.))
    assert base.equals(trial)
    assert support == {"eligible": 3, "scored": 3, "unscored": 0}


def test_q_correction_swaps_only_existing_top_formula_hypothesis_slots(raw, weights):
    base, trial, support = arm_slots(raw, weights, scores=score_rows("c", delta=8.))
    before, after = by_key(base), by_key(trial)
    assert after["c"] == before["a"]
    assert after["a"] == before["b"]
    assert after["b"] == before["c"]
    assert all(after[key] == before[key] for key in ("member", "foreign", "missing"))
    assert before.keys() == after.keys()
    assert support == {"eligible": 3, "scored": 1, "unscored": 2}


@pytest.mark.parametrize("ik14", ["missing", "foreign", "member", "unknown"])
def test_q_correction_rejects_rows_outside_frozen_score_support(raw, weights, ik14):
    with pytest.raises(ValueError, match="outside finite top-formula hypothesis support"):
        arm_slots(raw, weights, scores=score_rows(ik14, delta=1.))


def test_oracle_moves_exact_truth_to_first_eligible_slot(raw, weights):
    base, trial, support = arm_slots(raw, weights, oracle=pl.DataFrame({"qid": [1], "ik14": ["b"]}))
    before, after = by_key(base), by_key(trial)
    assert after["b"] == before["a"]
    assert after["a"] == before["b"]
    assert all(after[key] == before[key] for key in ("member", "foreign", "missing", "c"))
    assert support == {"eligible": 3, "truth_candidates": 1}


def test_literal_issued_scoring_deduplicates_competition_keys(monkeypatch):
    import scripts.c2_next.replay as replay

    monkeypatch.setattr(replay, "_keyed", lambda smiles, workers: {"a": "k1", "a2": "k1", "b": "k2"})
    owners = pl.DataFrame({"qid": [1], "truth_key": ["k2"]})
    base = pl.DataFrame({"qid": [1], "smiles": [["a", "a2", "b"]]})
    arm = pl.DataFrame({"qid": [1], "smiles": [["b", "a", "a2"]]})
    measured = issuance_ranks(owners, base, arm, 1)
    assert measured.select("base_rank", "arm_rank", "delta").row(0) == (2, 1, .5)
