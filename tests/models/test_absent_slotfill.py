import numpy as np
import polars as pl

from casmi.absent import slotfill


def raw(**over):
    base = {
        "qid": [0, 0, 0, 0, 1, 1],
        "release": [-1.0, -2.0, -3.0, -4.0, -1.0, -2.0],
        "written": [True, False, False, True, False, False],
        "member": [False, True, False, False, True, False],
        "generated": [False, False, True, False, False, True],
        "s": [float("nan"), 5.0, 4.0, None, 2.0, 1.0],
        "q": [-10.0, -12.0, -11.0, -9.0, -3.0, None],
        "prior": [-20.0, None, -15.0, -18.0, None, None],
        "sampled": [-1.0, None, None, -2.0, None, None],
        "w_rank": [1.0, None, None, 2.0, None, None],
        "f0": [-30.0, -20.0, -25.0, None, -5.0, -6.0],
        "a": [-8.0, -9.0, -7.0, -10.0, None, None],
    }
    return pl.DataFrame(base | over)


def test_features_gaps_and_flags():
    f = slotfill.features(raw())
    q0 = f.filter(pl.col("qid") == 0)
    assert q0["hyp"].to_list() == [True, False, True, True]
    # s gap is to the best listed row, whatever the top row is (here a write with NaN s)
    assert q0["s_gap"].to_list() == [None, 0.0, -1.0, None]
    assert q0["log_rank_w1"].to_list()[1] == np.log(2)
    assert q0["f0_gap"].to_list() == [-10.0, 0.0, -5.0, None]
    assert q0["f0_missing"].to_list() == [0.0, 0.0, 0.0, 1.0]
    assert q0["pmi_gap"].to_list() == [0.0, None, -6.0, -1.0]
    assert q0["sampled_gap"].to_list() == [0.0, None, None, -1.0]
    assert f.filter(pl.col("qid") == 1)["a_missing"].to_list() == [1.0, 1.0]


def test_refill_keeps_member_slots_and_breaks_ties_by_release():
    qid = np.array([0, 0, 0, 0, 1, 1])
    release = np.array([-1.0, -2.0, -3.0, -4.0, -1.0, -2.0])
    hyp = np.array([True, False, True, True, True, True])
    m = np.array([0.0, 9.0, 5.0, 5.0, 1.0, 1.0])
    out = slotfill.refill(qid, release, hyp, m)
    assert out[1] == -2.0  # the member keeps its slot
    # hypotheses: rows 2 and 3 tie at 5 above row 0; the tie keeps release order (2 before 3)
    assert out[2] == -1.0 and out[3] == -3.0 and out[0] == -4.0
    assert out[4] == -1.0 and out[5] == -2.0


def test_serve_matches_linear_coef(tmp_path):
    names = ("is_write", "f0_gap", "a_missing")
    w = slotfill.Weights.of("t", names, np.array([1.0, 2.0, -3.0]), np.zeros(3), np.array([1.0, 2.0, 0.0]), 0.1, {})
    assert w.coef == (1.0, 1.0, -3.0)  # a zero sd leaves theta as is
    w.save(tmp_path / "w.json")
    assert slotfill.Weights.load(tmp_path / "w.json") == w
    out = slotfill.serve(raw(), w)
    q0 = out.filter(pl.col("qid") == 0)
    # m: write row0 1 - 10 = -9; row2 0 - 5 = -5; row3 (f0 missing: gap 0) 1  -> order row3, row2, row0
    assert q0["m"].to_list() == [-9.0, None, -5.0, 1.0]
    assert q0["slot_fill"].to_list() == [-4.0, -2.0, -3.0, -1.0]


def test_check_stage_refuses_weights_without_a_full_stage_and_a_release_of_another():
    """Weights record the release stage they were fitted under; a release of any other stage is refused, and weights
    whose record lacks it (or any of its keys) must be refit. Numbers compare as numbers, whatever their JSON type."""
    import pytest

    stage = {"weight": 2.0, "top": 500, "draws": "512", "insert": "50", "bias": "-0.5"}

    def weights(provenance):
        return slotfill.Weights("indep", ("q_gap",), (1.0,), (1.0,), (0.0,), (1.0,), 1.0, provenance)

    slotfill.check_stage(weights({"stage": stage}), {"weight": 2, "top": "500", "draws": 512, "insert": 50, "bias": -0.5})
    for provenance in ({}, {"stage": {k: v for k, v in stage.items() if k != "bias"}}):
        with pytest.raises(ValueError, match="refit"):
            slotfill.check_stage(weights(provenance), stage)
    with pytest.raises(ValueError, match="stage differs"):
        slotfill.check_stage(weights({"stage": stage}), stage | {"insert": 40})


def test_served_ties_keep_fitted_rank_features_and_release_order(monkeypatch):
    from casmi.eval import candidates

    keys = {"first": "B", "member": "C", "second": "A", "other": "D"}
    looked_up = []

    def metric_keys(smiles, workers):
        assert workers == 2
        names = sorted(set(smiles))
        looked_up.extend(names)
        return pl.DataFrame({"smiles": names, "key": [keys[s] for s in names]})

    monkeypatch.setattr(candidates, "metric_keys", metric_keys)
    frame = raw(
        ik14=["X", "Y", "Z", "Q", "L", "M"],
        smiles=["first", "member", "second", "other", "fifth", "sixth"],
        f0=[10.0, 10.0, 10.0, None, -5.0, -6.0],
    )
    w = slotfill.Weights.of("tie", ("is_write",), np.array([0.0]), np.zeros(1), np.ones(1), 0., {})
    left = slotfill.serve(frame, w, metric_ties=True, workers=2)
    right = slotfill.serve(frame.reverse(), w, metric_ties=True, workers=2)
    assert left.equals(right)
    q0 = left.filter(pl.col("qid") == 0)
    assert q0["f0_rank"].to_list() == [0.0, 0.0, 0.0, None]
    assert q0["slot_fill"].to_list() == [-1.0, -2.0, -3.0, -4.0]
    assert looked_up == []

    # Equal refill and release scores use the exact key. The lower slot
    # makes the placement observable when the high scorer takes a tied slot.
    tied = frame.with_columns(release=pl.Series([-1., -2., -1., -4., -1., -2.]),
                              written=pl.Series([False, False, False, True, False, False]))
    w = slotfill.Weights.of("tie", ("is_write",), np.array([1.0]), np.zeros(1), np.ones(1), 0., {})
    filled = slotfill.serve(tied, w, metric_ties=True, workers=2)
    assert filled.filter(pl.col("qid") == 0).sort("slot_fill", descending=True, maintain_order=True)["smiles"].to_list() == [
        "second", "other", "member", "first",
    ]
    assert set(looked_up) == {"first", "second"}


def test_refill_orders_present_release_and_score_before_nulls():
    release = np.array([np.nan, -1., -2., -3., -4.])
    m = np.array([2., 2., -np.inf, np.nan, 2.])
    keys = pl.Series(["A", "Z", "B", "C", "Y"])
    filled = slotfill.refill(np.zeros(5), release, np.ones(5, dtype=bool), m, tie_keys=keys)
    np.testing.assert_array_equal(filled, [-3., -1., -4., np.nan, -2.])
