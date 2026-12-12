"""Acquisition domain estimators and independent historical comparison."""

from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from casmi.eval import acquisition as a
from casmi.eval import acquisition_replay as replay
from casmi.eval.transfer import History
from scripts.kaggle.protocol_panel import BANDS


def bags():
    return pl.DataFrame(
        {
            "molecule_id": ["x", "x", "y", "y"],
            "adduct": ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+Na]+"],
            "precursor_mz": [301.0, 299.0, 354.0, 354.005],
            "collision_energy_ev": [[30.0], None, None, None],
            "instrument_type": ["timsTOF"] * 4,
            "ms2_mzs": [[12.0, 13.0], [12.0], [17.0], [12.0]],
            "secret": [10.0, 20.0, 30.0, 40.0],
        }
    )


def cells():
    return pl.DataFrame(
        {
            "scans": [3] * 6,
            "band": [BANDS[0]] * 3 + [BANDS[1]] * 3,
            "has_positive": [True] * 6,
            "has_negative": [False] * 6,
            "multi_pmz": [False, False, True, False, False, True],
        }
    )


def test_only_acquisition_features_and_no_identifiers():
    raw = bags()
    first = a.summarize(raw)
    second = a.summarize(
        raw.reverse()
        .with_columns(molecule_id="molecule_id", secret=pl.lit(-77.0), instrument_type=pl.lit("TIMSTOF"))
        .with_columns(molecule_id=pl.col("molecule_id") + "_new")
    )
    assert first.select(a.FEATURES).equals(second.select(a.FEATURES))
    assert "secret" not in first.columns
    assert first["instrument"].to_list() == ["timstof", "timstof"]
    assert first["multi_pmz"].to_list() == [True, False]
    assert first["has_negative"].to_list() == [True, False]
    assert first["has_ce"].to_list() == [True, False]
    assert first["has_sodium"].to_list() == [False, True]


def test_unknown_adduct_invalidates_bag():
    with pytest.raises(ValueError, match="unsupported acquisition"):
        a.summarize(bags().with_columns(adduct=pl.lit("unknown")))


def test_family_folds_whole_and_nonempty():
    families = np.repeat(np.arange(7), 3)
    folds = a.folds(families, np.random.default_rng(0))
    assert len(set(folds)) == 5
    for group in set(families):
        assert len(set(folds[families == group])) == 1
    with pytest.raises(ValueError, match="insufficient"):
        a.folds(families[:5], np.random.default_rng(0))


def test_domain_odds_balanced_and_source_held_out():
    # Constant features carry no density information even at unequal sample sizes.
    g = np.arange(30)
    pred, auc = a.log_ratio(np.ones((30, 1)), np.ones((10, 1)), g, g[:10] + 100)
    np.testing.assert_allclose(pred, 0, atol=1e-8)
    assert auc == pytest.approx(0.5)
    with pytest.raises(ValueError, match="overlapping"):
        a.log_ratio(np.ones((30, 1)), np.ones((10, 1)), g, g[:10])
    pred, auc = a.log_ratio(g[:, None], (g + 20)[:, None], g, g + 100)
    assert auc > 0.9 and pred[-1] > pred[0]


def test_ess_counts_correlated_rows_and_rejects_bad_weights():
    stats = a.ess([1, 2, 0, 3], [0, 0, 1, 2])
    assert (stats["owners"], stats["families"]) == (3, 2)
    assert stats["family_ess"] == pytest.approx(2)
    assert stats["owner_ess"] == pytest.approx(36 / 14)
    for invalid in ([], [0, 0], [-1, 1], [1, np.nan]):
        with pytest.raises(ValueError, match="invalid weights"):
            a.normalize(invalid)


def test_support_uses_joint_cells_and_distinct_families():
    frame = cells()
    r = a.coverage(frame[:2], frame, [1, 1])
    assert (r["n"], r["unsupported"], r["below_five"]) == (6, 4, 6)
    assert max(cell["n_family"] for cell in r["cells"]) == 1


@pytest.mark.parametrize("mean", [None, 3.0, 3.75, 4.0])
def test_entropy_balancing_with_median_constraints(mean):
    counts = np.tile([1, 3, 3, 4, 7], 2)
    low = np.arange(10) < 5
    w = a.host_weights(counts, low, mean)
    assert w.sum() == pytest.approx(1)
    assert w @ low == pytest.approx(0.5)
    assert w[counts < 3].sum() <= 0.5000001
    assert w[counts > 3].sum() <= 0.5000001
    assert w[1] == pytest.approx(w[2])
    if mean is None:
        np.testing.assert_allclose(w, 0.1)
    else:
        assert w @ counts == pytest.approx(mean)


def test_entropy_infeasible_margins_fail():
    with pytest.raises(ValueError, match="infeasible"):
        a.host_weights([3, 3, 3], [0, 1, 0])
    with pytest.raises(ValueError, match="bad host"):
        a.host_weights([1, 18], [0, 1])


def test_lp_preserves_within_cell_change_and_inverts_pair():
    frame = cells()
    # Each of two mass bands gets exactly half. On the lower band the cell
    # means are .5 and 1. On the upper band they are 0 and −1.
    values = np.array([[1, 0], [0, 0], [1, 0], [0, 0], [0, 0], [0, 1]], float)
    lo, hi = replay.bounds(frame, values, mean=3)
    np.testing.assert_allclose([lo[0], hi[0]], [-0.25, 0.50])
    rlo, rhi = replay.bounds(frame, values[:, ::-1], mean=3)
    np.testing.assert_allclose([rlo[0], rhi[0]], [-0.50, 0.25])
    lo, hi = replay.bounds(frame, values, mean=3, cap=1)
    np.testing.assert_allclose([lo[0], hi[0]], [1 / 6] * 2)
    with pytest.raises(ValueError, match="unsupported host"):
        replay.bounds(frame, values)


def test_deleting_whole_families_preserves_class_means():
    y = np.arange(12).reshape(6, 2) / 12
    w = a.normalize([1, 2, 3, 4, 5, 6])
    family = np.array([1, 2, 3, 1, 2, 3])
    member = np.arange(6) < 3
    raw = replay.deletion_scores(y, family, w)
    mix = replay.deletion_scores(y, family, w, member)
    for i in range(4):
        wt = w * (family != i)
        np.testing.assert_allclose(raw[i], a.normalize(wt) @ y)
        np.testing.assert_allclose(
            mix[i], (0.85 * a.normalize(wt * member) + 0.15 * a.normalize(wt * ~member)) @ y
        )
    with pytest.raises(ValueError, match="one connected family"):
        replay.deletion_scores(y, family, w, family == 2)


def test_held_absolute_prediction_invariance_to_entire_held_lineage():
    x = np.array([0.05, 0.3, 0.6, 0.61, 0.9])
    h = History(
        tuple("abcde"), np.array(["a", "a", "b", "b", "c"]), np.array([0.1, 0.4, 0.2, 0.3, 0.7]), x[:, None]
    )
    y = replay.held_predictions(h, np.vstack([x, x**2]))
    for family in ("a", "b", "c"):
        held = h.family == family
        np.testing.assert_allclose(y[0, held], h.predict((family,))[held])
        changed = replace(h, public=np.where(held, 0.0, h.public))
        np.testing.assert_allclose(y[0, held], replay.held_predictions(changed, x[None])[0, held])


def test_no_shared_library_families():
    weights = pl.DataFrame({"np_target": [1.0, 0.0], "to_np_base": [0.0, 1.0], "family": [1, 1]})
    with pytest.raises(ValueError, match="library family leakage"):
        replay.library(weights, np.eye(2), {}, "np")


def test_frozen_digest_and_owner_order(tmp_path, monkeypatch):
    panel = pl.DataFrame({"uid": ["1", "2"]})
    artifact = tmp_path / a.ROOT / "weights.parquet"
    artifact.parent.mkdir(parents=True)
    pl.DataFrame({"molecule_id": [a.opaque(u) for u in panel["uid"]]}).write_parquet(artifact)
    monkeypatch.setattr(replay, "WEIGHTS_SHA", a.file_digest(artifact)["sha256"])
    assert replay.frozen(tmp_path, panel).height == 2
    with pytest.raises(ValueError, match="different source"):
        replay.frozen(tmp_path, panel.reverse())
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="input changed"):
        replay.frozen(tmp_path, panel)


def test_pair_cli_uses_validated_trial_first_both_conditions(monkeypatch):
    from casmi.eval import screen

    frame = cells().with_columns(scans=pl.Series([3, 3, 6] * 2))
    weights = frame.with_columns(**{k: pl.Series(np.full(6, 1 / 6)) for k in replay.SCENARIOS})
    rr = {
        "trial": np.ones(6),
        "control": np.zeros(6),
        "trial_clear": np.zeros(6),
        "control_clear": np.ones(6),
    }
    masks = {"v13_C1C2": np.arange(6) < 3}
    monkeypatch.setattr(screen, "read_pair", lambda d, c, t: (frame, masks, rr, {"trial": t, "control": c}))
    monkeypatch.setattr(replay.deltas, "exact_roster", lambda p, c: (frame, masks, np.ones(6, bool)))
    monkeypatch.setattr(replay, "frozen", lambda d, p: weights)
    out = replay.pair(None, "first", "second")
    assert not out["allow_promotion"] and out["bindings"]["trial"] == "second"
    assert out["full"]["scenarios"]["host"]["raw"] == pytest.approx(1)
    assert out["prior_cleared"]["scenarios"]["host"]["sensitivity"] == pytest.approx(-1)
    np.testing.assert_allclose(out["full"]["conditional"]["free"], [1, 1])
    np.testing.assert_allclose(out["prior_cleared"]["conditional"]["capped"], [-1, -1])
