from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.discovery import ion_transfer as audit
from scripts.discovery import ion_transfer_policy as policy
from scripts.discovery import ion_transfer_score as score
from scripts.discovery.loss_atlas import account


def test_blind_offers_do_not_cross_groups_and_keep_distant_second():
    formulas = np.arange(33)
    formulas[[26, 30]] = 0
    formulas[[1, 3, 5]] = 0
    formulas[28] = 25
    formulas[[31, 32]] = 0
    generated = np.isin(np.arange(33), [1, 3, 5])
    scores = -np.arange(33, dtype=float)
    scores[31] = scores[32]
    keys = -np.arange(33)
    offers = policy.offers(np.array([0, 31]), formulas, generated, scores, keys)
    assert offers.tolist() == [[0, 1, 3], [0, 0, 26], [1, 32, 31]]
    assert policy.supported_pairs(scores, offers).tolist() == [True, True, False]
    changed = policy.swapped(scores, offers, np.array([False, True, False]))
    np.testing.assert_array_equal(np.flatnonzero(scores != changed), [0, 26])
    with pytest.raises(ValueError, match="overlapping slots"):
        policy.swapped(scores, offers[[0, 0]], np.array([True, True]))


def test_exposure_closes_families_and_rejects_unresolved_endpoints():
    fields = [
        "owner",
        "key",
        "alias",
        "identity",
        "unresolved",
        "row",
        "spec_id",
        "copy",
        "skeleton",
        "oof_skeleton",
        "formula",
    ]
    n = 8
    query = {name: {field: np.zeros(n, bool) for field in fields} for name in ("fit", "selection")}
    query["selection"]["copy"][0] = True
    query["fit"]["formula"][2] = True
    query["selection"]["skeleton"][3] = True
    d = {
        "query": query,
        "candidate": {"selection": {"unresolved": np.arange(n) == 4}},
        "family": np.array([0, 0, 1, 2, 3, 4, 5, 6]),
        "historical": np.arange(n) == 5,
        "sizes": (np.arange(n) != 6).astype(int),
        "graphs": np.ones(n, bool),
    }
    gates = audit.gates(d, np.arange(n)[:, None], np.ones(n, bool))
    assert np.flatnonzero(~gates["owner_identity_scan"]).tolist() == [0]
    assert np.flatnonzero(~gates["family"]).tolist() == [0, 1, 2, 3]
    assert np.flatnonzero(np.logical_and.reduce(list(gates.values()))).tolist() == [7]


def test_oracle_and_actual_swaps_preserve_nonparticipants_and_misses():
    start = np.array([0, 4, 7, 9])
    truth = np.isin(np.arange(13), [2, 4, 12])
    formula = np.array([0, 1, 0, 1, 2, 2, 2, 3, 3, 4, 4, 4, 4])
    generated = np.zeros(len(formula), bool)
    raw = -np.arange(len(formula), dtype=float)
    support = np.array([True, True, False, True])
    info = account(start, truth, generated, formula, raw, support, support)
    rows = pl.DataFrame({"formula": formula, "generated": generated})
    pairs = policy.offers(start, formula, generated, raw, raw)
    _, gain, pair_gain = policy.oracle(SimpleNamespace(start=start), truth, rows, raw, pairs, info)
    np.testing.assert_allclose(gain, [2 / 3, 0, 0, 0.75])
    np.testing.assert_allclose(pair_gain, [2 / 3, 0, 0, 0, 0])
    outcomes, report = score.readout(
        start, raw, truth, info["rr"], pairs, -np.ones(len(pairs)), np.full(4, 0.25), {}
    )
    np.testing.assert_allclose(outcomes, [1, 0.5, 0, 0.25])
    assert report["all"]["wrong_flips"] == report["all"]["correct_flips"] == 1
    assert report["all"]["net"] == pytest.approx((2 / 3 - 0.5) / 4)
    assert report["all"]["rank_auc"] == 0.5


def test_single_scan_votes_preserve_alignment_and_ignore_unsupported():
    class Scorer:
        def score_pairs(self, store, rows, spectra, ids):
            assert ids.tolist() == [0, 3, 1, 0, 3]
            assert rows[:, 0].tolist() == [3, 3, 5, 7, 7]
            return {"local_query": np.array([1.0, -3.0, 0.0, 4.0, 2.0])}

    args = (
        Scorer(),
        None,
        np.array([[3, 4], [5, 6], [7, 8]]),
        None,
        np.array([1, 0, 1]),
        np.array([1, 0, 1, 1]),
    )
    margins, size, conflict = score.votes(*args, np.array([True, True, False, True]))
    assert margins.tolist() == [-1, 0, 3]
    assert size.tolist() == [2, 1, 2]
    assert conflict.tolist() == [True, False, False]
    with pytest.raises(ValueError, match="no supported scan"):
        score.votes(*args, np.zeros(4, bool))


def test_rank_auc_ties_and_one_class():
    assert score.rank_auc(np.array([0, 2]), np.array([-1, 0])) == 0.875
    assert score.rank_auc(np.array([]), np.array([-1])) is None


def test_deeper_rivals_use_original_leaders_and_channels():
    from scripts.discovery.ion_transfer_depth import deeper

    starts = np.array([0, 8])
    formula = np.zeros(10, int)
    generated = np.array([True, False] * 5)
    scores = -np.arange(10)
    leaders = policy.offers(starts, formula, generated, scores, scores)
    pairs, rank = deeper(starts, formula, generated, scores, scores, leaders)
    assert rank.tolist() == [2, 2, 3, 3, 4, 4]
    assert pairs[:, 1:].tolist() == [[0, 2], [1, 3], [0, 4], [1, 5], [0, 6], [1, 7]]
