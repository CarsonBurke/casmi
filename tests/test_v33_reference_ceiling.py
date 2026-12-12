"""Tiny performance-independent checks for the two directions of analogue retrieval."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.v33 import reference_ceiling as rc
from scripts.v33 import reference_ceiling_inventory as inv
from scripts.v33 import reference_ceiling_transfer as model


def test_retrieval_distinct_keys_polarity_alias_and_hidden_ions():
    # c appears twice for the same identity. A hidden perfect hit and a raw-key
    # spelling must lose even when they dominate every visible analogue.
    fp = np.zeros((7, 32), np.uint64)
    fp[:, 0] = [7, 7, 7, 1, 3, 5, 7]
    keys = np.array([b"a", b"b", b"v", b"c", b"c", b"d", b"e"])
    lib = SimpleNamespace(
        n_spec=7,
        spec_mol=np.arange(7),
        is_neg=np.array([0, 0, 0, 0, 0, 0, 1]),
        mol_metric_key=keys,
        mol_ik14=np.array([b"a", b"b", b"x", b"c", b"c", b"d", b"e"]),
        mk_keys=np.unique(keys),
        mk_id={key: i for i, key in enumerate(np.unique(keys))},
        mol_mk=np.searchsorted(np.unique(keys), keys),
        mol_fp_u8=fp.view(np.uint8),
        mol_fp_pop=np.bitwise_count(fp).sum(axis=1, dtype=np.int16),
    )
    inventory = model.Inventory.make(lib, np.array([False, True, True, True, True, True, True]))
    found, value = inventory.nearest(fp[:2], [1, 2], [("x", "b"), ("c", "d")], k=3)
    np.testing.assert_array_equal(found, [[4, 5, -1], [6, -1, -1]])
    np.testing.assert_allclose(value, [[2 / 3, 2 / 3, 0], [1, 0, 0]])


def test_density_normalization_and_symmetry():
    t = np.array([[0.83, 0.4, 0.4], [0.1, 0.77, 0.2]])
    assert model.transfer(t, np.ones(3)) == pytest.approx(0)
    score = np.array([0.7, 0.4, 0.05])
    assert model.transfer(t, score) > 0
    assert model.transfer(t[::-1], score) == pytest.approx(-model.transfer(t, score))
    assert model.transfer(t[:, :1], score[:1]) == 0


def test_query_vote_vetoes_either_exact_identity_and_counts_one_per_key():
    fp = np.zeros((4, 32), np.uint64)
    fp[:, 0] = [7, 1, 7, 1]
    lib = SimpleNamespace(
        mol_metric_key=np.array([b"a", b"x", b"v", b"y"]),
        mol_ik14=np.array([b"k", b"w", b"v", b"b"]),
        mol_fp_u8=fp.view(np.uint8),
    )
    ordered = [dict(mol=i, sim=v) for i, v in zip((0, 3, 1, 2, 2), (0.97, 0.9, 0.7, 0.5, 0.4), strict=True)]
    vote = model.query_vote(lib, ordered, ("a", "b"), fp[:2])
    assert vote == pytest.approx((-2 / 3 * 0.7**2 + 2 / 3 * 0.5**2) / (0.7**2 + 0.5**2))
    with pytest.raises(ValueError, match="offered"):
        model.legal([b"x"], [b"a"], ("a", "b"))


def test_missing_rival_is_not_a_last_row_and_ties_are_stable():
    idx = rc.choices(
        np.array([0, 3]),
        np.array(["X", "Y", "X", "T"]),
        np.array([1.0, 0.0, 1.0, 20.0]),
        np.array(["c", "d", "a", "e"]),
    )
    np.testing.assert_array_equal(idx, [[2, 0], [3, -1]])
    report = rc.scorecard(
        np.array([0.0, -1.0, -1.0, 1.0, 0.0]),
        np.array([True, True, False, True, False]),
        np.array([False, False, True, False, False]),
    )
    assert report == dict(
        n=5, informative=4, decisive=3, baseline=3, wins=1, losses=1, right=2, abstentions=1
    )


def test_ambiguous_copy_requires_all_payload_sources_to_fail():
    matches = [np.array([2, 4]), np.array([5])]
    assert not inv.forced(matches, np.array([False, True, False]))
    assert inv.forced(matches, np.array([True, True, False]))
    assert inv.forced(matches, np.array([False, True, True]))
    assert not inv.forced([], np.array([], bool))


def test_strata_match_acquisition_band():
    scans = [SimpleNamespace(precursor_mz=v, is_neg=(v > 110)) for v in (100.0, 100.01, 120.0)]
    assert rc.strata(scans[:1]) == ("single", 1)
    assert rc.strata(scans[:2]) == ("multi_same", 1)
    assert rc.strata(scans) == ("multi_pmz", 3)


def test_overlap_needs_distinct_queries_and_references():
    from scripts.v33.reference_ceiling_windows import profile

    keys = np.array(["a", "a", "b"])
    result = profile(np.array([1, 1, 2]), keys, np.array([10, 11, 12]))
    assert result == dict(any=True, ambiguous=True, repeated=False)
    assert not profile(np.array([1, 2, 2]), keys, np.array([10, 10, 12]))["repeated"]
    assert profile(np.array([1, 2, 2]), keys, np.array([10, 11, 12]))["repeated"]


def test_analogue_centering_removes_reference_wide_scale():
    from scripts.v33.reference_ceiling_center import centered

    prior = np.array([0.1, 0.2, 0.4])
    t = np.array([[0.8, 0.2, 0.3], [0.2, 0.8, 0.3]])
    expected = np.sqrt(prior) * 0.76
    assert centered(t, expected, prior) == pytest.approx(0)
    assert model.transfer(t, expected) < 0
    expected[0] += 0.2
    score = centered(t, expected, prior)
    assert score > 0
    assert centered(t[::-1], expected, prior) == pytest.approx(-score)


def test_pair_measure_keeps_repeated_side_preferences_at_chance():
    from scripts.v33.reference_ceiling_pairs import measure

    report = measure(np.array([[1.0, 0.5], [-0.3, -0.5]]), np.array(["a", "b"]))
    assert report["constant"] == 2 and report["single"] == 0.5
    assert report["assignment"] == 1.0 and report["both"] == 0.0


def test_morgan_and_unique_associations_reverse_exactly():
    from scripts.v33.reference_ceiling_fit import features, fit

    fp = np.zeros((8, 32), np.uint64)
    fp[:, 0] = [37, 23, 1, 12, 21, 32, 22, 62]
    x = np.array([0.58, 0.4, 0.24, 0.73, 0.05, 0.33])
    a = features(fp[:2], fp[2:], x)
    b = features(fp[1::-1], fp[2:], x)
    np.testing.assert_array_equal(a, -b)
    beta = fit(np.array([[a, b], [0.2 * a, 0.3 * b]]))
    assert (a @ beta) == -(b @ beta) > 0
    assert not features(fp[:2], fp[2:3], x[:1]).any()


def test_calibrated_application_silent_tied_and_nonfinite_are_zero():
    from scripts.v33.reference_ceiling_fit import features

    fp = np.zeros((5, 32), np.uint64)
    fp[:, 0] = [19, 29, 25, 31, 9]
    for row in ([0, 0, 0], [0.8, 0.8, 0.3], [0.4, 0.7, np.nan]):
        assert not features(fp[:2], fp[2:], np.array(row)).any()
    x = np.array([0.2, 0.3, 0.4])
    scores = features(fp[:2], fp[2:], x)
    np.testing.assert_allclose(features(fp[:2], fp[2:][::-1], x[::-1]), scores, atol=1e-10)
