"""The served roster's pure parts: windows, the theoretical-precursor rule and exact-probability sampling."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.roster import GUARD, LEGACY, MEASURED, Sampler, window_masses, windows


def test_windows_include_both_ends_and_empty_for_nan():
    mass = np.array([100.0, 100.001, 100.002, 200.0])
    lo, hi = windows(mass, np.array([100.001, 300.0, np.nan]), ppm=10.0)
    assert (lo[0], hi[0]) == (0, 3)  # 100.001 +- 1.0e-3 covers 100.000 .. 100.002 inclusive
    assert lo[1] == hi[1] == 4
    assert lo[2] == hi[2] == 0


def test_window_masses_replace_flagged_bags_deterministically_per_epoch():
    q = np.array([300.0, 300.0, 300.0])
    truth = np.array([300.0, 300.0, np.nan])
    replace = np.array([True, False, True])
    ids = np.array([1, 2, 3], np.uint64)
    errors = np.linspace(-3.0, 3.0, 61)
    m1, swap = window_masses(q, truth, replace, ids, errors)
    m2, _ = window_masses(q, truth, replace, ids, errors[::-1])  # order of the errors does not matter
    assert swap.tolist() == [True, False, False]  # no truth mass: kept
    assert m1[1] == m1[2] == 300.0 and m1[0] == m2[0]
    far, swap_far = window_masses(np.array([300.1]), np.array([300.0]), np.array([True]), ids[:1], errors)
    assert not swap_far[0] and far[0] == 300.1  # 333 ppm off: a wrong precursor, which serving would miss too
    shifts = {window_masses(q, truth, replace, ids, errors, epoch=e)[0][0] for e in range(20)}
    assert len(shifts) > 5 and all(abs(m - 300.0) <= 300.0 * 3e-6 + 1e-12 for m in shifts)


def test_prior_mask_matches_key_ids():
    from casmi.aligned.pack import key_ids
    from casmi.roster.build import _prior_mask

    keys = pl.Series(["AAAAAAAAAAAAAA", "BQJCRHHNABKAKU", "ZZZZZZZZZZZZZZ"])
    prior = np.sort(key_ids(keys[[0, 2]]))
    ik14 = np.array([b"BQJCRHHNABKAKU", b"ZZZZZZZZZZZZZZ", b"", b"AAAAAAAAAAAAAA"], "S14")
    assert _prior_mask(ik14, prior, chunk=3).tolist() == [False, True, False, True]


def _roster(roles, truth_row, tgroup, win):
    # Three groups: rows 0-3 (reps 0-2, row 3 a duplicate of 0), rows 4-5 (reps 4-5), rows 6-9 (reps 6-9).
    group_off = np.array([0, 4, 6, 10])
    group_rep = np.array([3, 2, 4])
    store = SimpleNamespace(group_off=group_off, group_rep=group_rep,
                            group_of=lambda r: np.searchsorted(group_off, r, side="right") - 1)
    table = pl.DataFrame({"truth_row": truth_row, "tgroup": tgroup, "win_lo": [w[0] for w in win],
                          "win_hi": [w[1] for w in win]})
    return SimpleNamespace(store=store, table=table, roles=np.asarray(roles, np.uint16),
                           rep_cum=np.concatenate([[0], np.cumsum(group_rep)]))


def test_formula_sampler_excludes_truth_and_masked_rows_with_exact_q():
    roles = np.zeros(10, np.uint16)
    roles[[7, 8]] = GUARD
    roles[6] = MEASURED  # a label, not an exclusion
    r = _roster(roles, truth_row=[9, -1], tgroup=[2, 0], win=[(2, 3), (0, 1)])
    s = Sampler(r, "formula", exclude=GUARD | LEGACY)
    assert s.allowed.tolist() == [1, 3]  # group 2: 4 reps - 2 guarded - the truth; group 0: 3 reps
    rows, logq = s.draw(np.array([0, 1]), 5, np.random.default_rng(0))
    assert set(rows[0]) == {6}  # with replacement: the one allowed row, every time
    assert set(rows[1]) <= {0, 1, 2}
    assert np.allclose(logq, -np.log([1, 3]))


def test_window_sampler_spans_groups_uniformly_over_representatives():
    roles = np.zeros(10, np.uint16)
    roles[4] = LEGACY
    r = _roster(roles, truth_row=[0], tgroup=[0], win=[(0, 3)])
    s = Sampler(r, "window", exclude=LEGACY)
    assert s.allowed.tolist() == [3 + 2 + 4 - 1 - 1]
    rows, _ = s.draw(np.array([0] * 20000), 1, np.random.default_rng(1))
    got, n = np.unique(rows, return_counts=True)
    assert set(got.tolist()) == {1, 2, 5, 6, 7, 8, 9}  # never the truth 0, its duplicate 3, or the masked 4
    assert n.min() / n.max() > 0.9


def test_sampler_rejects_unknown_scope():
    with pytest.raises(ValueError):
        Sampler(_roster(np.zeros(10, np.uint16), [0], [0], [(0, 1)]), "pool")


def test_catalogue_in_library_follows_the_bag_not_the_row():
    from casmi.roster import LIBRARY, LIBRARY_TRAIN, Roster

    roles = np.zeros(10, np.uint16)
    roles[[0, 1]] = LIBRARY | LIBRARY_TRAIN  # the truth 0 and a rival 1, both with trainable library scans
    roles[2] = LIBRARY  # a rival whose library scans training may not read
    fake = _roster(roles, truth_row=[0, 0], tgroup=[0, 0], win=[(0, 1), (0, 1)])
    r = Roster.__new__(Roster)
    r.store, r.roles = fake.store, fake.roles
    r.table = fake.table.with_columns(qid=pl.Series([0, 1]), pop=pl.Series(["train", "enveda"]),
                                      truth_in_library=pl.Series([False, True]))
    train = r.catalogue(0, exclude=0)
    assert train.rows.tolist() == [0, 1, 2]
    assert train.in_library.tolist() == [False, True, False]  # no other acquisition: the truth is C2/C3 here
    panel = r.catalogue(1, exclude=0)
    assert panel.in_library.tolist() == [True, True, True]
    r.table = r.table.with_columns(pop=pl.Series(["train", "eval"]))
    assert r.catalogue(1, exclude=0).in_library.tolist() == [True, False, False]  # eval reads LIBRARY_EVAL
