from types import SimpleNamespace as NS

import numpy as np
import polars as pl
import pytest

from scripts.discovery import raw_references as issue
from scripts.discovery import raw_references_library as library
from scripts.discovery import raw_references_match as match


def test_raw_modes_and_polarity():
    assert match.modes(pl.Series(["negative", "NEGATIVE", "Positive", "POSITIVE"])).tolist() == [-1, -1, 1, 1]
    with pytest.raises(ValueError):
        match.modes(pl.Series(["other"]))
    q = NS(
        owner=np.array([0, 0, 1]),
        mode=np.array([1, -1, 1]),
        starts=np.array([0, 2, 3]),
        pmz=np.array([500.0, 100.0, 777.0]),
    )
    lib = NS(
        precursor_mz=np.array([499.9951, 500.0, 500.0051, 777.0, 100.0, 500.0]),
        is_neg=np.array([0, 0, 0, 0, 1, 1], bool),
    )
    qi, row = match.windows(lib, q, np.array([1, 0, 1, 1, 1, 1], bool), False)
    assert qi.tolist() == [0, 2, 1] and row.tolist() == [0, 3, 4]


def test_per_role_physical_allowlist(monkeypatch):
    monkeypatch.setattr(library, "historical_rows", lambda ids: np.array([1]))
    ok = np.array([0, 1, 1], bool)
    fit = np.array([1, 1, 0], bool)
    assert library.allow_for_role("prospective", [], ok, fit).tolist() == [False, True, False]
    assert library.allow_for_role("history", [], ok, fit).tolist() == [False, False, True]
    assert library.allow_for_role("test", [], ok, fit).tolist() == [False, True, True]
    with pytest.raises(ValueError):
        library.allow_for_role("held", [], ok, fit)
    assert library.quarantine(
        np.arange(4),
        np.array([[88, 1], [55, 3]]),
        np.array([0, 1, 3]),
        np.array([3]),
        np.array([0, 0, 1, 0], bool),
    ).tolist() == [True, False, True, True]


def test_equal_sized_lists_need_two_directions():
    # One orientation misses 1.0. The other covers the extra peak at 2.0003.
    left = np.r_[1.0, np.arange(2.0, 9.0)]
    right = np.r_[2.0, 2.0003, np.arange(3.0, 9.0)]
    weight = np.ones(8)
    assert match.processed(left, right, weight, weight, 0.05) == 2
    assert match.processed(right, left, weight, weight, 0.05) == 2
    assert match.processed(left, right, weight, weight, 0.05001) == 0
    assert match.processed(left, left + 0.0004, weight, weight * 5, 1.0) == 1


def test_missing_probability_bound():
    m = np.arange(5, dtype=np.float64)
    assert match._possible(m, np.array([0.1, 0.2, 0.1, 0.1, 0.5]), m[1:])
    assert not match._possible(m, np.array([0.2, 0.2, 0.1, 0.1, 0.4]), m[1:])


def test_same_source_veto_per_acquisition_bag():
    code = match.siblings(
        np.array([0, 0, 0, 0, 1]),
        np.array([b"K", b"K", b"K", b"Y", b"K"]),
        np.array([1, 1, 2, 1, 1]),
        np.array([2, 0, 0, 0, 0]),
    )
    assert code.tolist() == [True, True, False, False, False]


def test_unsupported_carrier_copies_and_processed_views(monkeypatch):
    def measured(peak_list, pmz):
        off = np.r_[0, np.cumsum(list(map(len, peak_list)))]
        masses = np.concatenate(peak_list)
        peaks = (off, masses, np.ones(len(masses)))
        return peaks, match._prepare(np.arange(len(pmz)), peaks, pmz)

    x = np.arange(10.0, 20.0)
    p = np.array([100.0, 122.0, 505.0])
    raw, full = measured([x + 50, x, np.r_[x + 20, np.arange(530.0, 620.0)]], p)
    clean, trimmed = measured([x + 50, x, x + 20], p)
    r = np.array([100.0, 505.0])
    peaks, prepared = measured([x, x + 20], r)
    flags = match._screen(
        np.array([0, 1]),
        np.array([0, 1]),
        np.array([0, 2, 3]),
        p,
        r,
        raw,
        clean,
        peaks,
        full,
        trimmed,
        prepared,
    )
    assert flags[0] & 4
    assert flags[1] & 8
    assert flags[1] & 1


def fixture():
    bank = NS(
        ids=np.array(["u", "v"]),
        sid=np.array([10, 12, 21, 24]),
        search=NS(banned=np.array([11]), routes=NS(group=np.array([2, 4, 2]))),
    )
    layout = NS(
        routes=np.arange(3),
        starts=np.array([0, 2, 0]),
        ends=np.array([2, 4, 2]),
        route_off=np.array([0, 2, 3]),
        slot=np.array([0, 2, 4, 6]),
    )
    menu = NS(ids=bank.ids, policy="evidence", sid=np.array([[21, 10], [12, 10]]))
    x = dict(
        owner=np.array([0, 0, 0, 0, 1]),
        key=np.array([b"A", b"A", b"B", b"C", b"A"]),
        matched=np.array([5, 6, 7, 3, 7]),
        full=np.ones(5),
        fragment=np.array([0.25, 0.3, 0.2, 0.8, 0.2]),
        qscan=np.array([0, 1, 0, 1, 2]),
        reference=np.arange(5),
        external=np.array([1, 0, 1, 1, 1], bool),
    )
    lookup = {b"A": [(12, 2), (21, 4)], b"B": [(11, 2)]}
    return x, lookup, bank, layout, menu


def test_alias_binding_keeps_all_groups_and_charges_absences():
    answer = issue.bind(*fixture())
    assert answer["off"].tolist() == [0, 2, 2, 2, 3]
    assert answer["position"].tolist() == [1, 2, 5]
    assert answer["sid"].tolist() == [12, 21, 12]
    assert answer["prefix"].tolist() == [1, 0, 0, 1]
    assert answer["order"].tolist() == [1, 2, 4]
    assert answer["external_order"].tolist() == [0, 2, 4]


def test_duplicate_menu_identity_rejected():
    args = fixture()
    args[-1].sid[0, 1] = 12
    with pytest.raises(ValueError, match="duplicate prefix"):
        issue.bind(*args)


def test_tokens_and_grade_keep_distinct_owner_pairs():
    from scripts.discovery import raw_references_grade as grade
    from scripts.discovery import raw_references_tokens as tokens

    x = issue.bind(*fixture())
    x.update(
        matched_fragment=x["matched"] - 1,
        ppm=np.ones(5),
        same_carrier=np.ones(5, bool),
        energy=np.array([1, np.nan, 0, -1, 4]),
    )
    t = tokens.view(x, "test")
    assert t.values.shape == (5, len(tokens.FEATURES)) and t.values[:, -1].tolist() == [1, 0, 1, 0, 1]
    assert not hasattr(t, "prefix") and not hasattr(t, "key") and not t.values.flags.writeable
    all_rows = grade.summary(x, np.array([b"A", b"B"]), np.ones(2, bool), False, 0.2)
    assert all_rows["winners"] == 2 and all_rows["winning_exact"] == 1 and all_rows["repeated_winner"] == 1
    independent = grade.summary(x, None, np.ones(2, bool), True, 0.2)
    assert "winning_exact" not in independent
    assert independent["winners"] == 2 and independent["repeated_winner"] == 0
    none = grade.summary(x, None, np.ones(2, bool), True, 0.7)
    assert none["winners"] == 0


def test_tiled_reference_rows_match_unique_pass(monkeypatch):
    from scripts.discovery import raw_references_alternate as alternate

    mz = np.arange(12.0, 32.0)
    y = np.ones(len(mz))
    o = np.array([0, 10, 20])
    q = NS(
        owner=np.array([0, 1]),
        starts=np.array([0, 1, 2]),
        pmz=np.array([90.0, 90.0]),
        native=(o, mz, y),
        clean=(o, mz, y),
    )
    peaks = NS(peak_off=o, mz=mz, intensity=y)
    args = (q, q.pmz, np.array([1, 0]), peaks, np.array([0, 1, 0, 1]), np.array([1, 0, 0, 1]))
    expected = alternate.pair_blocks(*args)
    monkeypatch.setattr(alternate, "TILE", 1)
    flags, values = alternate.pair_blocks(*args)
    assert np.array_equal(expected[0], flags) and np.array_equal(expected[1], values)
    assert (flags[:2] > 0).all() and (flags[2:] == 0).all()
