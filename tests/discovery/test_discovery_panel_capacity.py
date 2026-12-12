"""Independent checks for eligibility closure, deterministic splits and synthetic power."""

import itertools
from math import comb, sqrt

import numpy as np
import polars as pl
import pytest

from casmi.data.mirrors import groups
from scripts.discovery import panel_capacity as cap
from scripts.discovery import panel_capacity_cohort as cohort


def test_exact_edges_and_transitive_groups_match_direct_tanimoto():
    rng = np.random.default_rng(21)
    raw = np.zeros((40, 2048), np.uint8)
    raw[0, :13] = 1
    raw[1, :20] = 1  # exactly .65
    raw[2, :30] = 1  # connected through row 1, not directly to row 0
    raw[3, 256:269] = 1  # identical parity sketch to row 0 but zero Tanimoto
    raw[4:] = rng.random(raw[4:].shape) < 0.02
    raw[10] = raw[9]
    raw[10, :10] = 1
    key = np.arange(len(raw))
    skeleton = key + 1
    key[7] = key[6]
    skeleton[7] = skeleton[8]
    key[9] = key[7]
    bits = np.packbits(raw, axis=1).view(np.uint64)
    result, report = cohort.connected(key, skeleton, bits)
    direct = (raw @ raw.T) / np.count_nonzero(raw[:, None] | raw[None, :], axis=2)
    near = (direct >= 0.65) | (key[:, None] == key) | (skeleton[:, None] == skeleton)
    wanted = groups(len(raw), *np.nonzero(np.triu(near, 1)))
    np.testing.assert_array_equal(wanted[:, None] == wanted, result[:, None] == result)
    assert result[0] == result[2] != result[3]
    assert report["final_components"] == len(set(wanted))
    bits[0] = 0
    with pytest.raises(ValueError, match="empty fingerprint"):
        cohort.connected(key, skeleton, bits)


def fixture():
    owners = pl.DataFrame(
        {
            "mol_id": np.arange(8),
            "family": [10, 10, 11, 12, 13, 13, 14, 15],
            "missing": [False, True, False, True, True, False, False, False],
            "gnps": [True] * 6 + [False, True],
            "enveda": [False] * 6 + [True, True],
            "np_like": [True] * 8,
            "np_known": [True] * 8,
            "libs": [["gnps"]] * 6 + [["enveda-180"], ["enveda-180", "gnps-other"]],
        }
    )
    scans = pl.DataFrame(
        {
            "mol_id": [0, 0, 1, 2, 3, 4, 5, 6, 7],
            "scan": np.arange(9),
            "copy_root": [10, 9, 10, 11, 12, 13, 14, 15, 16],
            "lib": ["gnps"] * 7 + ["enveda-180", "gnps-other"],
            "domain": ["qtof"] * 7 + ["timstof", "qtof"],
        }
    )
    return owners, scans


def test_shared_families_cannot_be_double_counted_and_permutation_is_irrelevant():
    frame = cap.observations(*fixture())
    draws = []
    for f in (frame, frame.reverse()):
        s = cap.Slots.collect(f, cap.scopes(f)["gnps_only"])
        assert len(s.members) == len(s.absent) == 3 and s.total == 4
        assert not s.feasible(3, 2, True)
        with pytest.raises(ValueError, match="capacity"):
            s.select(3, 2, natural=True)
        assert not s.feasible(3, 1, False)
        rows = s.select(3, 1, natural=True)
        assert f[rows]["missing"].to_list() == [False, False, False, True]
        assert f[rows]["family"].n_unique() == 4
        draws.append(f[rows]["scan"].to_list())
        artificial = s.select(1, 2, natural=False)
        assert not f[artificial]["missing"].any()
    assert draws[0] == draws[1]


def test_owner_and_acquisition_leaks_and_absent_scopes():
    frame = cap.observations(*fixture())
    scan = cap.split(frame, [0], 1, "scan")[2]
    owner = cap.split(frame, [0], 1, "mol_id")[2]
    family = cap.split(frame, [0], 1)[2]
    assert scan == {"family": 1, "copy_root": 1, "mol_id": 1}
    assert owner == {"family": 1, "copy_root": 1, "mol_id": 0}
    assert not any(family.values())
    s = cap.Slots.collect(frame, cap.scopes(frame)["timstof_without_enveda"])
    assert s.total == 0 and s.minimum(0.03, "fresh", True) is None


def test_source_and_component_veto_preserve_entire_eligible_bag(monkeypatch):
    owners, scans = fixture()
    monkeypatch.setattr(cap, "quotas", lambda *args: (3, 1))
    held, fit = cap.allocate_panel(owners, scans, "gnps_only", hold_sources=True)
    assert held["mol_id"].n_unique() == 4
    assert held.filter(mol_id=0)["scans"].to_list() == [[0, 1]]
    assert fit["mol_id"].to_list() == [6]
    with pytest.raises(ValueError, match="no remaining training"):
        cap.allocate_panel(owners, scans, "all", hold_sources=True)
    with pytest.raises(ValueError, match="split copy group"):
        cap.observations(owners.with_columns(family="mol_id"), scans)


def test_solver_agrees_with_exhaustive_two_class_matching():
    frame = cap.observations(*fixture())
    slots = cap.Slots.collect(frame, np.ones(len(frame), bool))
    for natural, design in itertools.product((True, False), cap.QUOTAS):
        pairs = [
            (n, m)
            for n in range(1, slots.total + 1)
            for m in range(1, slots.total + 1)
            if slots.feasible(n, m, natural)
        ]
        for n, m in pairs:
            d = cap.detectable(n, m, design)
            best = min(a + b for a, b in pairs if cap.detectable(a, b, design) <= d)
            choice = slots.minimum(d, design, natural)
            assert sum(choice) == best and slots.feasible(*choice, natural)
            assert cap.detectable(*choice, design) <= d


def test_inversion_matches_discrete_enumeration():
    assert cap.quotas(0.03, "fresh") == (2086, 288)
    assert cap.quotas(0.03, "enlarged") == (4949, 683)
    n, m, d, c = 7, 4, 0.03, 1.96
    a, b = cap.SCALES
    count = 0
    for x, y in itertools.product(range(n + 1), range(m + 1)):
        if all(
            d + (1 - w) * a * (2 * x / n - 1) + w * b * (2 * y / m - 1)
            > c * sqrt(((1 - w) * a) ** 2 / n + (w * b) ** 2 / m)
            for w in cap.power.WEIGHTS
        ):
            count += comb(n, x) * comb(m, y)
    assert cap.probability(n, m, d, c) == pytest.approx((count / 2 ** (n + m)) ** 2)
