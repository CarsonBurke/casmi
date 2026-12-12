"""Synthetic equivalence checks. Run directly for the warmed differential profile."""

from statistics import median
from time import perf_counter, process_time

import numpy as np
import pytest

from casmi import usage
from scripts.discovery.far_proposer import HYDROGEN, _pair_ranges
from scripts.discovery.parent_rank import N_FEATURES, Parts, rescore
from scripts.discovery.parent_rank_fast import MassIndex, ParentIndex

WEIGHTS = np.linspace(-0.4, 0.25, N_FEATURES)


def _equal(left, right):
    assert left.dtype == right.dtype and left.shape == right.shape
    np.testing.assert_array_equal(left.view(np.uint8), right.view(np.uint8))


def _check_ranges(index, centres):
    expected, n = _pair_ranges(index.mass, centres)
    actual, m = index.ranges(centres)
    assert m == n
    _equal(actual, expected)


@pytest.mark.parametrize("centre", [201.125, 1000 / 3, 572.123455, 900.0])
def test_inclusive_ulp_boundaries_diagonal_and_overlapping_windows(centre):
    left = 43.125
    tol = max(0.005, centre * 15e-6)
    edges = np.array([centre - tol - left, centre + tol - left, (centre + tol) / 2])
    masses = np.r_[left, edges, np.nextafter(edges, -np.inf), np.nextafter(edges, np.inf)]
    index = MassIndex(np.repeat(np.sort(masses), 3))
    _check_ranges(index, np.array([centre]))
    _check_ranges(index, np.array([centre, centre, centre + tol, centre + 2 * tol]))


def test_empty_outside_or_single_equal_mass_run():
    for masses in (np.empty(0), np.full(10, 77.0)):
        index = MassIndex(masses)
        for centres in (np.array([10.0]), np.array([154.0]), np.array([700.0])):
            _check_ranges(index, centres)
        rows, n = index.ranges(np.empty(0))
        assert not n and rows.shape == (0, 3)
    assert index.ranges(np.array([154.0]))[1] == 55


def test_many_overlapping_and_disjoint_windows():
    rng = np.random.default_rng(122)
    for n in (8, 19, 77, 116):
        mass = np.sort(rng.integers(3, 43, n) * 4.003)
        index = MassIndex(mass)
        for k in (1, 2, 7, 19):
            centres = rng.choice(mass, k) + rng.choice(mass, k)
            _check_ranges(index, np.sort(centres + rng.uniform(-0.0055, 0.0055, k)))


def _bank(n, distinct, contributors, donors):
    """Construct just the projected numeric columns consumed by Parts.space."""
    rng = np.random.default_rng(211)
    bank = object.__new__(Parts)
    bank.grid = np.sort(rng.uniform(30, 550, distinct))
    bank.rep = np.sort(np.arange(n) % distinct)
    bank.mass = bank.grid[bank.rep]
    bank.atom = rng.integers(0, 4, n, dtype=np.int8)
    bank.allowed = rng.integers(0, 16, n, dtype=np.int64)
    bank.flags = rng.integers(0, 2, (n, 5), dtype=np.int8)
    bank.flags[:, 4] = rng.integers(1, 20, n)
    count = 1 + np.bincount(rng.integers(0, n, contributors - n), minlength=n)
    bank.off = np.cumsum(count) - count
    bank.part = np.repeat(np.arange(n), count)
    bank.logcount = np.log(count)
    bank.owner = rng.integers(0, donors, contributors)
    return bank


def _evidence(bank, donors, centres):
    rng = np.random.default_rng(545)
    for values in centres:
        yield np.array(values, np.float64), rng.random((4, len(bank.grid))), rng.random(donors, np.float32)


def _check_spaces(bank, queries):
    index = ParentIndex(bank)
    counts = [0, 0]
    for evidence in queries:
        for ring, grid, space in zip(
            (False, True), (index.bridge, index.ring), index.spaces(evidence), strict=True
        ):
            if len(evidence[0]):
                _check_ranges(grid, evidence[0])
            baseline = bank.space(evidence, ring)
            assert space.features.ring == baseline.features.ring
            _equal(space.features.analog, baseline.features.analog)
            _equal(space.pairs, baseline.pairs)
            _equal(space.base, baseline.base)
            _equal(rescore(space, WEIGHTS), rescore(baseline, WEIGHTS))
            counts[int(ring)] += len(space.pairs)
    return counts


def test_each_projection_retains_its_own_pairs_and_full_observation_coordinates():
    bank = _bank(152, 25, 221, 20)
    centres = bank.mass[::13] + bank.mass[2::13]
    queries = list(_evidence(bank, 20, [[], [5], centres, centres - 2 * HYDROGEN, centres]))
    contacts = bank.allowed[bank.part]
    assert min(_check_spaces(bank, queries)) > 0
    for keep in (np.arange(20) % 2 == 0, np.arange(20) % 3 != 0):
        projected = bank.project(keep, contacts)
        assert len(projected.mass) < len(bank.mass)
        assert min(_check_spaces(projected, queries)) > 0


def test_invalid_keys_rejected():
    for invalid in (np.array([2.0, 1.0]), np.array([np.nan]), np.array([np.inf])):
        with pytest.raises(ValueError, match="mass array"):
            MassIndex(invalid)
        bank = _bank(8, 4, 10, 3)
        with pytest.raises(ValueError, match="precursor centres"):
            next(ParentIndex(bank).spaces(next(_evidence(bank, 3, [invalid]))))


def _profile(bank, queries):
    counts = _check_spaces(bank, queries)
    fixed = ParentIndex(bank)

    def ranges(fast):
        for centres, _, _ in queries:
            for grid in (fixed.bridge, fixed.ring):
                if fast:
                    grid.ranges(centres)
                else:
                    _pair_ranges(grid.mass, centres)

    def complete(fast):
        index = ParentIndex(bank) if fast else None
        for query in queries:
            spaces = index.spaces(query) if fast else (bank.space(query, ring) for ring in (False, True))
            for space in spaces:
                rescore(space, WEIGHTS)

    print("distinct masses, queries, legal bridge and ring pairs", len(bank.grid), len(queries), counts)
    for run in (ranges, complete):
        samples = [[], []]
        for fast in (False, True, True, False) * 2:
            cpu, wall = process_time(), perf_counter()
            run(fast)
            samples[fast].append((process_time() - cpu, perf_counter() - wall))
        for slot, clock in enumerate(("cpu", "wall")):
            a, b = (1000 * median(pair[slot] for pair in arm) / len(queries) for arm in samples)
            print(f"{run.__name__} {clock} ms/query {a:.4f} -> {b:.4f} ({a / b:.3f}x)")


if __name__ == "__main__":
    with usage.Scope() as scope:
        targets = [[215.52], [342.22, 342.223], [424.127], [470.03, 488.047], [557.9], [621.131]]
        for distinct in (12_000, 95_174):
            inventory = _bank(95_174, distinct, 120_638, 4_492)
            _profile(inventory, list(_evidence(inventory, 4_492, targets)))
    print(scope.report(), usage.process())
