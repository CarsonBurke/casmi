from itertools import combinations

import numpy as np
import pytest

from scripts.v35 import difficulty as diff
from scripts.v35 import difficulty_read as reader


def test_four_key_ambiguity_matches_literal_subsets_and_handles_ties():
    scans = ([80, 0], [1300, 300, 300, 0], [2501, 1500, 1400, 200, -2000, -4500], [77] * 5)
    result = diff.ambiguity_at_four(np.r_[0, np.cumsum(list(map(len, scans)))], np.concatenate(scans))
    assert np.isnan(result[:, 0]).all()
    for i, scan in enumerate(scans[1:], 1):
        for row, keep in enumerate([True, False]):
            ambiguous = [
                scan[p[0]] - scan[p[1]] <= 1000
                for p in combinations(range(len(scan)), 4)
                if not keep or p[0] == 0
            ]
            assert result[row, i] == pytest.approx(np.mean(ambiguous))


def fixture(order=None):
    score = np.array([[4.0, 2.0, 1.0, 0.0], [1.0, 0.3, 0.3, 0.2], [2.0, 1.0, 0.0, -1.0]])
    matched = np.zeros((3, 4, 3, 16))
    matched[:, :, :, 7] = 1 / 3
    matched[:, :, :, 4] = 0.1
    matched[:, 0, :2, 0] = 1
    matched[:, 1, 1:, 0] = 1
    matched[2, ..., 0] = 0
    if order is not None:
        score = score[:, order]
        matched = matched[:, order]
    return diff.summarize(
        np.arange(0, 13, 4),
        np.arange(0, 37, 3),
        matched.reshape(-1, 16),
        score.ravel(),
        charge=np.ones(3),
        domain=np.ones(3),
        mz=np.array([344.0, 230.0, 250.0]),
        ce=np.array([[10.0, 20.0, 0.0], [np.nan, 0.0, 0.0], [15.0, 15.0, 0.0]]),
    )


def test_top_support_is_invariant_to_slots_and_abstains_on_undefined_cases():
    x, y = fixture(), fixture([2, 0, 1, 3])
    np.testing.assert_array_equal(x.coordinates(), y.coordinates())
    np.testing.assert_allclose(x.overlap, [1 / 3, np.nan, np.nan])
    np.testing.assert_allclose(x.top_pair_tie, [False, True, False])
    np.testing.assert_allclose(x.energy, [15.0, np.nan, 15.0])
    np.testing.assert_allclose(x.gap, [2.0, 0.7, 1.0])
    np.testing.assert_array_equal(x.keep_four, [0.0, 1.0, 1.0])


def test_nearest_is_simultaneous_not_marginal_and_charge_must_match():
    coordinates = np.repeat(fixture().coordinates()[:1], 3, 0)
    ref = coordinates.copy()
    ref[0, 2] += np.log(1.15)
    ref[1, 3] += 12
    ref[2, 0] = -1
    coordinates[1, 0] = -1
    coordinates[2, 1] = 2
    radius, index = diff.nearest(ref, coordinates)
    assert radius[0] > 1
    assert radius[1] == 0
    assert np.isinf(radius[2])
    np.testing.assert_array_equal(index, [0, 2, -1])


def test_fit_only_detector_roundtrip_and_owner_coverage(tmp_path):
    x = fixture()
    detector = diff.Detector.calibrate(x, x)
    model = tmp_path / "detector.npz"
    detector.save(model)
    loaded = diff.Detector.load(model)
    assert loaded.radius == 0
    np.testing.assert_array_equal(loaded.inspect(x)["accepted"], [1, 0, 0])
    stats = reader.coverage(loaded, x, np.array([0, 0, 1]))["accepted"]
    assert stats["any"] == 1 and stats["majority"] == 0 and stats["owner_mean"] == 0.25
    with pytest.raises(ValueError, match="no supported"):
        diff.Detector.calibrate(x, x.take([1, 2]))


def test_rival_subsets_and_random_order_are_exact():
    from scripts.v35.difficulty_leader import alternatives

    cells = ([1, 2], [3, 0, 1, 2], [4, 0, 4, -3, 2, 1], [2.001, 3, 0, 1, 1.0001])
    width = np.array(list(map(len, cells)))
    result = alternatives(width, np.concatenate(cells))
    inverse = alternatives(width, np.concatenate([x[::-1] for x in cells]))
    for mode, values in result.items():
        np.testing.assert_array_equal(values, inverse[mode])
        choice, size = mode.split("_")
        n = {"two": 2, "three": 3, "four": 4}[size]
        for i, cell in enumerate(cells[1:]):
            sorted_values = sorted(np.rint(np.asarray(cell) * 1000), reverse=True)
            hits = [
                sorted_values[p[0]] - sorted_values[p[1]] <= 1000
                for p in combinations(range(len(cell)), n)
                if choice == "uniform" or (0 in p) == (choice == "keep")
            ]
            assert values[i] == pytest.approx(np.mean(hits))
