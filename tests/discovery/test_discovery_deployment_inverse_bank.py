import numpy as np
import pytest

from scripts.discovery import deployment_inverse_bank as sampler


def fixture():
    formula = np.ones((4, 16), np.int16)
    formula[:, 0] = np.arange(4) + 1
    return dict(
        formula=formula,
        group=np.array([0, 0, 1, 2, 3]),
        start=np.array([1000, 13, 0, 500]),
        native=np.array([40, 1, 0, 193]),
        target=np.array([1013, 1020, 13, -1, -1]),
        logical=np.array([980, 12, 0, 470]),
        aliases=np.array([[1007, 1019]]),
    )


def test_all_24_rotations_full_small_empty_wrapped_and_unindexed():
    args = fixture()
    rows, stats = sampler.draws(**args)
    assert stats["no_negatives"] == 2
    assert stats["empty_formula"] == 1
    assert stats["alias_exclusions"] == 1
    assert rows["off"].tolist() == [0, 32, 32, 32, 64]
    assert len(rows["logical"]) == 37 + 193
    assert np.all(rows["maps"][:, -1] == len(rows["logical"]))
    ids = rows["logical"][rows["maps"][:, :-1]]
    expected = [set(range(980, 1020)) - {993, 1000, 999}, set(range(470, 663))]
    assert np.array_equal(rows["family"][rows["maps"][:, :-1]], np.tile(np.repeat([0, 3], 32), (24, 1)))
    for x, all_rows in zip(np.hsplit(ids, 2), expected, strict=True):
        assert all(len(np.unique(r)) == 32 for r in x)
        assert set(x.ravel()) == all_rows
        counts = np.unique(x, return_counts=True)[1]
        assert np.ptp(counts) <= 1


def test_owner_must_match_native_physical_formula():
    args = fixture()
    args["target"][0] = 521
    with pytest.raises(ValueError, match="positive"):
        sampler.draws(**args)


def test_inverse_square_root_frequency_law():
    formula = np.ones((7, 16), np.int16)
    formula[4:, 2] = 0
    formula[6:, 3] = 5
    weight, counts = sampler.balance(formula)
    assert counts.tolist() == [4, 0, 2, 1]
    assert weight.mean() == pytest.approx(1)
    assert weight[-1] == pytest.approx(2 * weight[0])
