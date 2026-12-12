import numpy as np
import pytest

from scripts.v34.dose_collapse import collapse_doses


def test_partial_replay_cannot_flip_winner_or_weight_another_column():
    ce = np.zeros((4, 6))
    ce[:, 0] = [10, 10, 10, 30]
    scores = np.array([[9, -1], [-3, -1], [-3, 5], [-4, 2]])
    # At 10, distinct evidence averages to (3, 2). Replaying just the
    # first scan would make the naive scan average favor the other candidate.
    replay = [3, 0, 2, 0, 1, 0]
    assert scores[replay, 0].mean() > 0
    for rows in (np.arange(4), replay, replay[::-1]):
        doses = collapse_doses(ce[rows], scores[rows], [0, len(rows)])
        np.testing.assert_array_equal(doses.scores, [[3, 2], [-4, 2]])
        np.testing.assert_array_equal(doses.mean(), [[-0.5, 2]])
        alone = collapse_doses(ce[rows], scores[rows, 0], [0, len(rows)])
        np.testing.assert_array_equal(alone.mean(), doses.mean()[:, 0])


def test_step_permutations_equal_mean_and_adjacent_series():
    ce = np.array(
        [
            [20, 0, 0, 0, 0, 0],
            [30, 10, 30, np.nan, 0, 0],
            [0, 10, 0, 30, 0, 0],
            [10, 0, 0, 0, 0, 0],
            [20, 0, 0, 0, 0, 0],
        ]
    )
    scores = np.array([7, 1, -3, 3, -8])
    out = collapse_doses(ce, scores, [0, 4, 5])
    np.testing.assert_array_equal(out.off, [0, 3, 4])
    np.testing.assert_array_equal(out.ce[:, :2], [[10, 0], [10, 30], [20, 0], [20, 0]])
    assert not out.ce[:, 2:].any()
    np.testing.assert_array_equal(out.scores, [3, -1, 7, -8])
    np.testing.assert_array_equal(out.mean(), [3, -8])
    rows = [2, 3, 0, 1, 4]
    shuffled = collapse_doses(ce[rows, ::-1], scores[rows], [0, 4, 5])
    np.testing.assert_array_equal(shuffled.ce, out.ce)
    np.testing.assert_array_equal(shuffled.scores, out.scores)
    np.testing.assert_array_equal(shuffled.off, out.off)
    again = collapse_doses(out.ce, out.scores, out.off)
    np.testing.assert_array_equal(again.mean(), out.mean())


def test_candidate_exchange_and_cancellation():
    ce = np.ones((4, 6))
    scores = np.array([1e16, 1, -1e16, 1])
    for sign in (-1, 1):
        out = collapse_doses(ce, sign * scores, [0, 4])
        np.testing.assert_array_equal(out.mean(), [sign / 3])


@pytest.mark.parametrize("bad", [0, np.nan, -1, np.inf])
def test_invalid_or_unknown_setting(bad):
    with pytest.raises(ValueError):
        collapse_doses(np.full((1, 6), bad), [1], [0, 1])


@pytest.mark.parametrize("off", [[0, 0, 2], [1, 2], [0, 1], [0, 2, 1, 2], [0.0, 2.0]])
def test_invalid_boundaries(off):
    with pytest.raises(ValueError, match="offsets"):
        collapse_doses(np.ones((2, 6)), [1, 2], off)


def test_no_silent_broadcast_or_missing_evidence():
    with pytest.raises(ValueError, match="six"):
        collapse_doses(np.ones((1, 6)), [1, 2], [0, 2])
    with pytest.raises(ValueError, match="nonfinite"):
        collapse_doses(np.ones((2, 6)), [1, np.nan], [0, 2])
