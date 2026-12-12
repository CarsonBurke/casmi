import numpy as np

from scripts.discovery import branch_mass_exchange as crossover


def test_missing_one_sided_and_reciprocal_controls():
    sid = np.array([[8, 12, 4], [4, 8, 11], [10, 4, 8], [4, -1, -1]])
    labels = np.array([0, 0, 0, 3])
    where, slots = crossover.reciprocal(sid, labels, np.array([0, 0, 0]), np.array([1, 2, 3]))
    assert where.tolist() == [True, False, False]
    assert np.array_equal(sid.ravel()[slots], [[[8, 4], [4, 8]]])


def test_deduplication_and_owner_specific_normalization():
    sid = np.array([[1, 2, 3], [2, 1, 3], [3, 2, 1]])
    _, slots = crossover.reciprocal(sid, np.zeros(3, int), np.array([0, 0]), np.array([1, 2]))
    peaks = np.zeros((3, 2, 16), np.float32)
    peaks[:, 0, 0] = 100
    peaks[:, 0, 2] = 200
    peaks[:, 0, 3] = [4, 5, 6]
    peaks[:, 0, 7] = 1
    cuts = np.zeros((3, 24), np.uint8)
    hits = np.zeros((2, 8), np.uint8)
    hits[:, 3] = 4
    columns = dict(
        whole=np.zeros((4, 24), np.uint8),
        cuts=cuts,
        cut_off=np.array([0, 0, 1, 2, 3]),
        hits=hits,
        hit_off=np.array([0, 1, 1, 1, 2, 2, 2, 2, 2, 2]),
    )
    counts, valid, delta, work = crossover.sections(sid, slots, peaks, columns)
    assert work == dict(comparisons=2, scored=7, drawings=3)
    assert not counts.any() and valid.all()
    assert delta[:, :, 0, 0].tolist() == [[1, 1], [1, 0]]
    assert not delta[:, :, 1:].any()


def test_half_ties_and_candidate_offsets_cancel():
    contrast = np.array([[1, 1], [3, -2], [0, -1], [4, -4]], float)
    a = crossover.score(contrast)
    b = crossover.score(contrast + np.array([-8, 8]))
    assert a["assignment"] == b["assignment"] == 0.625
    assert a["gap"] == b["gap"]
    assert a["both"] == 1 and b["both"] == 0
