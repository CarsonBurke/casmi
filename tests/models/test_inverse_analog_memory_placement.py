from types import SimpleNamespace

import numpy as np

from casmi.models.inverse import analog_memory_placement as m


def run(loss):
    def idx(op):
        return np.flatnonzero(m.edit.RULES[:, 0] == op)[0]

    changes = np.array(
        [[idx(m.edit.ADD), 0, -1, -1], [idx(m.edit.CONTRACT), 2, 0, 1], [idx(m.edit.INSERT), 0, 2, 0]]
    )
    scores = np.zeros((3, m.COLUMNS), np.float64)
    hits = np.zeros((3, 8), np.uint8)
    hits[:, 1] = [0, 0, 1]
    masks = np.array([[1, 0], [4, 0]], np.uint64)
    scratch = np.zeros(256)
    amount = m.pair(masks, 0, hits, loss, 70.0, 1.0, changes, scores, np.empty(256, np.int32), scratch)
    assert not scratch.any() and amount == 1
    return scores


def test_joint_origin_requires_a_single_explanation_for_both_endpoints():
    for loss in (0, 1):
        y = run(loss)
        assert (y[:, :3] == 0.5).all()
        assert y[2, 3] == 0 and y[0, 3] == 0.5
        assert np.allclose(y[:, 4], np.log(0.1 + 0.9 * y[:, 3]))


def test_mass_displacement_is_a_signed_vector_not_a_nominal_mass():
    donors = SimpleNamespace(whole=np.zeros((3, 24), np.uint8))
    donors.whole[:, 6] = 128
    donors.whole[:, 8:10] = [[6, 8], [6, 6], [6, 8]]
    donors.whole[2, 0] = 1
    rows = SimpleNamespace(rows=np.array([[0, 1, 2, -1], [0, 1, 2, -1]]))
    f = np.zeros((2, 16), np.int16)
    f[:, :2] = [[6, 6], [6, 8]]
    q, j, parents, index, rules = m.groups(f, rows, donors, np.array([0, 1]))
    assert q.tolist() == [0, 1] and j.tolist() == [0, 1]
    for t, d in enumerate((-2, 2)):
        assert (m.edit.DELTA[rules == parents[index[t], 1], 1] == d).all()
