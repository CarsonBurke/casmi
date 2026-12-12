import numpy as np

from scripts.discovery import multiplex_residual as residual


def sample(rows, mode):
    return residual.obs.Peaks(
        np.full(len(rows), 200.0),
        np.full(len(rows), mode, np.int8),
        np.r_[0, np.cumsum([len(r) for r in rows])],
        np.concatenate(rows),
        np.ones(sum(map(len, rows)), np.float32),
    )


def test_both_containment_directions_and_event_identity():
    x = np.arange(1.0, 9.0)
    a = sample([x], 1)
    b = sample([np.r_[x, 10]], -1)
    flags = np.zeros(1, np.uint8)
    residual.check(a, a, np.array([0]), flags)
    assert flags[0] == 0
    residual.check(a, b, np.array([-1]), flags)
    assert flags[0] == 2
    flags[0] = 0
    residual.check(b, a, np.empty(0, np.int32), flags)
    assert flags[0] == 2
    residual.check(a, a, np.empty(0, np.int32), flags)
    assert flags[0] == 3
