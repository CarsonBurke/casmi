from types import SimpleNamespace

import numpy as np

from scripts.discovery import selection_depth_grade as depth


def test_ragged_credit_stress_and_alias_agree_with_standard_judge():
    m = SimpleNamespace(
        sid=np.arange(9),
        groups=np.array([1, 2, 1, 2, 1, 2, 4, 1, 2]),
        scores=np.array([1, 1, 1, 0, 0, 5, 4.0, 4, 3]),
        offset=np.array([0, 4, 4, 5, 9]),
    )
    d = SimpleNamespace(delta=np.zeros(9, np.float32), source=np.array([-1, 1, 2, 3, 0, 0, -1, 2, 3]))
    target = np.array([1, 9, 9, 2])
    p = depth.Panel(m, d, target)
    for length in (2, 3, 4):
        counts = np.minimum(length, p.size)
        result = p.row(counts)
        m0 = SimpleNamespace(sid=np.full((4, length), -1, int), groups=np.full((4, length), -1, int))
        z = np.zeros_like(m0.sid, float)
        keep = p.p < length
        addr = (p.q[keep], p.p[keep])
        m0.sid[addr] = m.sid[keep]
        m0.groups[addr] = m.groups[keep]
        z[addr] = m.scores[keep]
        old = depth.judge.grade.outcome(m0, np.minimum(target, length), z)
        for key, v in result.items():
            np.testing.assert_array_equal(old[key], v)
        report = p.stress(np.full(4, 0.25), dict(base=counts))
        assert report["0.001"]["base"]["rows"] > 0
