import numpy as np
import pytest

from scripts.discovery import valence_assembly_issue as issue


def test_same_physical_multiple_routes_and_consumers():
    q = np.array([2, 3, 5, 3, 2, 1, 2, 5])
    f = np.array([7, 5, 3, 9, 5, 7, 7, 5])
    output = np.zeros(len(q), np.int64)
    seen = []
    for keys, owners, users, slots, index in issue.schedule(q, np.arange(len(q)), f, 2):
        output[index] = 100 * owners[users] + keys[slots]
        seen.extend(keys.tolist())
    assert sorted(seen) == sorted(set(f.tolist()))
    assert np.array_equal(output, 100 * q + f)


def test_crossed_assignment_and_holes_fail():
    plan = dict(who=np.array([23, 15]), role=np.array([1, 0]))
    refs = np.full((2, 2, issue.K), -1, np.int32)
    refs[0, 0, 0] = 0
    refs[1, 1, 0] = 1
    part = dict(rows=np.array([1, 0]), maker=np.array([[0, 0], [1, 1]]), refs=refs)
    issue.check(plan, part)
    part["rows"] = np.array([0, 1])
    with pytest.raises(ValueError, match="crossed"):
        issue.check(plan, part)
    part["rows"] = np.array([1, 0])
    refs[1, 1, 2] = 1
    with pytest.raises(ValueError, match="addresses"):
        issue.check(plan, part)
