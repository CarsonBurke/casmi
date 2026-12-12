import numpy as np
import pytest

from scripts.discovery import novel_parent_credit as grade
from scripts.discovery import unified_grade


def test_boundary_and_missing():
    x = np.r_[np.arange(50, 26, -1), [2.0, 2.000001, 1.999999], [1.0, 1.0]]
    correct = np.arange(len(x)) == 24
    off = np.array([0, 27, 27, 29])
    credit = grade.partial(off, x, correct)
    reference = [unified_grade.rank(x[s:e], correct[s:e]) for s, e in zip(off[:-1], off[1:], strict=True)]
    assert np.array_equal(credit, unified_grade.credit(np.array(reference)))
    assert np.isclose(credit[0, 0], 1 / 75)
    assert np.isclose(credit[0, 2], 1 / 3)
    assert not credit[1:].any()


def test_duplicate_key_fails():
    with pytest.raises((RuntimeError, ValueError, AssertionError), match="duplicate"):
        grade.partial(np.array([0, 2]), np.array([0.2, 0.1]), np.ones(2, bool))


def test_separate_mixtures():
    joint = np.array([[0.0, -np.inf], [0.0, -np.inf]])
    target = np.array([0, 2])
    writer = np.array([[2.0, 1.0]])
    links = dict(ptr=np.array([0, 1, 2]), slots=np.array([1, 0]))
    issued = dict(
        shift=np.array([[[-1.0, -3.0]], [[-1.0, -3.0]]]),
        physical=np.array([0, 1]),
        smiles=np.array([b"C", b"N"]),
        mixed_off=np.array([0, 2, 4, 6, 8]),
        mixed_position=np.array([2, 0, 0, 2, 0, 2, 0, 2]),
    )
    credit, written = grade.outputs(issued, writer, links, joint, target, np.array([False, True]), mixed=True)
    assert np.array_equal(grade.catalogue(joint, target), [[1, 1, 1], [0, 0, 0]])
    assert np.array_equal(credit[:, 0, :, 0], [[0.5, 1.0], [0.75, 0.5]])
    assert np.array_equal(written[:, 0, :, 0], [[1, 0], [0, 0]])
