import numpy as np
import pytest

from scripts.discovery import deployment_catalogue as physical


def test_missing_never_returns_an_alternative_molecular_formula():
    query = np.array([b"Z", b"B", b"A", b"X"])
    cert = np.array([16, 20, 11, 23])
    tags = np.array([[3, 4], [5, 6], [7, 8], [9, 10]])
    rows = np.array([22, 24, 25, 28, 31])
    labels = np.array([b"Z", b"C", b"B", b"B", b"A"])
    same = np.array([16, 20, 20, 20, 11])
    formulas = np.array([[3, 4], [5, 6], [5, 5], [5, 6], [7, 9]])
    path = query, cert, tags, rows, labels, same, formulas
    sid, off, alternatives = physical.assignments(*path)
    assert sid.tolist() == [22, 28, -1, -1]
    assert off.tolist() == [0, 1, 3, 4, 4]
    assert alternatives.tolist() == [22, 25, 28, 31]
    same[0] = 20
    with pytest.raises(ValueError):
        physical.assignments(*path)
    same[0] = 16
    labels[1] = b""
    with pytest.raises(ValueError):
        physical.assignments(*path)
    labels[1] = b"C"
    formulas[2] = [5, 6]
    with pytest.raises(ValueError):
        physical.assignments(*path)
