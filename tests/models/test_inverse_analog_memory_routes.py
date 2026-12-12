from types import SimpleNamespace

import numpy as np
import pytest

from casmi.core.chem import ELEMENT_MASSES, parse_adduct
from casmi.models.inverse import analog_memory_routes as model


def fixture():
    f = np.zeros((3, 2, 16), np.int16)
    f[0, 0, :2] = [8, 14]
    f[2, 1, :2] = [9, 16]
    sid = np.array([[8, -1], [-1, -1], [-1, 9]])
    a = SimpleNamespace(formula=f, sid=sid, mass=f @ ELEMENT_MASSES)
    return a, np.array([0, 2]), ("[M+H]+", "[M-H]-")


def test_multiple_carriers_repeated_observations_and_empty_owners():
    a, live, vocab = fixture()
    q = np.array([0, 0, 1])
    ad = np.array([0, 1, 0])
    mz = np.array([parse_adduct(vocab[i]).ion_mz(a.mass[2, 1]) for i in ad])
    out = model.from_observations(a, live, (q, ad, mz), vocab)
    assert set(out.owner) == {0}
    assert (out.column == 0).all()
    assert len(out.rule) == len(np.unique(out.rule))
    assert (out.narrow & np.all(out.formula == a.formula[2, 1], axis=1)).any()
    with pytest.raises(ValueError):
        model.from_observations(a, live[:1], (q, ad, mz), vocab)


def test_sparse_empty_support_and_overlapping_ranges():
    a, live, vocab = fixture()
    out = model.from_observations(a, live, (np.array([1]), np.array([0]), np.array([999.0])), vocab)
    assert out.formula.shape == (0, 16)
    i, j = model._range(np.array([-3.0, -1.0, -1.0, 1.0]), np.array([8.0, 9.0]), np.array([7.0, 10.0]))
    assert i.tolist() == [0, 0, 1] and j.tolist() == [1, 2, 3]
