import numpy as np
import pytest

from casmi.models.inverse import local_contacts as c


def test_digest_contacts_survive_low_bit_collision_and_role_veto():
    table = np.array([4, 7, 13, 1031, 7, 13, 29], np.uint64)
    wanted = np.array([13, 7, 3], np.uint64)
    sid, graph = c.contacts(table, wanted, bits=2)
    assert sid.tolist() == [1, 2, 4, 5]
    assert graph.tolist() == [1, 0, 1, 0]
    ix = c.regions(sid, graph, [np.array([1, 4]), np.array([2])], [np.arange(3), np.arange(3)], 3)
    assert ix.tolist() == [True, False, False, True, True, False]


def test_parent_opportunities_average_symmetric_outputs_and_preserve_sources():
    price = np.array([10.0, 12.0])
    info = c.support(
        price,
        np.array([0, 1, 1]),
        np.array([0, 0, 2]),
        np.array([0, 0, 1]),
        np.array([-2.0, -2.0]),
        np.array([2, -1]),
        np.array([-1, 0]),
        np.array([0.0, 0.0, 0.15]),
        np.array([0.3]),
    )
    assert np.allclose(info["chance"], [0.5, 1.5])
    assert info["contacts"].tolist() == [[1, 0, 0], [1, 0, 1]]
    assert np.allclose(info["spectral"], [0.0, 0.5])
    out = c.scores(price, info, np.array([False, True]))
    assert np.allclose(out[:, 0], [10, 8, 8 + np.log(.5)])
    assert np.isneginf(out[:, 1]).all()
    with pytest.raises(ValueError, match="different precursor"):
        c.support(
            price,
            np.array([0, 1, 1]),
            np.array([0, 0, 2]),
            np.array([0, 0, 1]),
            np.array([-1.0, -2.0]),
            np.array([2, -1]),
            np.array([-1, 0]),
            np.array([0.0, 0.0, 0.15]),
            np.array([0.3]),
        )
