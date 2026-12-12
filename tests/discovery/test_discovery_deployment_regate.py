"""Projected prices and physical-slot identity, including empty owners and exact ties."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import deployment_regate as gate


def prefix(sid, positions, native):
    x = np.asarray(sid, np.int32)
    n = np.asarray(native, np.float32)
    return gate.menu(
        dict(
            sid=x, groups=x, positions=np.asarray(positions, np.int64), scores=n.astype(float) + 0.0, native=n
        )
    )


def example():
    old = prefix([[3, 4, -1], [8, 3, 5]], [[0, 1, -1], [5, 6, 7]], [[1.0, 3.0, 0.0], [2.0, 1.0, 3.0]])
    new = prefix([[4, 6, -1], [3, 5, 8]], [[1, 3, -1], [6, 7, 5]], [[7.0, 4.0, 0.0], [1.0, 2.0, 1.0]])
    return old, new


def test_addresses_can_change_energy_not_owner_or_structure():
    a, b = example()
    np.testing.assert_array_equal(gate.overlap(a, b), [[1, -1, -1], [1, 2, 0]])
    i = gate.support(dict(full=a, products=a), dict(full=b, products=b))
    assert i["new_work"] == 1 and i["full"]["new"] == 1
    b.positions[0, 0] = 6
    b.sid[0, 0] = 3
    with pytest.raises(ValueError, match="owner"):
        gate.overlap(a, b)


def test_repricing_uses_only_published_energy_coefficients_and_reapplies_integration():
    a, _ = example()
    base = dict(
        joint=a.scores, transfer=a.scores * 2, chemical=a.scores * 0.1, physical=np.zeros_like(a.scores)
    )
    values = np.zeros((6, 2, *a.sid.shape), np.float32)
    values[:, 0] = np.where(a.valid, 2.0, 0.0)
    values[:, 1, :, 0] = 3.0
    n = 2 * a.native
    fixed = gate.frozen((a, base, values), n, dict(joint=0.75, transfer=0.25))
    prices = dict(gate.fixed_prices(fixed))
    np.testing.assert_array_equal(prices["joint.base"], a.scores * 1.75)
    np.testing.assert_array_equal(prices["transfer.base"], a.scores * 2.25)
    np.testing.assert_array_equal(prices["joint.mixed.native"], prices["joint.base"] + values[0, 0])
    assert np.all(prices["joint.mixed.integrated"][:, 0] > prices["joint.mixed.native"][:, 0])
    assert not prices["joint.mixed.integrated"][~a.valid].any()
    n[0, 2] = 1
    with pytest.raises(ValueError, match="native"):
        gate.frozen((a, base, values), n, dict(joint=0.75, transfer=0.25))


def test_native_and_joint_preserve_physical_ties_and_source_carrier_counts():
    class Certificates:
        def __len__(self):
            return 4

        def __getitem__(self, ids):
            return ids

    routes = SimpleNamespace(
        owner=np.array([0, 0]),
        visible=np.array([1, 2]),
        probability=np.array([0.5, 0.5]),
        group=np.array([1, 3]),
    )
    bank = SimpleNamespace(ids=np.array([7]), sid=np.array([0, 1, 2]), search=SimpleNamespace(routes=routes))
    layout = SimpleNamespace(
        offsets=np.array([0, 3]),
        routes=np.array([0, 1]),
        route_off=np.array([0, 2]),
        starts=np.array([0, 1]),
        slot=np.array([0, 1, 3]),
        rows=3,
    )
    p = gate.Sweep.__new__(gate.Sweep)
    p.public = np.array([0.0, 1.0, 1.0, 0.0], np.float32)
    p.certs = Certificates()
    p.coeffs = {"joint": 0.9}
    z = np.zeros((3, 3), np.float32)
    x, _ = p.orders(bank, layout, z, np.zeros(3, np.float32), np.array([3.0, 0.0]))
    assert tuple(x) == gate.ORDERS
    assert x["native"].sid[0, :3].tolist() == [0, 1, 2]
    assert x["full"].sid[0, :3].tolist() == [1, 2, 0]
    assert x["products"].sid[0, :3].tolist() == [0, 1, 2]
    assert not x["full"].valid[0, 3:].any()
