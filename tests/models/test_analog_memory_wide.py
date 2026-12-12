import numpy as np
import pytest

from casmi.inverse import analog_memory_wide as wide


def fixture():
    # Child A reached from donors 0,1,2. Child B from 0,1. Child C only 2.
    # Distinct operation classes: terminal addition, removal, insertion.
    rules = np.array([0, 1, 4])
    req = np.array([2, 1, 0, 1, 0, 2])
    return dict(
        counts=np.array([3, 2, 1, 0]),
        ptr=np.array([0, 3, 4, 4, 4]),
        key=np.array([1, 2, 5, 1]),
        pairs=np.array([2.5, 0.5, 0, 0]),
        natural=np.array([True, True, False]),
        tier=np.array([True, False, False]),
        width=np.array([2, 3, 4]),
        shift=wide.local_parent.INDEX.ravel()[rules],
        groups=np.array([0, 0, 0, 1, 1, 2]),
        req=req,
        moves=(rules[req] + 1).astype(np.uint64),
    )


def test_counts_unique_pairs_shared_children_and_other_sibling_density():
    z = wide.decompose(**fixture())
    t0, t1 = (np.sqrt(21) - 1) / 2, (np.sqrt(5) - 1) / 2
    for name, expected in dict(
        unique_pairs=[2, 0],
        cross_shift=[1.5, 0.5],
        cross_operation=[2.5, 0.5],
        natural_cross_shift=[0.5, 0.5],
        both_primary=[1, 0],
        effective=[1 + t0, 1 + t1],
        other_multiplicity=[t1 / 2, 0.75 * t0],
        natural_parents=[2, 2],
        primary_parents=[2, 1],
    ).items():
        np.testing.assert_allclose(z[:, wide.NAMES.index(name)], expected + [0, 0])


def test_refuse_deranged_formula_and_pair_mass():
    x = fixture()
    x["moves"][1] = 0
    with pytest.raises(ValueError, match="different formula"):
        wide.decompose(**x)
    x = fixture()
    x["pairs"][0] = 3
    with pytest.raises(ValueError, match="sibling evidence drift"):
        wide.decompose(**x)


def test_order_invariant_on_witness_permutations():
    x = fixture()
    original = wide.decompose(**x)
    for member in ("req", "moves"):
        x[member][:3] = x[member][:3][::-1]
    assert np.array_equal(original, wide.decompose(**x))
