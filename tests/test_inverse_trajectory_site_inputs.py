"""Native edge packing, directional transport and intact central segments."""

from types import SimpleNamespace

import numpy as np
import pytest

from casmi.inverse import trajectory_site_inputs as op


def example():
    # Carbon square 1-2-3-4, pendant O on 1 and N on 3, methyl on 4.
    a = np.zeros((7, 9), np.int8)
    a[:, 1:3] = 1, 2
    a[0, 0] = 3
    a[5, 0] = 2
    a[1:5, 1] = (3, 2, 3, 3)
    a[1:5, 5:7] = 1, 4
    a[:, 7:9] = 3, 4
    a[2, 4] = 1
    b = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 1], [5, 3], [6, 4]], np.uint8)
    c = np.zeros((7, 3), np.int8)
    c[:, 0] = 1
    c[1:5, 2] = 1
    c[2, 1] = 1
    c[1, 0] = 4
    cols = dict(atom=a, bond=b, bond_feat=c, atom_off=np.array([0, 7]), bond_off=np.array([0, 7]))
    s = np.zeros((3, 24), np.uint8)
    s[:, 2:5] = ((5, 3, 1), (1, 0, 1), (6, 4, 1))
    t = np.zeros((2, 24), np.uint8)
    t[:, 2:5] = ((2, 1, 4), (2, 3, 1))
    w = np.zeros((2, 24), np.uint8)
    w[1, 5] = 7
    one = SimpleNamespace(cuts=s, cut_off=np.array([0, 0, len(s)], np.int32), whole=w)
    two = SimpleNamespace(ring=t, ring_off=np.array([0, 0, len(t)], np.int32))
    return one, two, cols


def test_native_orientation_and_geometry():
    one, two, c = example()
    z = op.block(one, two, c, [1])
    assert z.offset.tolist() == [0, 7] and z.pairs.tolist() == [0, 3] and z.degree == 3
    assert (z.span & 127).tolist() == [2, 1, 1]
    # One shortest 1-3 connection crosses the conjugated 2-3 bond and
    # the other goes through 4. OR over shortest paths includes both tags.
    assert z.span[0] & (1 << 13)
    assert z.span[0] & (1 << 7)
    assert not (z.span[1] & (1 << 7))
    words = z.words
    assert np.array_equal(words[:6, 0] & 15, [2, 0, 0, 3, 0, 0])
    assert ((words[6:8, 0] >> 28) & 3).tolist() == [3, 3]
    assert ((words[8:10, 0] >> 30) & 3).tolist() == [3, 3]
    assert set(words[:, 1] >> 17) == set(range(14))
    for j in range(14):
        start = words[j, 1] & 1023
        width = (words[j, 1] >> 10) & 127
        star = words[start : start + width, 1] >> 17
        assert j in star
        assert np.all((words[star, 0] & ((1 << 28) - 1)) == (words[j, 0] & ((1 << 28) - 1)))


def test_rejects_wrong_physical_rows():
    one, two, columns = example()
    two.ring[1, 2:5] = one.cuts[0, 2:5]
    with pytest.raises(ValueError, match="repeated"):
        op.block(one, two, columns, [1])
