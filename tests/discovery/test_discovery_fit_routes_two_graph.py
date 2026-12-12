"""Physical K2 extraction from a shared raw K1 graph chunk."""

import numpy as np
import pytest
from test_discovery_ion_two_cut import drawing, inventory

from casmi import fragments
from scripts.discovery.fit_routes_two_graph import Prefix, native


@pytest.mark.slow(reason="first-call JIT over the full 128-atom source")
def test_sparse_suffix_late_address_and_uncached_row():
    atom, bond, feat = drawing(68)
    body, expected = inventory(atom, bond, feat)
    lo, hi, kind, _, over = fragments.enumerate_fragments(len(atom), bond[:, 0], bond[:, 1], 2, 32768)
    assert not over
    k = np.flatnonzero(kind == 2)
    prefix = Prefix(
        np.array([2, -1], np.int32),
        np.array([0, k[0], k[0], k[-1] + 1]),
        lo,
        hi,
    )
    cols = dict(
        atom_off=np.arange(3) * len(atom),
        atom=np.tile(atom, (2, 1)),
        bond_off=np.arange(3) * len(bond),
        bond=np.tile(bond, (2, 1)),
        bond_feat=np.tile(feat, (2, 1)),
    )
    whole = np.tile(body.whole[1:], (2, 1))
    cuts = np.arange(3, dtype=np.int32) * len(body.cuts)
    direct = native(cols, whole, cuts)
    cached = native(cols, whole, cuts, prefix=prefix)
    for a, b in zip(direct, cached, strict=True):
        np.testing.assert_array_equal(a, b)
    off, ring, group, exposure = cached
    np.testing.assert_array_equal(off, np.arange(3) * len(expected.ring))
    np.testing.assert_array_equal(ring, np.tile(expected.ring, (2, 1)))
    np.testing.assert_array_equal(group, np.tile(expected.group, 2))
    np.testing.assert_array_equal(exposure, np.tile(expected.exposure[1:], (2, 1)))
    prefix.row[0] = len(prefix.prefix) - 1
    with pytest.raises(ValueError, match="cache address"):
        native(cols, whole, cuts, prefix=prefix)
