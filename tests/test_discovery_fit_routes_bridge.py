from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from casmi import chem
from scripts.discovery import fit_routes_bridge_graph as geometry
from scripts.discovery import fit_routes_bridge_match as projection
from scripts.discovery import observed_bridge as bridge
from scripts.discovery import observed_bridge_channel as channel


def cycle(broken):
    atom = np.zeros((4, 9), np.int8)
    atom[:, 1:3] = 2
    bond = np.array([[0, 1], [1, 2], [2, 0], [2, 3]], np.uint8)
    features = np.array([[1, 0, 1], [1, 0, 1], [1, 0, 1], [1, 0, 0]], np.int8)
    if broken:
        features[1, 2] = 0
    cols = dict(
        status=np.zeros(1, np.uint8),
        atom=atom,
        bond=bond,
        bond_feat=features,
        atom_off=np.array([0, 4]),
        bond_off=np.array([0, 4]),
    )
    for col in cols.values():
        col.flags.writeable = False
    return cols


def masks(n):
    return geometry.Masks(
        np.full(n, -1, np.int32),
        np.empty(0, np.int64),
        dict(frag_off=np.zeros(1, np.int64), frag_lo=np.empty(0, np.uint64), frag_hi=np.empty(0, np.uint64)),
    )


@pytest.mark.slow(reason="Physical K1 and K2 Numba kernels")
def test_bad_ring_flag_certificate_and_same_endpoint_repair():
    bad = cycle(True)
    _, first, sites, (off, ring, group, exposure), witness = geometry.native(bad, masks(1), slice(0, 1))
    assert bad["bond_feat"][1, 2] == 0
    np.testing.assert_array_equal(witness, [[0, 1, 1, 2, 1]])
    assert len(first.cuts) == 1
    assert exposure.tolist() == [[0, 6]]
    _, other, tokens, coord, valid = geometry.native(cycle(False), masks(1), slice(0, 1))
    assert not len(valid)
    for key in ("cuts", "cut_off", "mask", "whole"):
        np.testing.assert_array_equal(getattr(first, key), getattr(other, key))
    for got, want in zip((off, ring, group, exposure), coord, strict=True):
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(tokens, sites)
    forged = dict(
        frag_off=np.array([0, 3]), frag_lo=np.array([15, 8, 7], np.uint64), frag_hi=np.zeros(3, np.uint64)
    )
    with pytest.raises(ValueError, match="unexplained"):
        geometry.inventory(cycle(False), np.zeros(1, np.int32), forged)


@pytest.mark.slow(reason="First-call incidence assembly and closure")
def test_prefix_and_graph_interleaving():
    cols = cycle(False)
    row, k, first, off, wide = geometry.bounds(
        np.array([-1, 0], np.int32), dict(**cols, frag_off=np.array([17, 87]))
    )
    assert row.tolist() == [-1, 0] and first[0] == 17 and off.tolist() == [0, 9] and k[0] == 3 and not wide[0]
    _, part, sites, _, _ = geometry.native(cols, masks(1), slice(0, 1))
    prior = np.array([0, -1, 0], np.int32)
    merged, new = geometry.interleave(part, sites, prior, part, sites)
    np.testing.assert_array_equal(merged.cut_off, [0, 1, 2, 3])
    np.testing.assert_array_equal(merged.cuts, np.repeat(part.cuts, 3, 0))
    np.testing.assert_array_equal(merged.mask, np.repeat(part.mask, 3, 0))
    np.testing.assert_array_equal(new, np.repeat(sites, 3, 0))


def physical():
    whole = np.zeros((3, 24), np.uint8)
    whole[1, 5:10] = (2, 128, 0, 2, 6)
    whole[2, 5:10] = (3, 128, 0, 3, 8)
    cuts = np.zeros((2, 24), np.uint8)
    cuts[:, :10] = 1, 0, 1, 0, 1, 1, 128, 0, 1, 3
    v = np.zeros((4, 96, 16), np.float32)
    p = chem.formula_mass({"C": 2, "H": 6}) + chem.PROTON
    m = chem.formula_mass({"C": 1, "H": 3}) + chem.PROTON
    for row, prec in enumerate((p, p, p + 1.003355, p + 21.981943)):
        v[row, 0, :8] = m, prec - m, prec, 0.12, 0.3, 0, 6, 1
    idx = np.array([[0, 0, 0], [1, 2, 0], [2, 1, 0], [1, 2, 0]], np.int32)
    return bridge.Inputs(
        np.array([-1, 14, 20], np.int32),
        None,
        v,
        whole,
        np.array([0, 0, 1, 2], np.int32),
        cuts,
        None,
        idx,
        None,
        None,
    )


@pytest.mark.slow(reason="First-call raw carrier solver and CSR transport")
def test_only_unchanged_owner_structure_and_assignment_are_reusable():
    raw = physical()
    old_index = raw.index.copy()
    old_index[:, 1] = 0
    hit_off, hits = bridge.incidence(old_index, raw.values, raw)
    old = replace(raw, index=old_index, hit_off=hit_off, hits=hits)
    new = projection.assign(raw, old, np.arange(3, dtype=np.int32), 1, 4)
    expected = channel.condition(replace(raw, index=raw.index[1:], values=raw.values[1:]))
    np.testing.assert_array_equal(new["owner"], expected.owner + 1)
    for key in ("index", "values", "channel", "heavy", "hit_off", "hits", "isotope"):
        np.testing.assert_array_equal(new[key], getattr(expected, key))
    pos = new["position"]
    assert new["reuse"][pos == 3][0] == 3
    assert new["reuse"][pos == 4][0] == -1
    assert new["reuse"][pos == 7][0] == -1
    assert new["reuse"][pos == 9][0] == -1
    bad = SimpleNamespace(values=raw.values.copy())
    bad.values[1, 0, 0] += 1
    with pytest.raises(ValueError, match="source peaks"):
        projection.assign(raw, bad, np.arange(3, dtype=np.int32), 1, 4)
