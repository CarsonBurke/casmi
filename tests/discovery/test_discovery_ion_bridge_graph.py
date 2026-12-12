"""Compare physical K1 masks, formula and endpoint geometry on both source paths."""

import numpy as np
import pytest

from casmi import fragments
from casmi.structure import graph
from scripts.discovery import ion_bridge_graph as bridge


def _drawing(n, ring=False):
    atom = np.zeros((n, 9), np.int8)
    atom[:, 1:3] = 2
    atom[[0, -1], 1] = 1
    atom[[0, -1], 2] = 3
    atom[-1, :4] = [2, 1, 1, -1]
    atom[0, :4] = [3, 1, 1, 1]
    edge = np.c_[np.arange(n - 1), np.arange(1, n)].astype(np.uint8)
    feat = np.zeros((len(edge), 3), np.int8)
    feat[:, 0] = 1
    if ring:
        edge = np.vstack([edge, np.array([[3, 1]], np.uint8)])
        atom[[1, 3], 1] += 1
        atom[1:4, 4:7] = (1, 1, 3)
        feat = np.vstack([feat, np.array([[4, 1, 1]], np.int8)])
        feat[1:3] = (4, 1, 1)
    return atom, edge, feat


def _cols(drawings):
    cols, lengths = graph._columns(drawings)
    for k, v in lengths.items():
        cols[k] = np.r_[0, v.cumsum()]
    for column in cols.values():
        column.setflags(write=False)
    return cols


def _cache(drawings):
    reals = [fragments.enumerate_fragments(len(a), e[:, 0], e[:, 1], 1, 1024) for a, e, f in drawings]
    return dict(
        frag_lo=np.concatenate([r[0] for r in reals]),
        frag_hi=np.concatenate([r[1] for r in reals]),
        frag_off=np.r_[0, np.cumsum([len(r[0]) for r in reals])],
    )


def _one(drawings, row, frag=None):
    return bridge._part(
        np.arange(len(drawings), dtype=np.int32), np.array(row, np.int32), _cols(drawings), frag, False
    )[0]


@pytest.mark.slow(reason="first-call JIT of raw, cached, 128-bit bridge kernels")
def test_physical_cache_and_uncached_agree():
    drawings = [
        _drawing(n, ring) for n, ring in [(2, False), (7, True), (64, False), (68, False), (128, True)]
    ]
    frag = _cache(drawings)
    cached = _one(drawings, np.arange(len(drawings)), frag)
    direct = _one(drawings, [-1] * len(drawings))
    for k in ("cuts", "mask", "whole", "cut_off"):
        np.testing.assert_array_equal(getattr(cached, k), getattr(direct, k))
    for i, (atoms, edge, feat) in enumerate(drawings):
        a, b = cached.cut_off[i : i + 2]
        assert b - a == (feat[:, 2] == 0).sum()
        assert cached.whole[i, 5] == len(atoms)
        assert cached.whole[i, 6] == 128
        assert cached.whole[i, 7] == atoms[:, 4].sum()
        for cut, mask in zip(cached.cuts[a:b], cached.mask[a:b], strict=True):
            assert cut[0] < 48 and cut[1] < 48
            atom_mask = np.unpackbits(mask.view(np.uint8), bitorder="little")[: len(atoms)].astype(bool)
            assert atom_mask[cut[2]] and not atom_mask[cut[3]] and not atom_mask[0]
            assert cut[5] == atom_mask.sum()
            assert cut[6] == 128 + atoms[atom_mask, 3].sum()
            assert cut[7] == atoms[atom_mask, 4].sum()
            counts = np.bincount(atoms[atom_mask, 0], minlength=16)
            counts[1] += atoms[atom_mask, 2].sum()
            np.testing.assert_array_equal(cut[8:], counts)
            assert np.count_nonzero(atom_mask[edge[:, 0]] != atom_mask[edge[:, 1]]) == 1


def test_empty_component_and_oversize_are_explicit():
    atoms, edges, feat = _drawing(6)
    data = _one([(atoms, edges[:-1], feat[:-1])], [-1])
    assert data.whole[0, 0] == 1 and not data.cut_off[-1]
    with pytest.raises(ValueError, match="128"):
        _one([_drawing(129)], [-1])


def test_mask_crossing_mismatch_rejected():
    drawings = [_drawing(5)]
    frag = _cache(drawings)
    frag["frag_lo"][[1, 2]] = frag["frag_lo"][[2, 1]]
    with pytest.raises(ValueError, match="endpoints"):
        _one(drawings, [0], frag)
