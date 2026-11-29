import itertools
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from rdkit import Chem

from casmi.structure.graph import _columns, clipped, drawn_graph
from scripts.diffspec_align.geometry import GraphStore, _project, _random_fragment


class ExampleCache:
    root = "fixture"

    def __init__(self, drawings):
        self.table = pl.DataFrame({"smiles": drawings, "row": np.arange(len(drawings))})
        self.data, lengths = _columns([drawn_graph(Chem.MolFromSmiles(s)) for s in drawings])
        self.data.update({name: np.r_[0, lens.cumsum()] for name, lens in lengths.items()})

    def columns(self):
        return self.data

    def generation(self):
        return "fixture"

    def found(self, keys):
        return self.table.filter(pl.col("smiles").is_in(keys.implode()))


def test_batch_donor_order_rejects_different_drawings_and_preserves_clipped_features():
    source = GraphStore(ExampleCache(["[NH3+]CCO", "OCC[NH3+]", "CC"]))
    cached = source.columns
    native = SimpleNamespace(atom_feat=clipped(cached["atom"]), atom_off=cached["atom_off"],
                             bonds=cached["bond"], bond_feat=cached["bond_feat"], bond_off=cached["bond_off"])
    rows = np.array([0, 1, 0, 2, -1], np.int64)
    draws = np.array([0, 1, 1, 0, 2], np.int64)
    np.testing.assert_array_equal(source.donor_orders(rows, native, draws), [True, True, False, False, False])


@pytest.mark.slow(reason="includes the first compilation of the packed graph and fragment kernels")
def test_fragment_delta_tracks_attachment_with_no_exact_cut_gate():
    ref = "NCCOCCSC"
    added = "NCCOC(C)CSC"
    moved = "NCCOC(C)CS"
    graph = GraphStore(ExampleCache([ref, added, moved]))
    rows = graph.rows([added, moved, ref, None])
    np.testing.assert_array_equal(rows, [1, 2, 0, -1])
    left = np.array([[[0b00001111], [0b00111000], [0b11000000], [0b11111111]]], dtype=np.uint64)
    out, counts = graph.encode(rows, np.zeros(4, np.int64), left, np.zeros_like(left), np.zeros(4, np.int64))
    np.testing.assert_array_equal(counts[:, 1], [8, 8, 8, 0])
    assert int(counts[0, 0]) == 8
    np.testing.assert_allclose(out[0, :3, 2], [0., 14.01565, 0.], atol=.001)
    np.testing.assert_allclose(out[1, :3, 2], [0., 14.01565, -14.01565], atol=.001)
    assert out[0, 1, 0] > out[0, 0, 0]
    assert out[0, 0, 1] > out[0, 1, 1]
    assert (out[0, :3, 4] > .0).all()
    assert not out[:, 3].any()
    assert not out[2:].any()


def test_donor_symmetry_keeps_supported_but_nonlocalized_fragments():
    graph = GraphStore(ExampleCache(["c1ccccc1", "Oc1ccccc1"]))
    low = np.array([[[0b111], [0b111000]]], dtype=np.uint64)
    out, counts = graph.encode(np.array([1]), np.array([0]), low, np.zeros_like(low), np.zeros(1, np.int64))
    np.testing.assert_array_equal(counts, [[6, 6]])
    np.testing.assert_allclose(out[..., :2], 0., atol=1.e-6)
    assert (out[..., 4] > 0).all()


def test_size_matched_fragment_expectation_and_high_atom_word():
    v = np.array([1., .25, .5, 0.])
    expected = [np.mean([np.prod(group) for group in itertools.combinations(v, k)]) for k in range(5)]
    np.testing.assert_allclose(_random_fragment(v), expected)
    touches = np.zeros(65)
    touches[64] = 1.
    out = np.zeros((2, 5), np.float32)
    _project(np.zeros((2, 1), dtype=np.uint64), np.array([[1], [2]], dtype=np.uint64),
             touches, 1. - touches, 10. * touches, np.ones(65), 1., out)
    np.testing.assert_allclose(out[0], [64. / 65., -64. / 65., 10., 1., 1.], atol=1.e-7)
    assert not out[1].any()
