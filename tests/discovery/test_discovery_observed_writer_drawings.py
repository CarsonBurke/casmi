"""The exact normalized drawing and canonical atom order must survive generation."""

import numpy as np
import pytest
from rdkit import Chem

from casmi.inverse import completion_raw_export as export
from casmi.inverse.local_contacts import graph_code
from casmi.structure.graph import drawn_graph
from scripts.discovery import observed_writer_drawings as writer
from scripts.discovery import observed_writer_portable_records as portable
from scripts.discovery import observed_writer_records as records


def material(names):
    codes = [graph_code(*drawn_graph(Chem.MolFromSmiles(s))) for s in names]
    return np.concatenate(codes).astype(np.int32), np.r_[0, np.cumsum(list(map(len, codes)), dtype=np.int64)]


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(records, "read", portable.read)


def test_positions_invalid_and_reuse_both_sources(monkeypatch):
    raw, off = material(["c1ccccc1O", "[O-]C(=O)C", "S", "[CH3]", "ClCCC(C)(N)C#N"])
    slots = np.array([[4, 5, 3, 5], [0, 2, 2, 0], [5, 4, 1, 1]], np.int32)
    names = [export.spell(export.key(raw[a:b])) for a, b in zip(off[:-1], off[1:], strict=True)]
    assert names[3] == ""
    result = writer.render(raw, off, slots)
    assert result.names.tolist() == np.array(["", *names], dtype=object)[slots].tolist()
    assert result.selected.tolist() == [0, 1, 2, 4]
    assert result.index.tolist() == [[0, 4, 3, 4], [0, 2, 2, 0], [4, 0, 1, 1]]
    for k, i in enumerate(result.selected):
        c = writer.gather(result.columns, np.array([k]))
        reference = drawn_graph(Chem.MolFromSmiles(names[i]))
        for key, x in zip(("atom", "bond", "bond_feat"), reference, strict=True):
            np.testing.assert_array_equal(c[key], x, strict=True)
    c = writer.subset(result, slice(0, 2))
    assert c.index.tolist() == [[0, 2], [0, 1], [2, 0]]
    assert c.selected.tolist() == [1, 4]
    assert c.columns["status"].shape == (2,)
    monkeypatch.setattr(portable, "_compute", lambda _: pytest.fail("duplicated normalization"))
    d = writer.render(raw, off, slots)
    np.testing.assert_array_equal(c.names, d.names[:, :2])


def test_nonempty_no_zero_and_all_empty():
    raw, off = material(["CCO", "CCCO"])
    x = writer.render(raw, off, np.array([[2, 1]], np.int32))
    assert x.index.tolist() == [[2, 1]]
    y = writer.render(raw, off, np.zeros((3, 2), np.int32))
    assert y.names.tolist() == [["", ""]] * 3
    assert y.selected.size == 0
    assert y.columns["bond_off"].tolist() == [0]
    z = writer.subset(y, slice(0, 1))
    assert z.columns["atom"].shape == (0, 9)


def test_invalid_axis_and_duplicate_proposals():
    raw, off = material(["C", "C"])
    for bad in ([[1, 2]], [[-1, 0]], [[2, 3]]):
        with pytest.raises(ValueError):
            writer.render(raw, off, np.array(bad, np.int32))


def test_noncanonical_certificate_fails_graph_check():
    raw, off = material(["CCO"])
    raw[1] |= 1 << 21
    x = writer.render(raw, off, np.ones((1, 1), np.int32))
    assert x.selected.size == 0 and x.names.item() == ""
