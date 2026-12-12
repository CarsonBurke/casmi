"""Generated chemistry uses the same carrier and direction measurements as the catalogue."""

import numpy as np
import pytest

from casmi import chem
from casmi.physics import precursor_iso_ppm as isotope
from scripts.discovery import observed_geometry_novel as novel


def _graphs():
    atom = np.zeros((6, 9), np.int8)
    atom[:, 2] = 2
    atom[[0, 2], 2] = 3
    bond = np.array([[0, 1], [1, 2], [0, 1], [1, 2], [2, 0]], np.uint8)
    flags = np.zeros((5, 3), np.int8)
    flags[:, 0] = 1
    flags[2:, 2] = 1
    return dict(
        atom=atom,
        atom_off=np.array([0, 3, 6]),
        bond=bond,
        bond_off=np.array([0, 2, 5]),
        bond_feat=flags,
        status=np.zeros(2, np.uint8),
    )


def _ions():
    values = np.zeros((2, 96, 16), np.float32)
    for owner in (0, 1):
        parent = chem.formula_mass({"C": 3, "H": 6 + 2 * owner}) + chem.PROTON + isotope.DM_C13
        for p in (0, 1):
            mass = chem.formula_mass({"C": 1, "H": 2}) + chem.PROTON + p * isotope.DM_C13
            values[owner, p, :8] = mass, parent - mass, parent, 0.1, 0.5, 0, 6, 1
    return values


@pytest.mark.slow(reason="Compile both exact native boundary operators")
def test_same_physical_projection_with_local_ids(monkeypatch):
    cols = _graphs()
    index = np.array([[2, 0, 1, 0], [1, 2, 0, 0]], np.int32)
    v, pair, graph = novel.prepare(cols, index, _ions())
    assert all(x.flags.writeable for x in cols.values())
    assert v.sid.tolist() == [-1, 1, 2]
    assert np.array_equal(v.restore(v.index), index)
    assert graph.index.tolist() == [[0, 0, 0], [0, 2, 0], [2, 3, 1]]
    assert len(graph.words) == 10 and len(graph.span) == 1

    def tiles(root, sid, pin):
        assert sid.tolist() == [1, 2]
        for x in cols.values():
            x.setflags(write=False)
        yield slice(0, 2), cols

    monkeypatch.setattr(novel.physical.native, "ordered", tiles)
    ref, paired = novel.physical.build("", np.where(index, index, -1), "", _ions())
    for a, b, fields in (
        (v, ref, "owner values position index cut_off cuts sites mask channel isotope hits hit_off"),
        (pair, paired, "ring ring_off group exposure hits off isotope"),
    ):
        for name in fields.split():
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


@pytest.mark.slow(reason="Compile the empty raw profile assignment")
def test_vacant_menus_need_no_gpu():
    columns = {name: value[: int(name.endswith("_off"))] for name, value in _graphs().items()}
    empty = np.zeros((2, 129), np.int32)
    inputs = novel.prepare(columns, empty, _ions())
    assert np.array_equal(novel.infer(inputs, None, None, None), empty)
    assert inputs[2].index.tolist() == [[0, 0, 0]]


def test_incorrect_local_index_or_graph_rejected():
    columns = _graphs()
    index = np.array([[1, 1], [0, 1]], np.int32)
    with pytest.raises(ValueError, match="unreferenced"):
        novel.prepare(columns, index, _ions())
    index[0, 0] = -1
    with pytest.raises(ValueError, match="drawing axis"):
        novel.prepare(columns, index, _ions())
    index[0, 0] = 2
    columns["bond_off"][-1] += 1
    with pytest.raises(ValueError, match="bond"):
        novel.prepare(columns, index, _ions())
