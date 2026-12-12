"""Joint stream ordering, pad recovery and byte parity with split pathways."""

import numpy as np
import pytest

from casmi import chem
from casmi.physics import precursor_iso_ppm as isotope
from scripts.discovery import observed_two_portable as shared


def _graph(cycle):
    atoms = np.zeros((3, 9), np.int8)
    atoms[:, 2] = 2
    if not cycle:
        atoms[[0, 2], 2] = 3
    edges = np.array([[0, 1], [1, 2], [2, 0]], np.uint8)[: 2 + cycle]
    features = np.zeros((len(edges), 3), np.int8)
    features[:, 0] = 1
    features[:, 2] = int(cycle)
    cols = dict(
        status=np.zeros(1, np.uint8),
        atom=atoms,
        atom_off=np.array([0, 3]),
        bond=edges,
        bond_off=np.array([0, len(edges)]),
        bond_feat=features,
    )
    for x in cols.values():
        x.flags.writeable = False
    return cols


@pytest.mark.slow(reason="Compile both native graph paths on first use")
def test_pooled_graph_scan_matches_each_path(monkeypatch):
    calls = []

    def tiles(root, sid, pin):
        calls.append(sid.copy())
        assert pin == "catalogue" and sid.tolist() == [0, 9]
        yield slice(0, 1), _graph(False)
        yield slice(1, 2), _graph(True)

    monkeypatch.setattr(shared.native, "ordered", tiles)
    sid = np.array([[9, 0, 0], [0, -1, 9]], np.int32)
    values = np.zeros((2, 96, 16), np.float32)
    for q in range(2):
        pmz = chem.formula_mass({"C": 3, "H": 6 + 2 * q}) + chem.PROTON + isotope.DM_C13
        for p in range(2):
            mass = chem.formula_mass({"C": 1, "H": 2}) + chem.PROTON + p * isotope.DM_C13
            values[q, p, :8] = mass, pmz - mass, pmz, 0.1, 0.5, 0, 6, 1
    first, second = shared.build("", sid, "catalogue", values)
    assert len(calls) == 1
    assert np.array_equal(first.sid[first.restore(first.index)], sid)
    old = shared.modal.condition(shared.bridge.build("", sid, "catalogue", values))
    paired = shared.secondary.build(old, root="", pin="catalogue")
    assert len(calls) == 3 and np.any(second.isotope)
    for a, b, fields in (
        (first, old, "owner position index values sites whole cut_off cuts mask hits hit_off isotope"),
        (second, paired, "ring ring_off group exposure off hits isotope"),
    ):
        for key in fields.split():
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))


def test_empty_and_bad_tile_order(monkeypatch):
    def missing(root, sid, pin):
        if len(sid):
            yield slice(1, 2), _graph(False)

    monkeypatch.setattr(shared.native, "ordered", missing)
    values = np.zeros((2, 96, 16), np.float32)
    first, second = shared.build("", np.full((2, 2), -1, np.int32), "", values)
    assert not first.index.any() and not second.off.any() and not len(second.ring)
    with pytest.raises(ValueError, match="nonsequential"):
        shared.build("", np.ones((2, 2), np.int32), "", values)
