"""Cross-policy correction references, exact CSR restoration and sparse graph reads."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import deployment_regate_geometry as geometry
from scripts.discovery import deployment_regate_graph as graphs
from scripts.discovery import deployment_regate_support as support


def menu(rows):
    sid = np.asarray(rows, np.int32)
    valid = sid >= 0
    return SimpleNamespace(
        sid=sid,
        valid=valid,
        positions=np.where(valid, sid + np.arange(len(rows))[:, None] * 20, -1),
        groups=np.where(valid, 1, -1),
    )


def views():
    def group(products, full):
        return ({"products": menu(products), "full": menu(full)},)

    return dict(
        structure=group([[1, 2, 3], [5, 6, -1], [-1] * 3], [[2, 1, 4], [7, 5, -1], [-1] * 3]),
        mixed=group([[2, 4, 8], [8, 7, -1], [-1] * 3], [[2, 3, 9], [5, 8, -1], [-1] * 3]),
        balanced=group([[10, 9, 8], [8, 6, -1], [-1] * 3], [[11, 10, 1], [7, 8, -1], [-1] * 3]),
    )


def test_repeated_and_new_pairs_follow_original_policy():
    owner, sid, sentinel, lookup = support.index_role(views(), 3, 5, 3)
    assert sid.tolist() == [1, 8, 9, 10, 11, 5, 8]
    assert owner.tolist() == [0] * 5 + [1, 1]
    assert sentinel.tolist() == [5, 10, -1]
    assert lookup["mixed"]["products"].tolist() == [[-3, -7, 6], [11, -5, -1], [-1] * 3]
    assert lookup["mixed"]["full"].tolist() == [[-5, -4, 7], [-6, 11, -1], [-1] * 3]
    assert lookup["balanced"]["products"].tolist() == [[8, 7, 6], [11, -3, -1], [-1] * 3]
    assert lookup["balanced"]["full"].tolist() == [[9, 8, -6], [-5, 11, -1], [-1] * 3]
    row, slot = support.pack(owner, width=3)
    assert row.tolist() == [0, 0, 1]
    assert slot.tolist() == [[0, 1, 2], [3, 4, -1], [5, 6, -1]]


@pytest.mark.parametrize("change", ["alias", "address", "group", "roster"])
def test_reject_changed_rows(change):
    q = views()
    x = q["mixed"][0]["full"]
    if change == "alias":
        x.sid[0, 1] = x.sid[0, 0]
    if change == "address":
        x.positions[0, 0] += 1
    if change == "group":
        x.groups[0, 0] += 1
    if change == "roster":
        x.valid[0, 0] = False
    with pytest.raises(ValueError):
        support.index_role(q, 3, 0, 3)


def test_capture_and_splice():
    hits = np.arange(40, dtype=np.uint8).reshape(5, 8)
    iso = np.array([0, 2, 1, 1, 0], np.uint8)
    off = np.array([0, 2, 2, 4, 5], np.int32)
    old = geometry.combine([geometry.selected(off, hits, iso, np.asarray(i)) for i in ([3, 0], [1])])
    fresh = np.array([0, 0, 0, 2, 2], np.int32), hits[2:4], iso[2:4]
    w, h, y = geometry.depth.witness._stitch(np.array([1, 2, -1, 0]), old, fresh)
    np.testing.assert_array_equal(w, off)
    np.testing.assert_array_equal(h, hits)
    np.testing.assert_array_equal(y, iso)


def test_native_segment_subset():
    cols = dict(
        status=np.zeros(3, np.uint8),
        atom=np.arange(6),
        atom_off=np.array([0, 1, 4, 6]),
        bond=np.arange(5),
        bond_off=np.array([0, 0, 3, 5]),
        bond_feat=np.arange(5) * 2,
    )
    got = graphs._subset(cols, np.array([0, 2]))
    assert got["atom"].tolist() == [0, 4, 5]
    assert got["bond_feat"].tolist() == [6, 8]
    assert got["atom_off"].tolist() == [0, 1, 3]
    assert got["bond_off"].tolist() == [0, 0, 2]
    assert not got["bond"].flags.writeable


def test_published_witness_and_malformed_address(monkeypatch, tmp_path):
    from pathlib import Path

    from scripts.discovery.refit_model_data import sha

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(geometry, "ROOT", Path("geometry"))
    monkeypatch.setattr(support, "SIZES", dict(history=1, prospective=1))
    monkeypatch.setattr(geometry, "WIDTH", 2)
    zeros = np.zeros
    raw = np.array([[1, 2], [2, 0]], np.int32)
    arrays = dict(
        owner=np.arange(2),
        slot=np.array([[0, 1], [2, -1]]),
        sentinel=np.array([0, 2]),
        index=raw,
        values=zeros((2, 96, 16), np.float32),
        sid=np.array([-1, 10, 11], np.int32),
        sites=zeros((3, 48, 8), np.uint8),
        whole=zeros((3, 24), np.uint8),
        cut_off=zeros(4, np.int32),
        cuts=zeros((0, 24), np.uint8),
        mask=zeros((0, 2), np.uint64),
        v_owner=np.arange(2),
        v_position=np.array([[0, 1], [2, -1]]),
        v_index=raw,
        v_values=zeros((2, 96, 16), np.float32),
        v_channel=zeros((2, 96), np.uint8),
        v_heavy=zeros((2, 96), np.uint8),
        v_isotope=zeros(0, np.uint8),
        v_hit_off=zeros(5, np.int32),
        v_hits=zeros((0, 8), np.uint8),
        k_ring_off=zeros(4, np.int32),
        k_ring=zeros((0, 24), np.uint8),
        k_group=zeros(0, np.uint8),
        k_exposure=zeros((3, 2), np.int32),
        k_off=zeros(5, np.int32),
        k_hits=zeros((0, 8), np.uint8),
        k_isotope=zeros(0, np.uint8),
        graph_index=zeros((3, 3), np.int32),
        graph_words=zeros((0, 2), np.uint32),
        graph_span=zeros(0, np.uint16),
    )
    for role in geometry.ROLES:
        for arm in geometry.ARMS:
            for policy in geometry.POLICIES:
                arrays[f"{role}_{arm}_{policy}"] = np.array([[-2, 1 if role == "history" else -1]], np.int32)
    audit = dict(
        requests=3,
        rows=2,
        virtual=2,
        k1=0,
        k2=0,
        degree=0,
        spans=0,
        words=0,
        ordered=sha(np.array([10, 11, 11], np.int32)),
    )
    geometry.publish(arrays, audit, geometry.binding())
    pin = geometry.digest(geometry.ROOT / "receipt.json")
    out = geometry.load(pin)
    assert out[-1]["sentinel"].tolist() == [0, 2]
    with pytest.raises(ValueError):
        geometry.load("a" * 64)
    arrays["history_mixed_full"][0, 1] = 2
    with pytest.raises(ValueError, match="wrong original or new"):
        geometry.restore(arrays, audit)
