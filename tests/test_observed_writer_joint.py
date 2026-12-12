from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts.discovery import observed_writer_joint as joint


def test_joint_dictionary():
    a = NS(raw=np.array([4, 3, 7], np.int32), off=np.array([0, 2, 3]), index=np.array([[2, 0, 1]]))
    b = NS(raw=np.array([7, 4, 3, 2], np.int32), off=np.array([0, 1, 3, 4]), index=np.array([[1, 2, 0]]))
    raw, off, index = joint.merge(a, b)
    assert raw.tolist() == [4, 3, 7]
    assert off.tolist() == [0, 2, 3]
    assert index.tolist() == [[2, 0, 1, 2, 1, 0]]
    b.index[0, 1] = 4
    with pytest.raises((ValueError, RuntimeError)):
        joint.merge(a, b)


def test_database_and_generated_aliases(monkeypatch):
    monkeypatch.setattr(joint, "skeleton", lambda _: np.array([12, 15, 15, 16], np.uint64))
    monkeypatch.setattr(
        joint.chem, "metric_keys", lambda words, workers: np.array([x.encode()[:1] for x in words])
    )
    sid = np.array([[12, 16], [12, -1]])
    shared = np.array([[12, 16], [0, 0]], np.uint64)
    index = np.array([[1, 2, 3, 4], [1, 0, 3, 3]], np.int32)
    result = NS(index=index, columns={}, names=np.array(["", "A", "B1", "B2", "C"])[index])
    alias, audit = joint.aliases(sid, shared, result, lambda ids: np.array([b"A", b"D"]), 1)
    assert alias.tolist() == [[-1, 2, 2, 4], [-1, -1, 3, 3]]
    assert audit == dict(catalogue=2, generated=4, blocked=2, merged=1)


def test_external_formula_and_invalid_mask():
    f = np.zeros((2, 16), np.int32)
    f[:, 0] = [2, 3]
    g = NS(formula=f[:1])
    menu = NS(sid=np.array([[0, -1]]), groups=np.array([[0, -1]]), native=np.zeros((1, 2), np.float32))
    c = NS(index=np.array([[1, 0]]), formula=f[None], native=menu.native, before=np.array([[-1.0, -np.inf]]))
    w = NS(
        index=np.array([[1, 2]]),
        formula=f[None],
        native=menu.native,
        before=np.array([[-1.0, -2.0]]),
        gain=np.array([[0.0, 2.0]]),
    )
    d = NS(index=np.array([[1, 0, 1, 2]]))
    p = joint.posterior(
        g,
        menu,
        np.zeros((1, 2)),
        menu.native,
        c,
        w,
        d,
        np.array([[1, -1, 1, 2]]),
        np.zeros((1, 4), np.float32),
        (0.5, 0.25, 0),
    )
    assert p.covered.tolist() == [[True, False]]
    assert not p.gain.any()
    assert np.isfinite(p.price()).tolist() == [[True, False, True, False, False, True]]


def test_short_suffix():
    m = NS(sid=np.array([[1, -1], [2, -1]]))
    price = np.array([[1.0, -np.inf, 2.0], [1.0, -np.inf, -np.inf]])
    names = np.array([["S3"], [""]])

    def fill(extra, rows):
        extra[rows, 1:] = np.arange(3, 52)

    text, order, audit = joint.select(price, m, names, fill, lambda ids: np.array([f"S{x}" for x in ids]))
    assert text[0, :4].tolist() == ["S3", "S1", "S4", "S5"]
    assert text[1, :3].tolist() == ["S2", "S3", "S4"]
    assert audit["positions"] == 47
    assert all(len(set(row)) == 25 for row in text)


@pytest.mark.slow(reason="Compiles native certificate and skeleton signatures on a fresh machine")
def test_live_graph_matches_reference_skeleton():
    from casmi.inverse import completion_raw_export, local_contacts

    cols = dict(
        atom_off=np.array([0, 2]),
        atom=np.array([[0, 1, 3, 0], [3, 1, 1, 0]], np.int8),
        bond_off=np.array([0, 1]),
        bond=np.array([[0, 1]], np.uint8),
    )
    code = local_contacts.graph_code(cols["atom"], cols["bond"], np.array([[1, 0, 0]], np.int8))
    assert (
        joint.skeleton(cols).tolist()
        == completion_raw_export.skeletons(code, np.array([0, len(code)])).tolist()
    )
