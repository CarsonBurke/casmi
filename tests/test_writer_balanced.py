"""Check exact identities, serialization, padding and the locked DB control."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import writer_balanced_grade as grade
from scripts.discovery import writer_balanced_inputs as stage
from scripts.discovery import writer_balanced_prices as issue


def test_dictionary_screen_and_repeated_drawings():
    x = SimpleNamespace(
        index=np.array([[1, 0, 2], [1, 2, 2]]),
        selected=np.arange(2),
        names=np.array([["C", "", "CO"], ["C", "CO", "CO"]], object),
    )
    offsets, values = stage.words(x)
    assert offsets.tolist() == [0, 0, 1, 3]
    assert values.tobytes() == b"CCO"
    hits, stats = grade.identify(
        x.index,
        x.index > 0,
        np.array([[0, 0, 2], [5, 3, 3]]),
        np.array([4, 3]),
        np.array([b"A", b"B"], "S14"),
        lambda i: np.array([b"", b"A", b"B"], "S14")[i],
    )
    assert hits.tolist() == [[True, False, False], [False, True, True]]
    assert stats["lookups"] == 2


def test_db_reproduction_and_full_formula_grouping(monkeypatch):
    shape = (2, 128)
    f = np.zeros((2, 16), np.int32)
    f[:, 0] = [8, 3]
    grid = SimpleNamespace(formula=f)
    sid = np.full(shape, -1, np.int32)
    sid[0, 0] = 0
    db = SimpleNamespace(
        owners=np.arange(2),
        sid=sid,
        groups=sid,
        base=np.zeros(shape),
        absolute=np.zeros(shape, np.float32),
        native=np.zeros(shape, np.float32),
        prices=np.zeros(shape),
    )
    idx = np.zeros((2, 256), np.int32)
    idx[0, 0] = idx[0, 128] = 1
    idx[1, 128] = 2
    x = SimpleNamespace(index=idx, alias=np.where(idx > 0, idx, -1))
    for tag, valid in zip(("c", "w"), np.split(idx > 0, 2, axis=1), strict=True):
        setattr(x, tag + "_formula", np.broadcast_to(f[:, None], (*shape, 16)))
        setattr(x, tag + "_before", np.where(valid, -2.0, -np.inf))
        setattr(x, tag + "_native", np.zeros(shape, np.float32))
        setattr(x, tag + "_gain", np.zeros(shape))

    def call():
        return issue.price(db, x, np.zeros(idx.shape, np.float32), grid, [0.5, 0.3, 0])

    p = call()
    assert np.isfinite(p["external"]).sum(1).tolist() == [2, 1]
    assert np.isfinite(p["db"]).sum(1).tolist() == [1, 0]
    monkeypatch.setattr(grade.rank.catalogue, "_read", lambda _: f)
    assert grade.composition(np.array([0, 1, -1]), p["formula"]).tolist() == [1, 0, -1]
    db.prices[0, 0] = 0.01
    with pytest.raises((RuntimeError, ValueError), match="40569"):
        call()


def test_nonpickle_physical_roundtrip(tmp_path, monkeypatch):
    a = np.array([0, 1], np.int32)
    z = np.array([[0, 1]], np.int32)
    physical = stage.novel.physical
    src = physical.bridge.Inputs(a, a, a, a, a, a, a, z, None, None)
    v = physical.modal.Conditional(src, a, z, a, a, a, a, a, a, a)
    pair = physical.secondary.Inputs(a, a, a, a, a, a, isotope=a)
    graph = stage.novel.geometry.Graph(z, a, a, 3)
    marks = stage.novel.geometry.Transitions(a, a, a)
    monkeypatch.setattr(stage.novel.geometry, "transitions", lambda *args, **kw: marks)
    record = stage.pack(tmp_path, "c", (v, pair, graph), None)
    view, second, directed, g = stage.unpack(tmp_path, "c", record)
    assert np.array_equal(view.source.index, z)
    assert np.array_equal(view.position, z)
    assert np.array_equal(second.isotope, a)
    assert np.array_equal(directed.moments, a)
    assert g.degree == 3
    record["positions"] = "bad"
    with pytest.raises((RuntimeError, ValueError), match="positions"):
        stage.unpack(tmp_path, "c", record)
