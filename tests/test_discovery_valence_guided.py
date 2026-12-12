import numpy as np

from scripts.discovery import valence_guided as search


def test_project_exact_and_compare(tmp_path):
    fp = np.zeros((5, 32), dtype=np.uint64)
    fp[:, 3] = [3, 7, 1, 8, 11]
    path = tmp_path / "rows.npy"
    np.save(path, fp)
    ids = np.array([0, 1, 3, 4])
    selected = search.packed(path, ids, search.digest(path))
    np.testing.assert_array_equal(selected, fp[ids])
    actual = search.similarity(selected, np.arange(4), fp[[2, 3]])
    np.testing.assert_allclose(actual, [0.5, 1 / 3, 1.0, 1 / 3])


def test_guided_union_retains_each_arm():
    base = np.arange(80, dtype=np.float32) / 8
    sim = np.linspace(1, 0, 80, dtype=np.float32)
    ids, mask = search.choose(base, sim, np.ones(80, bool))
    np.testing.assert_array_equal(ids[mask & 1 != 0], np.arange(48, 80))
    np.testing.assert_array_equal(ids[mask & 2 != 0], np.arange(32))
    np.testing.assert_array_equal(ids[mask & 4 != 0], np.arange(32, 48))


def test_exact_products_collapse_and_count_sites(monkeypatch):
    from types import SimpleNamespace

    from rdkit import Chem

    from casmi.structure.graph import drawn_graph
    from scripts.discovery import valence_guided_products as products

    z, e, k = drawn_graph(Chem.MolFromSmiles("CC"))
    compact = search.graphs.compact(np.array([0, 2]), z, np.array([0, 1]), e, k)
    src = np.zeros((1, 16), np.int16)
    target = np.zeros(16, np.int16)
    from casmi.structure.pickled import ELEMENT_OF

    src[0, ELEMENT_OF[6]] = 2
    src[0, ELEMENT_OF[1]] = 6
    target[ELEMENT_OF[8]] = 1
    shift = np.flatnonzero((target == products.engine.law.law.DELTA).all(1)).astype(np.int16)
    assert len(shift) == 1
    sid = np.array([0], np.int32)
    monkeypatch.setattr(products.engine, "_native_blocks", lambda source, rows: [(0, sid, shift, compact)])
    monkeypatch.setattr(products, "grant", lambda: 1)
    x, report = products.products(
        dict(sid=sid, shift=shift), SimpleNamespace(off=np.array([0, 1]), formula=src)
    )
    assert report["distinct"] == 2
    assert np.all(products.features(x["raw"], x["off"], x["slots"])[1] > 0)
