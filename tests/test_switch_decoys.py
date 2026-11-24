"""casmi.data.switch_decoys on small molecules."""

from __future__ import annotations

import numpy as np
import polars as pl

from casmi.data import switch_decoys as sd
from casmi.generate.switch import expand, fingerprint, from_smiles, wl_hash

SMILES = "CC(=O)OCC1=CC=CC=C1"  # benzyl acetate: hundreds of switch products


def products_of(smiles: str) -> np.ndarray:
    g = from_smiles(smiles)
    own = wl_hash(g.element, g.hs, g.bonds)
    hashes = np.unique(expand(g.element, g.hs, g.bonds, np.zeros((0, 32), np.uint64))[1].astype(np.uint64))
    return hashes[hashes != own]


def test_owner_products_draw_distinct_neighbours_outside_the_excluded_and_never_the_owner():
    allp = products_of(SMILES)
    assert len(allp) > 50
    g = from_smiles(SMILES)
    own = np.uint64(wl_hash(g.element, g.hs, g.bonds))
    excluded = np.sort(allp[::2])
    products, (n, n_excluded), bits = sd.owner_products(7, SMILES, 20, 0, excluded)
    assert n == len(allp) and n_excluded == len(excluded)
    got = np.array([h for _, h in products], np.uint64)
    assert len(products) == 20 and len(np.unique(got)) == 20
    assert not np.isin(got, excluded).any() and (got != own).all() and np.isin(got, allp).all()
    for p, h in products:  # each SMILES is the product its hash names
        q = from_smiles(p)
        assert np.uint64(wl_hash(q.element, q.hs, q.bonds)) == h
    assert np.array_equal(bits, fingerprint(g.element, g.hs, g.bonds).view(np.uint8))
    # Deterministic per (seed, mol_id), another draw under another seed; an excluded owner has no bits.
    assert sd.owner_products(7, SMILES, 20, 0, excluded)[0] == products
    assert sd.owner_products(7, SMILES, 20, 1, excluded)[0] != products
    assert sd.owner_products(7, SMILES, 20, 0, np.sort(np.r_[excluded, own]))[2] is None
    assert sd.owner_products(7, "[NH4+]", 4, 0, excluded) is None


def test_graph_hashes_cover_the_neighbourhood():
    g = from_smiles(SMILES)
    near = sd.graph_hashes([SMILES], True)
    assert np.isin(products_of(SMILES), near).all() and np.isin(wl_hash(g.element, g.hs, g.bonds), near)
    assert sd.graph_hashes([SMILES], False).tolist() == [wl_hash(g.element, g.hs, g.bonds)]


def test_select_drops_the_owner_key_and_duplicates_and_caps_each_owner():
    products = pl.DataFrame({"mol_id": [1, 1, 1, 1, 1, 2, 2], "draw": [0, 1, 2, 3, 4, 0, 1],
                             "smiles": list("abcdefg"), "wl_hash": np.arange(7, dtype=np.uint64)},
                            schema_overrides={"mol_id": pl.UInt32, "draw": pl.UInt32})
    own = pl.DataFrame({"mol_id": [1, 2], "key": ["K1", "K2"], "formula": ["F1", "F2"]},
                       schema_overrides={"mol_id": pl.UInt32})
    keys = np.array([b"K1", b"", b"X", b"", b"Y", b"", b""], dtype="S14")
    duplicate = np.array([False, False, False, True, False, False, False])
    out = sd.select(products, own, keys, duplicate, per_mol=2)
    assert out.columns == list(sd.COLUMNS)
    assert out["smiles"].to_list() == ["b", "c", "f", "g"]  # a: the owner's key; d: a duplicate; e: past the cap
    assert out["key"].to_list() == [None, "X", None, None] and out["formula"].to_list() == ["F1", "F1", "F2", "F2"]
    assert out["same_formula"].all() and (out["edit_name"] == "switch").all()


def test_owner_bits_one_row_per_key_ascending():
    from casmi.inverse.data import key_hash

    own = pl.DataFrame({"mol_id": [3, 5, 9], "key": ["A", "B", "A"]})
    packed = np.array([[9], [5], [3]], np.uint8)  # rows of mol_ids 9, 5, 3
    h, rows = sd.owner_bits(np.array([9, 5, 3]), packed, own)
    assert (np.diff(h) > 0).all()
    want = dict(zip([key_hash("A"), key_hash("B")], [3, 5], strict=True))  # key A: mol 3's row, the lower mol_id
    assert {int(k): int(r[0]) for k, r in zip(h, rows, strict=True)} == want


def test_run_excludes_the_truths_neighbourhoods_and_candidates_end_to_end(tmp_path, monkeypatch):
    import argparse
    from types import SimpleNamespace

    import casmi.inverse.data
    import casmi.molgraph
    from casmi.chem import metric_keys

    owner, truth = SMILES, "CCOC(=O)CC1=CC=CC=C1"  # the truth an isomer of the owner
    neighbours = sd.neighbour_smiles([truth])
    cand = sd.neighbour_smiles([owner])[0]  # one of the owner's own products is a round candidate
    smiles = [owner, truth]
    keys = [k.decode() for k in metric_keys(smiles)]
    pl.DataFrame({"mol_id": [1, 2], "key": keys, "smiles": smiles, "formula": ["C9H10O2"] * 2}).cast(
        {"mol_id": pl.UInt32}).write_parquet(tmp_path / "corpus.parquet")
    pl.DataFrame({"mol_id": [1]}).write_parquet(tmp_path / "owners.parquet")
    pl.DataFrame({"mol_id": [2]}).write_parquet(tmp_path / "truths.parquet")
    pl.DataFrame({"smiles": [cand]}).write_parquet(tmp_path / "cands.parquet")
    monkeypatch.setattr(sd, "STRUCTURES", tmp_path / "corpus.parquet")
    monkeypatch.setattr(casmi.inverse.data, "build_fp_store", lambda *a, **k: None)
    monkeypatch.setattr(casmi.molgraph, "graph_cache", lambda: SimpleNamespace(rows=lambda *a, **k: None))
    args = argparse.Namespace(owners=tmp_path / "owners.parquet", exclude_neighbours=tmp_path / "truths.parquet",
                              exclude_rows=tmp_path / "cands.parquet", out=tmp_path / "switch1",
                              bits=tmp_path / "bits.npz", per_mol=40, workers=1, seed=0)
    rep = sd.run(args)
    out = pl.read_parquet(tmp_path / "switch1.parquet")
    assert out.height == 40 == rep["rows"] and (out["mol_id"] == 1).all()
    bad = {wl(s) for s in [truth, cand, *neighbours]}
    assert not set(out["wl_hash"].to_list()) & bad
    got = {k.decode() for k in metric_keys(out["smiles"].to_list())} - {""}
    banned = {k.decode() for k in metric_keys([owner, truth, cand, *neighbours])} - {""}
    assert not got & banned  # no product is the owner, the truth, a candidate or a truth's neighbour, under the key
    assert out["key"].drop_nulls().is_in(list(got)).all()
    bits = np.load(tmp_path / "bits.npz")
    from casmi.inverse.data import key_hash
    assert bits["hash"].tolist() == [key_hash(keys[0])] and bits["packed"].shape == (1, 256)


def wl(smiles: str) -> int:
    g = from_smiles(smiles)
    return int(wl_hash(g.element, g.hs, g.bonds))
