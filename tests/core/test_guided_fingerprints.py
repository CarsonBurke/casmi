import hashlib
import json

import numpy as np
import polars as pl
import pytest

from casmi.cache import FingerprintCache
from casmi.chem import _morgan_bits_chunk, morgan_fingerprints, tanimoto
from casmi.generate import guided, morgan_rows, pipeline


def test_indexed_guided_seeds_preserve_database_windows_and_order(tmp_path, monkeypatch):
    db = tmp_path / "db.parquet"
    mass = 300.0
    delta = round(float(guided.EDITS[guided.GUIDED_EDITS[0]].mass), 6)
    target = mass - delta
    lo, hi = target * (1 - 10e-6), target * (1 + 10e-6)
    smiles = ["CCCCO", "CCO", "OCC", "CCCO", "CCN", "CCCCN"]
    pl.DataFrame(
        {"ik14": ["F", "B", "A", "C", "D", "E"], "smiles": smiles,
         "mono": [np.nextafter(lo, -np.inf), lo, target, target, hi, np.nextafter(hi, np.inf)],
         "pc_literature": [100, 4, 4, None, 9, 100]}
    ).write_parquet(db, row_group_size=2)
    monkeypatch.setattr(pipeline, "DB", db)
    store = tmp_path / "isomers"
    store.mkdir()
    physical = [3, 5, 0, 4, 1]
    fp = morgan_fingerprints([smiles[row] for row in physical])
    np.save(store / "fp.npy", fp)
    mapping = np.full(len(smiles), -1, np.int32)
    mapping[physical] = np.arange(len(physical))
    np.save(store / "db_to_row.npy", mapping)
    with db.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    (store / "meta.json").write_text(json.dumps(
        {"rows": len(fp), "fingerprint": "morgan2-2048 bits", "database": {"sha256": digest, "rows": len(smiles)}}))
    fallback = FingerprintCache(tmp_path / "morgan", _morgan_bits_chunk, val_dtype=None)
    monkeypatch.setattr(guided, "morgan_cache", lambda: fallback)
    masses = pl.DataFrame({"qid": [4, 9], "query_mass": [mass, mass]})
    refs = pl.DataFrame({"qid": [4, 4], "smiles": ["CCO", "CCN"]})
    sort = ["qid", "edit", "seed_ik14"]
    actual = guided.select_seeds(masses, refs, 3, 10, 1, isomers=store).sort(sort)
    assert set(actual["seed_ik14"]) == {"A", "B", "D"}
    assert actual.filter(pl.col("qid") == 9)["seed_sim"].sum() == 0
    assert set(fallback.index().collect()["smiles"]) == {"OCC", "CCO", "CCN"}
    expected = guided.select_seeds(masses, refs, 3, 10, 1, isomers=tmp_path / "empty", morgan_rows=tmp_path / "empty").sort(sort)
    assert actual.equals(expected)
    known = actual.filter(pl.col("qid") == 4)
    baseline = tanimoto(morgan_fingerprints(known["seed_smiles"].to_list()),
                        morgan_fingerprints(refs["smiles"].to_list())).max(1).astype(np.float32)
    np.testing.assert_array_equal(known["seed_sim"].to_numpy(), baseline)

    # The compact store of the same database (row 2, OCC, which the isomer store lacks, computed): the same seeds,
    # with no seed through the cache; a row whose SMILES hash disagrees falls back to the cache, still the same.
    compact = tmp_path / "morgan_rows"
    morgan_rows.build(compact, db, store, chunk=morgan_rows.BLOCK)
    for drawn in (True, False):
        if not drawn:
            hashes = np.load(compact / "hash.npy")
            hashes[2] ^= 1  # A (OCC)
            np.save(compact / "hash.npy", hashes)
        cache = FingerprintCache(tmp_path / f"morgan_{drawn}", _morgan_bits_chunk, val_dtype=None)
        monkeypatch.setattr(guided, "morgan_cache", lambda cache=cache: cache)
        got = guided.select_seeds(masses, refs, 3, 10, 1, isomers=tmp_path / "empty", morgan_rows=compact).sort(sort)
        assert got.equals(expected)
        through_cache = set(cache.index().collect()["smiles"])
        assert through_cache == ({"CCO", "CCN"} if drawn else {"CCO", "CCN", "OCC"})  # the references, and A unbound

    mapping[1] = len(fp)
    np.save(store / "db_to_row.npy", mapping)
    with pytest.raises(ValueError, match="map outside"):
        guided.select_seeds(masses, refs, 3, 10, 1, isomers=store)
