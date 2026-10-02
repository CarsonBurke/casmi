import numpy as np
import polars as pl

from casmi.cache import FingerprintCache, cached_values
from casmi.inverse.data import FingerprintStore, _fp_chunk, build_fp_store

SMILES = ["CCO", "c1ccccc1O", "CC(=O)O", "CCN", "O=C(O)c1ccccc1", "not a smiles", "CCCCCC"]


def _lengths(smiles: list[str]) -> list[tuple[int]]:
    return [(len(s),) for s in smiles]


def test_cached_values_compute_only_missing(tmp_path):
    path = tmp_path / "lengths"
    first = cached_values(path, SMILES[:3] + SMILES[:1], _lengths, {"n": pl.Int64}, workers=2)
    assert first.sort("smiles").rows() == sorted((s, len(s)) for s in SMILES[:3])
    (part,) = path.glob("*.parquet")  # mark a cached value, to see it is not recomputed
    pl.read_parquet(part).with_columns(n=pl.when(pl.col("smiles") == "CCO").then(-1).otherwise("n")).write_parquet(part)
    second = cached_values(path, SMILES[1:5], _lengths, {"n": pl.Int64}, workers=2)
    assert dict(second.rows()) == {s: len(s) for s in SMILES[1:5]}
    assert dict(cached_values(path, ["CCO"], _lengths, {"n": pl.Int64}, workers=2).rows()) == {"CCO": -1}  # cached


def _rows(store: FingerprintStore, rows: np.ndarray) -> list[tuple[list[int], list[int]]]:
    return [tuple(x.tolist() for x in store.get(int(r))) for r in rows]


def test_fingerprint_cache_appends_and_matches_store(tmp_path):
    build_fp_store(SMILES, tmp_path / "ref", workers=2, chunk=2)
    ref = FingerprintStore.load(tmp_path / "ref")
    cache = FingerprintCache(tmp_path / "cache", _fp_chunk)
    first = cache.rows(pl.Series(SMILES[:4]), workers=2, chunk=2, commit_rows=2)
    query = pl.Series([SMILES[i] for i in (6, 0, 4, 0, 5, 3)])
    rows = cache.rows(query, workers=2, chunk=2, commit_rows=2)
    assert rows[1] == rows[3] == first[0] and rows[5] == first[3]  # cached rows are reused
    store = FingerprintStore.cached(cache)
    assert len(store) == len(SMILES)  # the three new structures appended once each
    assert _rows(store, rows) == _rows(ref, np.array([6, 0, 4, 0, 5, 3]))


def test_fingerprint_cache_recovers_from_interrupted_append(tmp_path):
    cache = FingerprintCache(tmp_path, _fp_chunk)
    cache.rows(pl.Series(SMILES[:2]), workers=2, chunk=1, commit_rows=1)
    for name in ("idx.bin", "val.bin", "off.bin"):  # bytes of rows that were never indexed
        with open(tmp_path / name, "ab") as f:
            f.write(b"\x07" * 24)
    rows = cache.rows(pl.Series(SMILES[2:4] + SMILES[:1]), workers=2, chunk=1, commit_rows=1)
    store = FingerprintStore.cached(cache)
    build_fp_store(SMILES[:4], tmp_path / "ref", workers=2)
    assert _rows(store, np.r_[rows, cache.rows(pl.Series(SMILES[1:2]))]) == _rows(
        FingerprintStore.load(tmp_path / "ref"), np.array([2, 3, 0, 1]))
