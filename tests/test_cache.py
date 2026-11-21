import json

import numpy as np
import polars as pl

import casmi.cache
from casmi.cache import KEY_ARRAYS, CSRCache, FingerprintCache, KeyIndex, cached_values, merge_sorted
from casmi.inverse.data import FingerprintStore, _fp_chunk, build_fp_store

SMILES = ["CCO", "c1ccccc1O", "CC(=O)O", "CCN", "O=C(O)c1ccccc1", "not a smiles", "CCCCCC"]


def _lengths(smiles: list[str]) -> list[tuple[int]]:
    return [(len(s),) for s in smiles]


def test_ordered_cache_results_bound_submissions(monkeypatch):
    class Pool:
        inflight = 0
        high = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def apply_async(self, fn, args):
            self.inflight += 1
            self.high = max(self.high, self.inflight)
            return self.Result(self, fn, args)

        class Result:
            def __init__(self, pool, fn, args):
                self.pool, self.fn, self.args = pool, fn, args

            def get(self):
                self.pool.inflight -= 1
                return self.fn(*self.args)

    pool = Pool()
    monkeypatch.setattr(casmi.cache.mp, "get_context", lambda _: type("Context", (), {"Pool": lambda _, workers: pool})())
    assert list(casmi.cache._imap_tasks(int, list(map(str, range(16))), 2, "cache")) == list(range(16))
    assert (pool.high, pool.inflight) == (4, 0)


def test_cached_values_compute_only_missing(tmp_path):
    path = tmp_path / "lengths"
    first = cached_values(path, SMILES[:3] + SMILES[:1], _lengths, {"n": pl.Int64}, workers=2)
    assert first.sort("smiles").rows() == sorted((s, len(s)) for s in SMILES[:3])
    (part,) = path.glob("*.parquet")  # mark a cached value, to see it is not recomputed
    pl.read_parquet(part).with_columns(n=pl.when(pl.col("smiles") == "CCO").then(-1).otherwise("n")).write_parquet(part)
    second = cached_values(path, SMILES[1:5], _lengths, {"n": pl.Int64}, workers=2)
    assert dict(second.rows()) == {s: len(s) for s in SMILES[1:5]}
    assert dict(cached_values(path, ["CCO"], _lengths, {"n": pl.Int64}, workers=2).rows()) == {"CCO": -1}  # cached


def test_cached_values_reads_a_key_held_by_two_parts_once(tmp_path):
    path = tmp_path / "lengths"
    cached_values(path, ["CCO"], _lengths, {"n": pl.Int64}, workers=1)
    (first,) = path.glob("*.parquet")
    casmi.cache.write_part(pl.DataFrame({"smiles": ["CCO"], "n": [-1]}), path / f"{int(first.stem) + 1:020d}.parquet")
    assert cached_values(path, ["CCO", "CCN"], _lengths, {"n": pl.Int64}, workers=1).sort("smiles").rows() == [
        ("CCN", 3), ("CCO", 3)]  # the oldest part's value, once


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


def test_merge_sorted_equals_a_sort_of_both(tmp_path):
    rng = np.random.default_rng(0)
    for n, m in ((0, 5), (23, 0), (23, 9), (40, 40)):
        old = {"hash": np.sort(rng.integers(0, 30, n).astype(np.uint64)), "check": rng.integers(0, 9, n).astype(np.uint64),
               "row": np.arange(n, dtype=np.int64)}
        new = {"hash": np.sort(rng.integers(0, 30, m).astype(np.uint64)), "check": rng.integers(0, 9, m).astype(np.uint64),
               "row": np.arange(n, n + m, dtype=np.int64)}
        out = tmp_path / f"{n}_{m}"
        out.mkdir()
        merge_sorted(old, new, out, chunk=7)
        got = {k: np.load(out / f"{k}.npy") for k in KEY_ARRAYS}
        assert (np.diff(got["hash"].astype(np.int64)) >= 0).all()
        pairs = sorted(zip(*(np.r_[old[k], new[k]].tolist() for k in KEY_ARRAYS), strict=True))
        assert sorted(zip(*(got[k].tolist() for k in KEY_ARRAYS), strict=True)) == pairs


def _length_columns(smiles: list[str]) -> tuple[dict, dict]:
    return {"n": np.array([len(x) for x in smiles], np.int64)}, {}


class _Lengths(CSRCache):
    KEY_TAIL = 3
    LOOKUP_CHUNK = 2  # several lookup chunks per query

    def __init__(self, root):
        super().__init__(root, _length_columns, {None: {"n": (np.int64, ())}})


def _joined(cache: CSRCache, keys: list[str]) -> dict[str, int]:
    """The index's entries for `keys` by a join over every part (what `found` replaces)."""
    want = pl.Series(keys).unique().to_frame("smiles").lazy()
    return dict(cache.index().join(want, on="smiles", how="semi").collect().rows())


WORDS = [f"C{'C' * i}O" for i in range(12)]


def test_found_reads_the_key_index_and_its_tail(tmp_path):
    cache = _Lengths(tmp_path)
    first = cache.rows(pl.Series(WORDS[:5]), workers=1, chunk=2, commit_rows=2)
    covered, arrays = KeyIndex(tmp_path).open(cache.generation())
    assert covered == 5 and len(arrays["hash"]) == 5  # an append of >= KEY_TAIL rows merges them
    rows = cache.rows(pl.Series([WORDS[6], WORDS[0], WORDS[5], WORDS[0]]), workers=1, chunk=2, commit_rows=2)
    assert KeyIndex(tmp_path).open(cache.generation())[0] == 5  # a tail of 2 < KEY_TAIL stays a tail
    assert rows[1] == rows[3] == first[0] and len(cache) == 7
    query = WORDS[:9] + ["absent"]
    assert dict(cache.found(pl.Series(query)).rows()) == _joined(cache, query)
    cache.rows(pl.Series(WORDS[7:10]), workers=1, chunk=2, commit_rows=2)  # tail reaches KEY_TAIL: merged
    covered, arrays = KeyIndex(tmp_path).open(cache.generation())
    assert covered == 10 and len(KeyIndex(tmp_path).versions()) == 1  # the older version is removed
    assert dict(cache.found(pl.Series(WORDS + ["absent"])).rows()) == _joined(cache, WORDS)
    values = cache.columns()["n"]
    assert [values[r] for r in cache.rows(pl.Series(WORDS[:10]), workers=1)] == [len(w) for w in WORDS[:10]]


def test_keys_sharing_a_primary_hash_are_told_apart_by_the_check(tmp_path, monkeypatch):
    real = casmi.cache.key_hashes

    def colliding(keys):
        q = real(keys).copy()
        q[:, 0] = 7  # every key's primary half is equal
        return q

    monkeypatch.setattr(casmi.cache, "key_hashes", colliding)
    cache = _Lengths(tmp_path)
    cache.rows(pl.Series(WORDS[:6]), workers=1, chunk=2, commit_rows=2)
    assert KeyIndex(tmp_path).open(cache.generation())[0] == 6
    assert dict(cache.found(pl.Series(WORDS[:8])).rows()) == _joined(cache, WORDS[:6])


def test_a_key_index_of_another_generation_is_not_read(tmp_path):
    cache = _Lengths(tmp_path)
    cache.rows(pl.Series(WORDS[:4]), workers=1, chunk=2, commit_rows=2)
    (version,) = KeyIndex(tmp_path).versions()
    meta = json.loads((version / "keys.json").read_text())
    (version / "keys.json").write_text(json.dumps({**meta, "generation": "another"}))
    np.save(version / "row.npy", np.load(version / "row.npy") + 100)  # wrong rows, which must not be read
    assert KeyIndex(tmp_path).open(cache.generation()) == (0, None)
    assert dict(cache.found(pl.Series(WORDS[:4])).rows()) == _joined(cache, WORDS[:4])
    cache.refresh_keys(workers=1, min_tail=0)  # rebuilt for this generation
    assert KeyIndex(tmp_path).open(cache.generation())[0] == 4
    assert dict(cache.found(pl.Series(WORDS[:4])).rows()) == _joined(cache, WORDS[:4])


def test_an_unreadable_key_index_is_not_used_and_is_replaced(tmp_path):
    cache = _Lengths(tmp_path)
    cache.rows(pl.Series(WORDS[:4]), workers=1, chunk=2, commit_rows=2)
    (version,) = KeyIndex(tmp_path).versions()
    (version / "check.npy").unlink()  # a removal cut short
    assert KeyIndex(tmp_path).open(cache.generation()) == (0, None)
    assert dict(cache.found(pl.Series(WORDS[:5])).rows()) == _joined(cache, WORDS[:4])
    cache.refresh_keys(workers=1, min_tail=0)
    (version,) = KeyIndex(tmp_path).versions()
    assert KeyIndex(tmp_path).open(cache.generation())[0] == 4 and not list((tmp_path / "keys").glob(".*"))


def test_add_appends_only_rows_not_held(tmp_path):
    cache = _Lengths(tmp_path)
    cache.ADD_CHUNK = 2  # several written chunks an add
    assert cache.add(WORDS[:3], {"n": np.array([len(w) for w in WORDS[:3]])}) == 3
    # another run committed WORDS[1:3] meanwhile: its rows stand, and only the rest are added
    assert cache.add(WORDS[1:6], {"n": np.array([-1] * 5)}) == 3
    assert len(cache) == 6 and KeyIndex(tmp_path).open(cache.generation())[0] == 6  # merged past KEY_TAIL
    values = cache.columns()["n"]
    found = dict(cache.found(pl.Series(WORDS[:7])).rows())
    assert {w: int(values[r]) for w, r in found.items()} == {**{w: len(w) for w in WORDS[:3]}, **dict.fromkeys(WORDS[3:6], -1)}
    assert cache.add(WORDS[:2], {"n": np.array([0, 0])}) == 0 and len(cache) == 6
