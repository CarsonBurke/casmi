import json
import threading
import time

import numpy as np
import polars as pl
import pytest

import casmi.cache
from casmi.cache import KEY_ARRAYS, CSRCache, FingerprintCache, KeyIndex, cached_values, merge_sorted, missing
from casmi.inverse.data import FingerprintStore, _fp_chunk, build_fp_store

SMILES = ["CCO", "c1ccccc1O", "CC(=O)O", "CCN", "O=C(O)c1ccccc1", "not a smiles", "CCCCCC"]


def _lengths(smiles: list[str]) -> list[tuple[int]]:
    return [(len(s),) for s in smiles]


class _Slow:
    """A task that sleeps longer the earlier it comes (results complete out of order) and counts what is running."""

    def __init__(self):
        self.lock, self.started, self.yielded, self.ahead = threading.Lock(), 0, 0, 0

    def __call__(self, i: int) -> int:
        with self.lock:
            self.started += 1
            self.ahead = max(self.ahead, self.started - self.yielded)
        time.sleep(0.002 * (i % 5 == 0))
        return i


def test_tasks_complete_in_any_order_and_yield_in_order_within_the_window():
    """`_imap_tasks` yields in input order whatever order tasks finish in, and submits at most 4 x workers tasks
    ahead of what it has yielded."""
    from multiprocessing.pool import ThreadPool

    slow = _Slow()
    with ThreadPool(3) as pool:
        out = []
        for r in casmi.cache._imap_tasks(slow, list(range(200)), 3, "cache", pool=pool):
            out.append(r)
            with slow.lock:
                slow.yielded += 1
            time.sleep(0.0005 * (r % 7 == 0))  # a consumer that sometimes lags (a commit)
    assert out == list(range(200)) and slow.ahead <= 4 * 3


def test_a_held_pool_serves_the_next_call_after_a_consumer_leaves():
    """A consumer that stops early (an exception while writing) leaves the held pool's feeder free: the pool's
    next call runs."""
    from multiprocessing.pool import ThreadPool

    with ThreadPool(2) as pool:
        first = casmi.cache._imap_tasks(int, list(map(str, range(100))), 2, "cache", pool=pool)
        assert next(first) == 0
        first.close()
        got = []
        second = threading.Thread(target=lambda: got.extend(casmi.cache._imap_tasks(int, ["7", "8"], 2, "c", pool=pool)),
                                  daemon=True)
        second.start()
        second.join(timeout=10)
        assert got == [7, 8]


def _minus_one(smiles: list[str]) -> list[tuple[int]]:
    return [(-1,) for _ in smiles]


def test_cached_values_compute_only_missing(tmp_path):
    path = tmp_path / "lengths"
    first = cached_values(path, SMILES[:3] + SMILES[:1], _lengths, {"n": pl.Int64}, workers=2)
    assert first.sort("smiles").rows() == sorted((s, len(s)) for s in SMILES[:3])
    second = cached_values(path, SMILES[1:5], _minus_one, {"n": pl.Int64}, workers=2)  # computes the missing only
    assert dict(second.rows()) == {s: len(s) if s in SMILES[:3] else -1 for s in SMILES[1:5]}
    assert dict(cached_values(path, ["CCN"], _lengths, {"n": pl.Int64}, workers=2).rows()) == {"CCN": -1}  # cached
    assert sorted(p.name for p in (path / "values").iterdir()) == ["000000000000.arrow", "000000000003.arrow"]


def test_missing_is_the_sorted_anti_join_and_nothing_when_all_are_found():
    want = pl.Series(["c", "a", "é", "b"], dtype=pl.String)
    assert missing(want, pl.Series(["b"], dtype=pl.String)) == sorted({"a", "c", "é"})  # Python's order, as before
    assert missing(want, want.reverse()) == []
    assert missing(want, pl.Series([], dtype=pl.String)) == sorted(want.to_list())


def test_a_value_store_keeps_the_first_commit_of_a_key(tmp_path):
    store = casmi.cache.ValueStore(tmp_path / "s", {"n": pl.Int64})
    assert store.put(["CCO", "CCN"], pl.DataFrame({"n": [3, 3]})) == 2
    assert store.put(["CCO", "CC"], pl.DataFrame({"n": [-1, 2]})) == 1  # another run's CCO came first
    assert sorted(store.get(pl.Series(["CCO", "CC", "absent"])).rows()) == [("CC", 2), ("CCO", 3)]


def test_value_store_lookups_span_parts_through_the_key_index(tmp_path, monkeypatch):
    """Nested and nullable values round-trip; rows spread over many parts are found through the built key index
    (a tail of one row is merged at each commit) as through the tail."""
    monkeypatch.setattr(casmi.cache.ValueStore, "COMMIT_ROWS", 7)
    monkeypatch.setattr(casmi.cache.ValueStore, "BATCH_BYTES", 40)  # a few rows a record batch, a few batches a part
    schema = {"products": pl.List(pl.String), "sites": pl.List(pl.Int32), "mass": pl.Float64}
    keys = [f"k{i}" for i in range(20)]
    vals = pl.DataFrame({"products": [[f"p{i}", "q"] if i % 3 else [] for i in range(20)],
                         "sites": [list(range(i % 4)) for i in range(20)],
                         "mass": [None if i % 5 == 0 else i / 7 for i in range(20)]}, schema=schema)
    vals = pl.concat([vals[:4], vals[4:9], vals[9:]], rechunk=False)  # batches cut across the input's chunks
    for tail in (1 << 21, 1):
        monkeypatch.setattr(casmi.cache.ValueStore, "KEY_TAIL", tail)
        store = casmi.cache.ValueStore(tmp_path / f"t{tail}", schema)
        store.put(keys[:11], vals[:11])
        store.put(keys[11:], vals[11:])
        assert (tmp_path / f"t{tail}" / "keys").exists() == (tail == 1)
        ask = pl.Series(["k19", "k0", "k7", "nope", "k12", "k3"])
        got = store.get(ask).sort("smiles")
        want = pl.DataFrame({"smiles": keys}).hstack(vals).filter(pl.col("smiles").is_in(ask.implode())).sort("smiles")
        assert got.equals(want)


def test_a_value_store_imports_the_old_layout_and_later_old_parts(tmp_path, monkeypatch):
    """`cached_values`' parquet parts (<root>/*.parquet, the key column first) are imported once, gathered into
    commits of up to `COMMIT_ROWS`, the oldest part's row of a key held twice is read, and a part older code writes
    afterwards is imported on the next lookup."""
    monkeypatch.setattr(casmi.cache.ValueStore, "COMMIT_ROWS", 3)
    path = tmp_path / "lengths"
    path.mkdir()
    casmi.cache.write_part(pl.DataFrame({"smiles": ["CCO", "CCN"], "n": [3, 3]}), path / f"{1:020d}.parquet")
    casmi.cache.write_part(pl.DataFrame({"smiles": ["CCO"], "n": [-1]}), path / f"{2:020d}.parquet")
    casmi.cache.write_part(pl.DataFrame({"smiles": ["C"], "n": [1]}), path / f"{2:019d}5.parquet")
    got = cached_values(path, ["CCO", "CCN", "CC"], _lengths, {"n": pl.Int64}, workers=1)
    assert sorted(got.rows()) == [("CC", 2), ("CCN", 3), ("CCO", 3)]
    assert sorted(p.name for p in (path / "values").iterdir())[:2] == [f"{0:012d}.arrow", f"{3:012d}.arrow"]  # 2+1, 1
    casmi.cache.write_part(pl.DataFrame({"smiles": ["CCCC"], "n": [-4]}), path / f"{3:020d}.parquet")  # old code
    assert cached_values(path, ["CCCC"], _lengths, {"n": pl.Int64}, workers=1).rows() == [("CCCC", -4)]
    assert len(json.loads((path / "legacy.json").read_text())) == 4


def test_a_legacy_import_conforms_streams_and_survives_a_torn_manifest(tmp_path, monkeypatch):
    """Old-layout parts whose dtypes differ from the caller's, or that hold a column it does not ask for, import as
    the caller's schema; a part over `COMMIT_ROWS` is read a commit at a time; an unreadable manifest re-imports
    (rows held twice, the first read); a crash before the key index's merge is healed by the next lookup."""
    monkeypatch.setattr(casmi.cache.ValueStore, "COMMIT_ROWS", 2)
    path = tmp_path / "lengths"
    path.mkdir()
    casmi.cache.write_part(pl.DataFrame({"smiles": ["CCO", "CCN", "C", "CC", "CCC"], "n": [3, 3, 1, 2, 3]},
                                        schema={"smiles": pl.String, "n": pl.Int32}), path / f"{1:020d}.parquet")
    casmi.cache.write_part(pl.DataFrame({"smiles": ["CCCC"], "n": [4], "extra": ["x"]}), path / f"{2:020d}.parquet")
    store = casmi.cache.ValueStore(path, {"n": pl.Int64})
    want = {"CCO": 3, "CCN": 3, "C": 1, "CC": 2, "CCC": 3, "CCCC": 4}
    assert dict(store.get(pl.Series(list(want))).rows()) == want
    assert len(list((path / "values").iterdir())) == 3  # 2 + 2 + (1 + 1): the big part in commits of two
    (path / "legacy.json").write_text("")  # torn by a crash
    assert dict(store.get(pl.Series(list(want))).rows()) == want and len(store) == 12
    monkeypatch.setattr(casmi.cache.ValueStore, "KEY_TAIL", 4)
    assert not (path / "keys").exists()  # a tail of 12 rows, never merged
    assert dict(store.get(pl.Series(["CCCC"])).rows()) == {"CCCC": 4} and (path / "keys").exists()


def test_a_value_store_refuses_no_values_and_null_keys(tmp_path):
    with pytest.raises(ValueError, match="value column"):
        casmi.cache.ValueStore(tmp_path / "s", {})
    with pytest.raises(ValueError, match="null key"):
        cached_values(tmp_path / "s", ["CC", None], _lengths, {"n": pl.Int64}, workers=1)


def _doubled(tasks: list[str]) -> list[tuple[str]]:
    return [(t * 2,) for t in tasks]


def test_a_value_column_may_be_named_smiles(tmp_path):
    """A store keyed by another column (here "task") may hold a value column "smiles", in either layout."""
    path = tmp_path / "couple"
    path.mkdir()
    casmi.cache.write_part(pl.DataFrame({"task": ["a"], "smiles": ["old"]}), path / f"{1:020d}.parquet")
    got = cached_values(path, ["a", "b", "b"], _doubled, {"smiles": pl.String}, workers=1, key="task")
    assert got.columns == ["task", "smiles"] and sorted(got.rows()) == [("a", "old"), ("b", "bb")]
    assert sorted(cached_values(path, ["b", "c"], _doubled, {"smiles": pl.String}, workers=1, key="task").rows()) == [
        ("b", "bb"), ("c", "cc")]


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
    assert cache.add(WORDS[:3], {"n": np.array([len(w) for w in WORDS[:3]])}) == 3
    # another run committed WORDS[1:3] meanwhile: its rows stand, and only the rest are added
    assert cache.add(WORDS[1:6], {"n": np.array([-1] * 5)}) == 3
    assert len(cache) == 6 and KeyIndex(tmp_path).open(cache.generation())[0] == 6  # merged past KEY_TAIL
    values = cache.columns()["n"]
    found = dict(cache.found(pl.Series(WORDS[:7])).rows())
    assert {w: int(values[r]) for w, r in found.items()} == {**{w: len(w) for w in WORDS[:3]}, **dict.fromkeys(WORDS[3:6], -1)}
    assert cache.add(WORDS[:2], {"n": np.array([0, 0])}) == 0 and len(cache) == 6


def test_appending_streams_chunks_commits_each_and_skips_held_rows(tmp_path):
    """Chunks written under one lock are committed every `commit_rows` (an index part each); `write_new` drops
    rows held or written before; a failure mid-append keeps the rows committed and written before it."""
    cache = _Lengths(tmp_path)
    cache.add(WORDS[:1], {"n": np.array([len(WORDS[0])])})
    with pytest.raises(RuntimeError), cache.appending(WORDS[:6], commit_rows=2) as out:
        assert out.write_new(WORDS[:3], {"n": np.array([len(w) for w in WORDS[:3]])}, {}) == 2
        assert out.write_new(WORDS[2:5], {"n": np.array([len(w) for w in WORDS[2:5]])}, {}) == 2
        raise RuntimeError("interrupted")
    assert len(cache) == 5 and len(cache.index_parts()) == 3
    values = cache.columns()["n"]
    assert {w: int(values[r]) for w, r in cache.found(pl.Series(WORDS[:6])).rows()} == {w: len(w) for w in WORDS[:5]}


def _resident_kib(path) -> int:
    """This process's resident pages of `path`'s maps (smaps), KiB."""
    total, ours = 0, False
    with open("/proc/self/smaps") as smaps:
        for line in smaps:
            head = line.split()
            if "-" in head[0] and ":" not in head[0]:  # a mapping's header
                ours = head[-1] == str(path)
            elif ours and head[0] == "Rss:":
                total += int(head[1])
    return total


def test_release_random_unmaps_read_only_random_maps_and_keeps_their_data(tmp_path):
    """A store read at random (`random_access`) is unmapped by `release_random`: its pages leave the process's
    resident set, a later read still sees the file. A private map is never released, even through a read-only view (its writes would go)."""
    src, rw = tmp_path / "store.npy", tmp_path / "rw.npy"
    want = np.arange(1 << 20, dtype=np.int64)  # 8 MiB
    np.save(src, want)
    np.save(rw, want)
    store, private = np.load(src, mmap_mode="r"), np.load(rw, mmap_mode="c")
    casmi.cache.random_access(store)
    private[:] = -1
    view = private[:]
    view.flags.writeable = False  # read-only array, private map: still never released
    casmi.cache.random_access(view)
    assert int(store.sum()) == int(want.sum()) and _resident_kib(src) >= 8 << 10
    casmi.cache.release_random()
    assert _resident_kib(src) < 64 and _resident_kib(rw) >= 8 << 10
    assert np.array_equal(store, want) and (private == -1).all()


def test_a_plain_append_keeps_no_smiles_alive(tmp_path, monkeypatch):
    """`rows`/`extend` append through `Appender.write`, which nothing dedups against: the appender holds none of
    their SMILES (a 98.6M-row build would hold every one until it ends)."""
    from casmi import cache as cache_mod

    held = []
    close = cache_mod.Appender.close
    monkeypatch.setattr(cache_mod.Appender, "close", lambda self: (held.append(len(self.held)), close(self))[1])
    c = CSRCache(tmp_path / "c", None, {None: {"n": (np.int64, ())}})
    rows = [f"C{i}" for i in range(3000)]
    c.extend(rows, lambda task: ({"n": np.array([len(s) for s in task], np.int64)}, {}),
             [rows[i:i + 500] for i in range(0, len(rows), 500)], 500, workers=1, commit_rows=1000)
    assert held == [0] and len(c) == 3000
