"""Only the explicitly shared training cache can reuse its committed suffix."""

from unittest.mock import Mock

import numpy as np

from casmi.cache import CACHE
from casmi.chem import MetricKeys
from casmi.v32 import input as serving


def append(store, *pairs):
    names, keys = zip(*pairs, strict=True)
    assert store.add(list(names), {"key": np.array(keys, dtype=store.DTYPE)}) == len(names)


def indexed(root):
    store = MetricKeys(root / CACHE.name / MetricKeys.NAME)
    append(store, ("head", "A" * 14))
    store.refresh_keys(workers=1, min_tail=0)
    return store


def snapshot(store):
    return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in store.root.rglob("*") if p.is_file()}


def test_committed_training_tail_is_reused_without_any_shared_writes(tmp_path, monkeypatch):
    store = indexed(tmp_path)
    append(store, ("recent", "B" * 14), ("invalid", ""))
    append(store, ("next", "C" * 14))
    before = snapshot(store)
    exact = Mock(
        side_effect={"recent": "B" * 14, "invalid": None, "next": "C" * 14, "missing": "D" * 14}.__getitem__
    )
    monkeypatch.setattr(serving, "metric_key", exact)
    resolve = serving.cached_metric_key_fn(cache_root=tmp_path)
    names = ["head", " recent ", "next", "invalid", "missing", "recent", ""]
    resolve.prefetch(names)
    exact.assert_not_called()
    expected = ["A" * 14, "B" * 14, "C" * 14, None, "D" * 14, "B" * 14, None]
    assert [resolve(s) for s in names] == expected
    assert [resolve(s) for s in reversed(names)] == expected[::-1]
    exact.assert_called_once_with("missing")
    assert snapshot(store) == before


def test_batch_index_built_once_even_for_simultaneous_resolvers(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import casmi.cache as module

    store = indexed(tmp_path)
    append(store, ("recent", "B" * 14))
    hash_call = Mock(wraps=module.key_hashes)
    monkeypatch.setattr(module, "key_hashes", hash_call)
    with ThreadPoolExecutor(2) as pool:
        resolvers = list(pool.map(lambda _: serving.cached_metric_key_fn(cache_root=tmp_path), range(2)))
    hash_call.assert_called_once_with(["recent"])
    assert resolvers[0]._tail is resolvers[1]._tail
    assert all(not table.flags.writeable for table in resolvers[0]._tail.values())
    append(store, ("next", "C" * 14))
    old = resolvers[0]
    new = serving.cached_metric_key_fn(cache_root=tmp_path)
    monkeypatch.setattr(serving, "metric_key", fallback := Mock(return_value="C" * 14))
    assert old("recent") == new("recent") == "B" * 14
    assert new("next") == "C" * 14
    fallback.assert_not_called()
    # An existing capture stays bound to the rows that were committed at open.
    assert old("next") == "C" * 14
    fallback.assert_called_once_with("next")


def test_primary_hash_collision_never_substitutes_a_different_spelling(tmp_path, monkeypatch):
    import casmi.cache as module

    real = module.key_hashes

    def colliding(words):
        packed = real(words).copy()
        packed[:, 0] = 7
        return packed

    monkeypatch.setattr(module, "key_hashes", colliding)
    store = indexed(tmp_path)
    append(store, ("recent", "B" * 14), ("other", "C" * 14))
    lookup = serving.cached_metric_key_fn(cache_root=tmp_path)
    monkeypatch.setattr(serving, "metric_key", fallback := Mock(return_value=None))
    names = ["other", "head", "recent", "no-key"]
    lookup.prefetch(names)
    assert [lookup(name) for name in names] == ["C" * 14, "A" * 14, "B" * 14, None]
    fallback.assert_called_once_with("no-key")


def test_oversized_suffix_uses_prefix_and_exact_miss(tmp_path, monkeypatch):
    store = indexed(tmp_path)
    append(store, ("recent", "B" * 14), ("next", "C" * 14))
    monkeypatch.setattr(MetricKeys, "KEY_TAIL", 1)
    lookup = serving.cached_metric_key_fn(cache_root=tmp_path)
    monkeypatch.setattr(serving, "metric_key", fallback := Mock(return_value="B" * 14))
    assert lookup("head") == "A" * 14
    assert lookup("recent") == "B" * 14
    fallback.assert_called_once_with("recent")
    assert lookup._tail is None


def test_generation_change_rejects_both_lookups(tmp_path, monkeypatch):
    store = indexed(tmp_path)
    append(store, ("recent", "B" * 14))
    monkeypatch.setattr(MetricKeys, "generation", Mock(side_effect=[store.generation(), "new-root"]))
    monkeypatch.setattr(serving, "metric_key", fallback := Mock(return_value=None))
    lookup = serving.cached_metric_key_fn(cache_root=tmp_path)
    assert lookup("head") is None and lookup("recent") is None
    assert fallback.call_count == 2


def test_broken_row_offsets_cannot_bind_the_neighbor_key(tmp_path, monkeypatch):
    import polars as pl

    store = indexed(tmp_path)
    append(store, ("recent", "B" * 14), ("next", "C" * 14))
    tail = store.index_parts()[-1]
    frame = pl.read_parquet(tail)
    frame.with_columns(pl.col("row").reverse()).write_parquet(tail)
    monkeypatch.setattr(serving, "metric_key", fallback := Mock(return_value=None))
    lookup = serving.cached_metric_key_fn(cache_root=tmp_path)
    assert lookup("head") == "A" * 14
    assert lookup("recent") is None
    fallback.assert_called_once_with("recent")


def test_short_column_keeps_complete_prefix(tmp_path, monkeypatch):
    store = indexed(tmp_path)
    append(store, ("recent", "B" * 14))
    with (store.root / "key.bin").open("r+b") as stream:
        stream.truncate(store.DTYPE.itemsize)
    monkeypatch.setattr(serving, "metric_key", fallback := Mock(return_value=None))
    lookup = serving.cached_metric_key_fn(cache_root=tmp_path)
    assert lookup("head") == "A" * 14
    assert lookup("recent") is None
    fallback.assert_called_once_with("recent")


def test_tail_row_numbers_across_streaming_batch_boundary(tmp_path, monkeypatch):
    store = indexed(tmp_path)
    size = 16387
    names = [f"candidate-{i}" for i in range(size)]
    keys = np.array([f"{i:014d}" for i in range(size)], dtype=store.DTYPE)
    assert store.add(names, {"key": keys}) == size
    lookup = serving.cached_metric_key_fn(cache_root=tmp_path)
    monkeypatch.setattr(serving, "metric_key", Mock(side_effect=AssertionError("unexpected fallback")))
    indices = [16384, 16383, 16386, 0, 12, 16384]
    lookup.prefetch(names[i] for i in indices)
    assert [lookup(names[i]) for i in indices] == [keys[i].decode("ascii") for i in indices]
