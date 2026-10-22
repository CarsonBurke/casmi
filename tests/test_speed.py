"""The fast paths of data loading give what the plain ones give: per-table caches, read-ahead and the
loaders' wait timing."""

from __future__ import annotations

import os

import numpy as np
import polars as pl

from casmi.cache import file_arrays, read_ahead
from casmi.molstore import MolStore, mol_cache
from casmi.training import Waited

SMILES = ["CCO", "c1ccccc1O", "CC(=O)O", "CCN", "O=C(O)c1ccccc1", "not a smiles", "CCCCCC", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"]


def test_file_arrays_compute_once_per_version_of_the_file(tmp_path):
    source, root, calls = tmp_path / "table.bin", tmp_path / "derived", []

    def compute() -> dict[str, np.ndarray]:
        calls.append(source.read_bytes())
        data = np.frombuffer(calls[-1], np.uint8)
        return {"double": data.astype(np.int64) * 2, "pairs": np.stack([data, data], 1)}

    source.write_bytes(bytes(range(5)))
    first = file_arrays(root, source, compute)
    again = file_arrays(root, source, compute)
    assert len(calls) == 1 and first.keys() == again.keys() == {"double", "pairs"}
    assert all(a.dtype == b.dtype and (a == b).all() for a, b in zip(first.values(), again.values(), strict=True))
    assert first["double"].tolist() == [0, 2, 4, 6, 8] and first["pairs"].shape == (5, 2)
    source.write_bytes(bytes(range(7)))  # another version: computed again, and the old one's arrays are gone
    assert len(file_arrays(root, source, compute)["double"]) == 7 and len(calls) == 2
    assert len([p for p in root.iterdir() if p.is_dir()]) == 1
    stat = source.stat()
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1))  # the same bytes written again are another version too
    file_arrays(root, source, compute)
    assert len(calls) == 3


def test_read_ahead_takes_any_spans_of_a_map_and_ignores_other_arrays(tmp_path):
    data = np.arange(100_000, dtype=np.int16).reshape(-1, 2)
    np.save(tmp_path / "a.npy", data)
    data.tofile(tmp_path / "a.bin")
    for mapped in (np.load(tmp_path / "a.npy", mmap_mode="r"), np.memmap(tmp_path / "a.bin", np.int16, "r", shape=data.shape)):
        read_ahead(mapped, np.array([49_990, 0, 7, 7, 20_000]), np.array([50_000, 1, 7, 9, 30_000]))  # the last entries too
        assert (mapped == data).all()
    read_ahead(data, np.array([0]), np.array([10]))
    read_ahead(np.load(tmp_path / "a.npy", mmap_mode="r"), np.zeros(0, np.int64), np.zeros(0, np.int64))


def test_store_read_ahead_leaves_the_records_as_they_are():
    cache = mol_cache()
    rows = cache.rows(pl.Series(SMILES[:5]), workers=2)
    store = MolStore(cache)
    before = [np.array(store.fragments(int(r))[0]) for r in rows]
    store.read_ahead(rows[[3, 0, 0, 4]])
    store.read_ahead(np.zeros(0, np.int64))
    assert all((np.array(store.fragments(int(r))[0]) == b).all() for r, b in zip(rows, before, strict=True))


def test_waited_sums_the_time_spent_waiting_for_items(monkeypatch):
    import casmi.training as training

    clock = iter(range(100))
    monkeypatch.setattr(training.time, "perf_counter", lambda: 10.0 * next(clock))  # each wait: one tick apart
    waited = Waited([1, 2, 3])
    seen = []
    for x in waited:
        seen.append((x, waited.take()))
    assert seen == [(1, 10.0), (2, 10.0), (3, 10.0)]
    assert waited.take() == 10.0 and waited.take() == 0.0  # the wait that found the end
