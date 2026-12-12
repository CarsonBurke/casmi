"""Sparse three-cut cache parity, single-flight publication and invalidation."""

from __future__ import annotations

import multiprocessing as mp
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import pytest

from casmi import molstore as ms
from casmi.cache import CSRCache
from casmi.heavy_overlay import _OVERFLOW_GROUPS

_HEAVY = "CC(C)" * 10 + "O"
_SECOND = "OC(C)" * 9 + "N"
_LIMITS = dict(max_fragments=512, raw_cap=593)


def _base(tmp_path, computed=False):
    smiles = ["CCO", _HEAVY, _SECOND]
    records = [ms.process_smiles(s, max_fragments=_LIMITS["max_fragments"]) for s in smiles]
    assert [rec.status for rec in records] == [0, 1, 1]
    groups = ms.STORED_GROUPS if computed else ms.GROUPS
    cache = CSRCache(tmp_path / "base", None, groups)
    hydrogens = [r.atom_feat[:, 2] for r in records] if computed else None
    cache.add(smiles, *ms._columns(records, hydrogens, groups))
    return cache


def _open(cache, **kwargs):
    return ms.Heavy3CutMolStore(cache, persistent=True, **(_LIMITS | kwargs))


@pytest.mark.parametrize("computed", [False, True])
def test_reuse_after_eviction_and_reopen(tmp_path, computed):
    base = _base(tmp_path, computed)
    reference = ms.Heavy3CutMolStore(base, **_LIMITS)
    rows = np.array([1, 2, 1])
    expected = [reference.record(i) for i in rows]
    values, lengths = ms._columns(expected)
    assert not (base.root / "heavy_3cut_v1").exists()
    store = _open(base, max_cache_bytes=1)
    assert store.precompute_rows(np.array([0, 1, 2, 1, -1]), threads=2) == 2
    assert not store._upgraded and store._upgraded_bytes == 0
    state = pickle.dumps(store)
    assert len(state) < 1024
    assert ms.record_digest(pickle.loads(state).record(1)) == ms.record_digest(expected[0])
    assert len(list(store._overlay.root.glob("*/*.zst"))) == 2
    if not computed:
        assert np.shares_memory(store.record(0).frag_lo, store.frag_lo)
    assert not store._overlay._path(0).exists()
    with patch.object(ms, "record_from_graph_3cut_deduped", side_effect=AssertionError):
        assert ms.record_digest(store.record(1)) == ms.record_digest(expected[0])
        fresh = _open(base)
        with patch.object(fresh._overlay, "_read", side_effect=AssertionError):
            for key in ("frag_off", "formula_off"):
                np.testing.assert_array_equal(fresh.group_sizes(key, rows), lengths[key])
        assert not fresh._upgraded  # sizing read headers only
        got = fresh.record(1)
        assert ms.record_digest(got) == ms.record_digest(expected[0])
        assert np.shares_memory(got.atom_feat, fresh.atom_feat)
        for key in ms.COMPUTED:
            col = getattr(got, key)
            assert col.flags.aligned and not col.flags.writeable
        out = {k: np.empty_like(values[k]) for k in ms.COMPUTED}
        starts = {k: np.r_[0, np.cumsum(lengths[k])[:-1]] for k in ("frag_off", "formula_off")}
        fresh.fill(rows, out, starts)
        for key, col in out.items():
            np.testing.assert_array_equal(col, values[key])
        cols, sizes = next(fresh.records(rows))
        for key, col in cols.items():
            np.testing.assert_array_equal(col, values[key])
        for key, col in sizes.items():
            np.testing.assert_array_equal(col, lengths[key])


@pytest.mark.parametrize("raw_cap", [593, 8192])
def test_existing_exact_overflow_runs_same_selector(tmp_path, raw_cap):
    base = _base(tmp_path)
    full = ms.process_smiles(_HEAVY, max_fragments=8192)
    assert full.status == 0
    suffix = full.frag_cuts == 3
    extra = CSRCache(base.root / "overflow_k3_v1", None, _OVERFLOW_GROUPS)
    values = {key: getattr(full, key)[suffix] for key in ms.GROUPS["frag_off"]}
    values |= {key: getattr(full, key) for key in ms.GROUPS["formula_off"]}
    values["base_row"] = np.array([1], np.int64)
    extra.add(
        [_HEAVY],
        values,
        {"frag_off": np.array([suffix.sum()]), "formula_off": np.array([len(full.formulas)])},
    )
    binding = extra.root / "base_generation"
    binding.write_text("obsolete")
    with pytest.raises(ValueError, match="base generation"):
        _open(base)
    binding.write_text(base.generation())
    expected = ms.Heavy3CutMolStore(base, max_fragments=512, raw_cap=raw_cap).record(1)
    store = _open(base, raw_cap=raw_cap, max_cache_bytes=0)
    with patch.object(ms, "record_from_graph_3cut_deduped", side_effect=AssertionError):
        for _ in range(2):
            assert ms.record_digest(store.record(1)) == ms.record_digest(expected)


def test_generation_and_recipe_binding(tmp_path):
    with pytest.raises(ValueError, match="CSRCache"):
        _open(tmp_path)
    base = _base(tmp_path)
    store = _open(base)
    digest = ms.record_digest(store.record(1))
    base.add(["CC"], *ms._columns([ms.process_smiles("CC")]))
    assert ms.record_digest(_open(base).record(1)) == digest  # append doesn't renumber
    for changed in (dict(max_fragments=513), dict(raw_cap=594)):
        with pytest.raises(ValueError, match="recipe"):
            _open(base, **changed)
    store.raw_cap += 1
    with pytest.raises(ValueError, match="configuration"):
        store.record(1)
    store.raw_cap -= 1
    state = pickle.dumps(store)
    first = base.index_parts()[0]
    stat = first.stat()
    os.utime(first, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    with pytest.raises(ValueError, match="generation"):
        pickle.loads(state)
    with pytest.raises(ValueError, match="generation"):
        store.record(1)  # even RAM hits
    with pytest.raises(ValueError, match="generation"):
        store.group_sizes("frag_off", np.array([1]))
    with pytest.raises(ValueError, match="generation"):
        _open(base)


def test_bad_row_is_never_used(tmp_path):
    base = _base(tmp_path)
    store = _open(base, max_cache_bytes=0)
    store.record(1)
    path = store._overlay._path(1)
    data = path.read_bytes()
    other = store._overlay._path(2)
    other.parent.mkdir()
    other.write_bytes(data)
    with pytest.raises(ValueError, match="header"):
        store.group_sizes("formula_off", np.array([2]))
    path.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="payload"):
        store.record(1)
    path.write_bytes(data[:5])
    with pytest.raises(ValueError, match="truncated"):
        store.record(1)
    (store._overlay.root / "recipe.json").unlink()
    with pytest.raises(ValueError, match="missing recipe"):
        _open(base)


def _reader(base, barrier, processes):
    store = _open(base, max_cache_bytes=0)
    real = ms.record_from_graph_3cut_deduped

    def once(*args, **kwargs):
        (base.root / "computed").touch(exist_ok=False)
        return real(*args, **kwargs)

    def read(_):
        barrier.wait(timeout=20)
        return ms.record_digest(store.record(1))

    with patch.object(ms, "record_from_graph_3cut_deduped", once), ThreadPoolExecutor(2) as pool:
        digests = list(pool.map(read, range(2)))
    assert digests[0] == digests[1]
    (base.root / processes).write_text(digests[0])


def test_two_processes_with_prefetch_threads_publish_once(tmp_path):
    base = _base(tmp_path)
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(4)
    child = ctx.Process(target=_reader, args=(base, barrier, "child"))
    child.start()
    try:
        _reader(base, barrier, "parent")
        child.join(timeout=20)
        assert child.exitcode == 0
    finally:
        if child.is_alive():
            child.kill()
            child.join()
    assert (base.root / "computed").exists()
    assert (base.root / "child").read_text() == (base.root / "parent").read_text()
    assert not list(base.root.glob("heavy_3cut_v1/*/.pending"))


def test_trainer_opt_in_only():
    from scripts.v33.train_joint_v33 import build_arg_parser

    args = ["--forward-ckpt", "a", "--spectra-store", "b", "--train-bags", "c", "--out-dir", "d"]
    parser = build_arg_parser()
    assert not parser.parse_args(args).persistent_heavy_overlay
    assert parser.parse_args([*args, "--persistent-heavy-overlay"]).persistent_heavy_overlay
    with pytest.raises(SystemExit):
        parser.parse_args([*args, "--persistent-heavy-overlay", "--mol-store", "e"])
