"""Small CPU contracts for exact mapping, cache rejection and resumable disk merging."""

import importlib.util
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from casmi.molstore import MolStore, process_smiles

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("fcp_transfer_cache", ROOT / "scripts/fcp/transfer_cache.py")
CACHE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CACHE)


def make_source(path, smiles):
    writer = CACHE.ShardWriter(path)
    for value in smiles:
        writer.append(process_smiles(value))
    writer.finish(smiles, {"start": 0, "fresh": len(smiles)})


def config(tmp_path, candidates, sources):
    out = tmp_path / "work"
    out.mkdir()
    return SimpleNamespace(out=out, candidates=candidates, sources=sources, workers=1, shard_size=2,
                           session_seconds=300, corpus_structures=tmp_path / "unused.parquet")


def test_exact_sorted_mapping_reuse_fresh_and_interrupted_merge(tmp_path, monkeypatch):
    source = tmp_path / "source"
    make_source(source, ["CCO", "CO", "[U]"])
    candidates = tmp_path / "candidates.parquet"
    pq.write_table(pa.table({"smiles": ["CCO", "CCC", "[U]", "CO", "CCO"]}), candidates)
    args = config(tmp_path, candidates, [source])
    code, state = CACHE.prepare(args)
    assert code == 0 and state["molecules"] == 4
    assert state["reuse_counts"] == {"None": 1, "0": 3}
    prepared = json.loads((args.out / "prepare.json").read_text())
    assert prepared["sources"][0]["accepted"]
    assert prepared["sources"][0]["cohorts"]["status_2"] == [2]
    with monkeypatch.context() as patch:
        tick = itertools.count()
        patch.setattr(CACHE, "time", SimpleNamespace(monotonic=lambda: next(tick)))
        args.session_seconds = 2
        code, progress = CACHE.merge(args)
    assert code == 75 and progress["molecules"] == 2
    args.session_seconds = 300
    code, _ = CACHE.merge(args)
    assert code == 0
    output = args.out / "molstore"
    smiles = pq.read_table(output / "smiles.parquet")["smiles"].to_pylist()
    assert smiles == ["CCC", "CCO", "CO", "[U]"]
    store = MolStore(output)
    for row, value in enumerate(smiles):
        actual = CACHE.record(store, row)
        expected = process_smiles(value)
        assert actual.status == expected.status
        for name in CACHE.FIELDS:
            np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    manifest = json.loads((output / "transfer_cache.json").read_text())
    assert manifest["status"] == "complete" and manifest["molecules"] == 4
    assert (output / "COMPLETED").read_text().strip() == CACHE.digest(output / "transfer_cache.json")
    for name, entry in manifest["files"].items():
        assert CACHE.digest(output / name) == entry["sha256"]
        assert CACHE.stat(output / name) == {key: entry[key] for key in ("size", "mtime_ns", "inode")}
    assert CACHE.merge(args)[0] == 0
    # Same-sized mutation is rejected on a repeat completion check.
    changed = np.load(output / "atom_feat.npy", mmap_mode="r+")
    changed[0, 0] = 1
    changed.flush()
    with pytest.raises(RuntimeError, match="payload changed"):
        CACHE.merge(args)


def test_incompatible_source_is_explicitly_rejected_and_not_reused(tmp_path):
    source = tmp_path / "source"
    make_source(source, ["CO"])
    corrupt = np.load(source / "atom_feat.npy", mmap_mode="r+")
    corrupt[0, 0] = 100
    corrupt.flush()
    candidates = tmp_path / "candidates.parquet"
    pq.write_table(pa.table({"smiles": ["CO"]}), candidates)
    args = config(tmp_path, candidates, [source])
    code, state = CACHE.prepare(args)
    assert code == 0 and state["reuse_counts"] == {"None": 1}
    audit = json.loads((args.out / "prepare.json").read_text())["sources"][0]
    assert audit["accepted"] is False
    assert "vocabulary" in audit["reason"]
    assert CACHE.merge(args)[0] == 0
    np.testing.assert_array_equal(MolStore(args.out / "molstore").atoms(0), process_smiles("CO").atom_feat)


def test_changed_bound_source_fails_resume(tmp_path):
    source = tmp_path / "source"
    make_source(source, ["CO"])
    candidates = tmp_path / "candidates.parquet"
    pq.write_table(pa.table({"smiles": ["CO"]}), candidates)
    args = config(tmp_path, candidates, [source])
    assert CACHE.prepare(args)[0] == 0
    altered = np.load(source / "frag_formula.npy", mmap_mode="r+")
    altered[0] = 0
    altered.flush()
    with pytest.raises(RuntimeError, match="bound input changed"):
        CACHE.prepare(args)


def test_copy_array_does_not_overwrite_next_shard():
    source = np.arange(5, dtype=np.int16)
    dest = np.full(20, -1, dtype=np.int16)
    CACHE.copy_array(source, dest, 3)
    np.testing.assert_array_equal(dest[3:8], source)
    assert (dest[:3] == -1).all() and (dest[8:] == -1).all()


def test_missing_optional_array_is_rejected(tmp_path):
    source = tmp_path / "source"
    make_source(source, ["CO"])
    (source / "bond_feat.npy").unlink()
    candidates = tmp_path / "candidates.parquet"
    pq.write_table(pa.table({"smiles": ["CO"]}), candidates)
    args = config(tmp_path, candidates, [source])
    assert CACHE.prepare(args)[0] == 0
    state = json.loads((args.out / "prepare.json").read_text())
    assert not state["sources"][0]["accepted"] and state["reuse_counts"] == {"None": 1}


def test_interrupted_completion_marker_recovers(tmp_path):
    source = tmp_path / "source"
    make_source(source, ["CO"])
    candidates = tmp_path / "candidates.parquet"
    pq.write_table(pa.table({"smiles": ["CO"]}), candidates)
    args = config(tmp_path, candidates, [source])
    assert CACHE.prepare(args)[0] == 0
    assert CACHE.merge(args)[0] == 0
    output = args.out / "molstore"
    (output / "COMPLETED").write_text("")
    assert CACHE.merge(args)[0] == 0
    assert (output / "COMPLETED").read_text().strip() == CACHE.digest(output / "transfer_cache.json")


def test_partial_shard_resume_does_not_replay_mapping(tmp_path, monkeypatch):
    source = tmp_path / "source"
    make_source(source, ["CO", "CCO"])
    candidates = tmp_path / "candidates.parquet"
    pq.write_table(pa.table({"smiles": ["CO", "CCO"]}), candidates)
    args = config(tmp_path, candidates, [source])
    clock = {"now": 0}
    original = CACHE.ShardWriter.append

    def interrupt_after_record(writer, record):
        original(writer, record)
        clock["now"] = 2

    with monkeypatch.context() as patch:
        patch.setattr(CACHE, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
        patch.setattr(CACHE.ShardWriter, "append", interrupt_after_record)
        args.session_seconds = 1
        code, result = CACHE.prepare(args)
    assert code == 75 and result["stage"] == "partial_shard" and result["partial_records"] == 1
    partial = json.loads((args.out / "shards/000000000.pending/partial.json").read_text())
    assert len(partial["status"]) == 1
    original_strings = CACHE.strings

    def check_seek(path, corpus=False, start_row=0):
        assert path == candidates and start_row == 2  # no source replay; candidate footer only
        return original_strings(path, corpus, start_row)

    with monkeypatch.context() as patch:
        patch.setattr(CACHE, "strings", check_seek)
        args.session_seconds = 300
        assert CACHE.prepare(args)[0] == 0
    assert CACHE.merge(args)[0] == 0
    assert pq.read_table(args.out / "molstore/smiles.parquet")["smiles"].to_pylist() == ["CCO", "CO"]


def test_source_audit_resumes_completed_sample(tmp_path, monkeypatch):
    source = tmp_path / "source"
    make_source(source, ["CO", "CCO"])
    candidates = tmp_path / "candidates.parquet"
    pq.write_table(pa.table({"smiles": ["CO", "CCO"]}), candidates)
    args = config(tmp_path, candidates, [source])
    clock = {"now": 0}
    original = CACHE.process_smiles
    calls = []

    def first_sample(value):
        calls.append(value)
        result = original(value)
        clock["now"] = 2
        return result

    with monkeypatch.context() as patch:
        patch.setattr(CACHE, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
        patch.setattr(CACHE, "process_smiles", first_sample)
        args.session_seconds = 1
        code, result = CACHE.prepare(args)
    assert code == 75 and result["stage"] == "source_audit" and calls == ["CO"]
    audit = json.loads((args.out / "audits/source_0.json").read_text())
    assert audit["checked"] == [0]
    calls.clear()

    def next_sample(value):
        calls.append(value)
        return original(value)

    with monkeypatch.context() as patch:
        patch.setattr(CACHE, "process_smiles", next_sample)
        args.session_seconds = 300
        assert CACHE.prepare(args)[0] == 0
    assert calls == ["CCO"]


def test_strings_seek_across_row_groups(tmp_path):
    file = tmp_path / "smiles.parquet"
    values = ["CO", "CCC", "C", "CCO", "CC"]
    pq.write_table(pa.table({"smiles": values}), file, row_group_size=2)
    assert [s for _, batch in CACHE.strings(file, start_row=3) for s in batch] == values[3:]
    assert list(CACHE.strings(file, start_row=5)) == []


def test_interrupted_shard_conversion_reopens_authoritative_raw_data(tmp_path, monkeypatch):
    path = tmp_path / "partial"
    smiles = ["CCO", "CO"]
    writer = CACHE.ShardWriter(path, "fixed-record-order")
    for value in smiles:
        writer.append(process_smiles(value))
    original = np.lib.format.open_memmap
    calls = {"n": 0}

    def interrupted_conversion(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("injected conversion interruption")
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np.lib.format, "open_memmap", interrupted_conversion)
        with pytest.raises(OSError, match="injected"):
            writer.finish(smiles, {"start": 0, "fresh": 2})
    assert all((path / f"{name}.bin").exists() for name in CACHE.FIELDS)
    replay = CACHE.ShardWriter(path, "fixed-record-order")
    assert len(replay.status) == 2
    replay.finish(smiles, {"start": 0, "fresh": 2})
    store = MolStore(path)
    for row, value in enumerate(smiles):
        for name in CACHE.FIELDS:
            np.testing.assert_array_equal(getattr(CACHE.record(store, row), name), getattr(process_smiles(value), name))


def test_finalized_pending_shard_recovers_after_cleanup_started(tmp_path):
    source = tmp_path / "source"
    make_source(source, ["CO"])
    candidates = tmp_path / "candidates.parquet"
    pq.write_table(pa.table({"smiles": ["CO"]}), candidates)
    args = config(tmp_path, candidates, [source])
    assert CACHE.prepare(args)[0] == 0
    final = args.out / "shards/000000000"
    pending = final.with_name("000000000.pending")
    final.rename(pending)
    # A crash can occur after shard.json is durable but during raw-bin cleanup.
    (pending / "bonds.bin").write_bytes(b"unused raw tail")
    state = json.loads((args.out / "prepare.json").read_text())
    state.update(prepared=0, last_smiles="", shards=[], status="building")
    CACHE.write_json(args.out / "prepare.json", state)
    assert CACHE.prepare(args)[0] == 0
    assert final.exists() and not pending.exists()
    assert CACHE.merge(args)[0] == 0
