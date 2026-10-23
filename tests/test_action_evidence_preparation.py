"""Representation and durability tests; no neural models or shared compute jobs."""
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.action_evidence import preparation as prep
from casmi.action_evidence import producer_equivalence as equivalence
from casmi.action_evidence.data import sha256
from casmi.molstore import MolStore, process_smiles


def population(tmp_path, smiles=("CCO", "COC", "CCC")):
    packet = tmp_path / "packet"
    packet.mkdir()
    pl.DataFrame({"smiles": smiles}).write_parquet(packet / "molecules.parquet")
    pl.DataFrame({"query_id": ["train:0"], "spectra": [[0]]}).write_parquet(packet / "queries.parquet")
    pl.DataFrame({"query_id": ["train:0"] * len(smiles), "smiles": smiles}).write_parquet(packet / "candidates.parquet")
    (packet / "manifest.json").write_text(json.dumps({"outputs": {name: sha256(packet / name) for name in
        ("molecules.parquet", "queries.parquet", "candidates.parquet")}}))
    return packet


def assert_representation(store, smiles):
    for i, smiles_i in enumerate(smiles):
        expected = process_smiles(smiles_i)
        actual = prep._record(store, i)
        assert actual.status == expected.status
        for name in prep.FIELDS:
            np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


def test_complete_chemistry_is_exact_and_source_bound(tmp_path):
    packet = population(tmp_path)
    result = prep.prepare_chemistry(packet, workers=1, shard_size=2)
    assert result["newly_computed_molecules"] == 3
    assert result["reused_molecules"] == 0
    assert result["neural_model_states_reused"] is False
    assert_representation(prep.verify_chemistry(packet), ["CCO", "COC", "CCC"])
    assert prep.prepare_chemistry(packet, workers=1) == result
    with (packet / "molstore/frag_lo.npy").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="chemistry payload changed"):
        prep.verify_chemistry(packet)


def test_producer_change_rejects_unless_proven_equivalent(tmp_path, monkeypatch):
    packet = population(tmp_path)
    prep.prepare_chemistry(packet, workers=1, shard_size=2)
    manifest = packet / "chemistry_manifest.json"
    recorded = json.loads(manifest.read_text())
    molstore_now = recorded["producer"]["modules"]["molstore"]
    preparation_now = recorded["producer"]["preparation_sha256"]

    def record(producer=None, **modules):  # the packet as if written by another producer revision
        changed = json.loads(json.dumps(recorded))
        changed["producer"]["modules"].update(modules)
        changed["producer"].update(producer or {})
        manifest.write_text(json.dumps(changed))

    def rejected():
        with pytest.raises(ValueError, match="producer binding changed"):
            prep.verify_chemistry(packet)

    old = "0" * 64
    record(molstore=old)
    rejected()  # no proof
    monkeypatch.setitem(equivalence.EQUIVALENT, "molstore", {old: {molstore_now: "proof"}})
    assert_representation(prep.verify_chemistry(packet), ["CCO", "COC", "CCC"])
    record(molstore=old, chem=old)
    rejected()  # the proof covers molstore only
    record(producer={"preparation_sha256": old}, molstore=old)
    rejected()
    monkeypatch.setitem(equivalence.EQUIVALENT, "preparation", {old: {preparation_now: "proof"}})
    assert_representation(prep.verify_chemistry(packet), ["CCO", "COC", "CCC"])
    record(producer={"numpy": "0"}, molstore=old)
    rejected()  # only module and preparation.py revisions can be proven equivalent
    monkeypatch.setitem(equivalence.EQUIVALENT, "molstore", {old: {"2" * 64: "proof"}})
    record(molstore=old)
    rejected()  # proven for another revision, not the current one


def test_resume_keeps_completed_chunks_and_recomputes_only_incomplete_chunk(tmp_path, monkeypatch):
    packet = population(tmp_path)
    actual = prep.process_smiles
    calls = []

    def interrupted(smiles):
        calls.append(smiles)
        if len(calls) == 3:
            raise RuntimeError("interrupted")
        return actual(smiles)

    monkeypatch.setattr(prep, "process_smiles", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        prep.prepare_chemistry(packet, workers=1, shard_size=2)
    journal = json.loads((packet / "chemistry_preparation/journal.json").read_text())
    assert len(journal["shards"]) == 1
    first_digest = journal["shards"][0]["sha256"]
    calls.clear()
    monkeypatch.setattr(prep, "process_smiles", lambda s: (calls.append(s), actual(s))[1])
    prep.prepare_chemistry(packet, workers=1, shard_size=2)
    assert calls == ["CCC"]
    assert sha256(Path(journal["shards"][0]["path"])) == first_digest
    assert_representation(MolStore(packet / "molstore"), ["CCO", "COC", "CCC"])


def test_changed_shard_rejects_resume(tmp_path, monkeypatch):
    packet = population(tmp_path)
    actual = prep.process_smiles
    monkeypatch.setattr(prep, "process_smiles", lambda s: (_ for _ in ()).throw(RuntimeError()) if s == "CCC" else actual(s))
    with pytest.raises(RuntimeError):
        prep.prepare_chemistry(packet, 1, shard_size=2)
    shard = next((packet / "chemistry_preparation").glob("shard-*.npz"))
    with shard.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checkpoint shard changed"):
        prep.prepare_chemistry(packet, 1, shard_size=2)


def make_reuse_cache(tmp_path):
    cache = tmp_path / "reuse"
    folder = cache / "molstore"
    folder.mkdir(parents=True)
    smiles = ["CCO", "COC"]
    arrays = prep._pack([process_smiles(s) for s in smiles])
    for name, value in arrays.items():
        np.save(folder / f"{name}.npy", value)
    pl.DataFrame({"smiles": smiles}).write_parquet(folder / "smiles.parquet")
    binding = prep.producer_binding()
    source = {key: binding[key] for key in ("numpy", "rdkit", "recipe")}
    source["modules"] = {name: {"sha256": digest} for name, digest in binding["modules"].items()}
    (cache / "prepare.json").write_text(json.dumps({"status": "complete", "source_code": source,
                                                   "sources": [{"accepted": True, "evidence_scope": "sampled"}]}))
    (cache / "merge.json").write_text(json.dumps({"status": "complete", "molecules": 2,
        "files": {file.name: {"sha256": sha256(file)} for file in folder.iterdir()}}))
    return cache


def test_verified_reuse_preserves_exact_atom_order_and_computes_only_missing(tmp_path, monkeypatch):
    packet = population(tmp_path)
    cache = make_reuse_cache(tmp_path)
    actual = prep.process_smiles
    calls = []
    monkeypatch.setattr(prep, "process_smiles", lambda s: (calls.append(s), actual(s))[1])
    result = prep.prepare_chemistry(packet, 1, reuse_cache=cache, shard_size=2)
    assert calls == ["CCC"]
    assert result["reused_molecules"] == 2
    assert result["reuse"]["source_scopes"] == ["sampled"]
    assert_representation(prep.verify_chemistry(packet), ["CCO", "COC", "CCC"])


@pytest.mark.parametrize("change", ["source", "payload", "mapping"])
def test_reuse_rejects_incompatible_or_changed_inputs(tmp_path, change):
    packet = population(tmp_path)
    cache = make_reuse_cache(tmp_path)
    if change == "source":
        path = cache / "prepare.json"
        value = json.loads(path.read_text())
        value["source_code"]["recipe"]["max_k"] = 2
        path.write_text(json.dumps(value))
    elif change == "payload":
        with (cache / "molstore/frag_lo.npy").open("ab") as stream:
            stream.write(b"changed")
    else:
        pl.DataFrame({"smiles": ["COC", "CCO"]}).write_parquet(cache / "molstore/smiles.parquet")
    with pytest.raises(ValueError, match="reuse cache"):
        prep.prepare_chemistry(packet, 1, reuse_cache=cache)


def test_completion_recovers_atomic_rename_publication_gap(tmp_path, monkeypatch):
    packet = population(tmp_path)
    actual = prep._atomic_json

    def fail_publish(path, value):
        if path.name == "chemistry_manifest.json":
            raise RuntimeError("publish interrupted")
        actual(path, value)

    monkeypatch.setattr(prep, "_atomic_json", fail_publish)
    with pytest.raises(RuntimeError, match="publish interrupted"):
        prep.prepare_chemistry(packet, 1)
    assert (packet / "molstore/preparation.json").exists()
    monkeypatch.setattr(prep, "_atomic_json", actual)
    result = prep.prepare_chemistry(packet, 1)
    assert result["molecules"] == 3
    prep.verify_chemistry(packet)


def test_actual_spawn_preparation_matches_serial_representation(tmp_path):
    packet = population(tmp_path)
    result = prep.prepare_chemistry(packet, workers=2, shard_size=2)
    assert result["newly_computed_molecules"] == 3
    assert_representation(prep.verify_chemistry(packet), ["CCO", "COC", "CCC"])


def test_soft_lease_stops_at_durable_shard_boundary_and_resumes(tmp_path, monkeypatch):
    packet = population(tmp_path)
    checks = iter([False, True])
    monkeypatch.setattr(prep, "_lease_expired", lambda started, seconds: seconds is not None and next(checks, True))
    stopped = prep.prepare_chemistry(packet, 1, shard_size=2, session_seconds=1)
    assert stopped["status"] == "resume"
    assert stopped["completed_molecules"] == 2
    assert not (packet / "chemistry_manifest.json").exists()
    result = prep.prepare_chemistry(packet, 1, shard_size=2)
    assert result["molecules"] == 3
    assert_representation(prep.verify_chemistry(packet), ["CCO", "COC", "CCC"])


def test_reuse_full_hash_proof_survives_resume_but_changed_inode_metadata_forces_hash(tmp_path, monkeypatch):
    import os

    cache = make_reuse_cache(tmp_path)
    receipt = tmp_path / "verified.json"
    binding = prep.producer_binding()
    actual = prep.sha256
    hashes = []

    def counted(path):
        if path.parent == cache / "molstore":
            hashes.append(path.name)
        return actual(path)

    monkeypatch.setattr(prep, "sha256", counted)
    prep._verified_reuse(cache, binding, receipt)
    assert len(hashes) == 16
    hashes.clear()
    prep._verified_reuse(cache, binding, receipt)
    assert hashes == []
    changed = cache / "molstore/frag_lo.npy"
    before = changed.stat()
    with changed.open("r+b") as stream:
        stream.seek(-1, 2)
        value = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([value[0] ^ 1]))
    # Restoring mtime and preserving length does not restore ctime continuity.
    os.utime(changed, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match="reuse cache payload changed"):
        prep._verified_reuse(cache, binding, receipt)
    assert hashes
