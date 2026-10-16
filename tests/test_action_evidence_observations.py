import json

import numpy as np
import polars as pl
import pytest

from casmi.action_evidence.data import sha256, verify_spectrum_sources
from casmi.action_evidence.materialize import EDGE_DTYPE, ObservationStore, materialize, retained_peaks
from casmi.action_evidence.runtime import FrozenStore, features
from casmi.chem import PROTON, formula_mass, formula_vector, metric_key, parse_formula


def test_peak_selection_ties_use_original_peak_ids():
    np.testing.assert_array_equal(retained_peaks(np.array([1., 2., 2., 2., .1]), 2), [1, 2])
    assert EDGE_DTYPE.itemsize == 7


def _packet_fixture(tmp_path):
    packet, spectra_path = tmp_path / "packet", tmp_path / "spectra"
    frozen = packet / "frozen"
    frozen.mkdir(parents=True)
    spectra_path.mkdir()
    s = "CCO"
    q = "eval:0"
    pl.DataFrame({"query_id": [q], "split": ["evaluation"], "cell": ["np/C3"],
                  "truth_key": [metric_key(s)], "spectra": [[0]]}).write_parquet(packet / "queries.parquet")
    pl.DataFrame({"query_id": [q], "smiles": [s], "metric_key": [metric_key(s)],
                  "origin": ["retrieved_frozen_pool"]}).write_parquet(packet / "candidates.parquet")
    pl.DataFrame({"smiles": [s]}).write_parquet(packet / "molecules.parquet")
    outputs = {name: sha256(packet / name) for name in ("queries.parquet", "candidates.parquet", "molecules.parquet")}
    (packet / "manifest.json").write_text(json.dumps({"outputs": outputs}))
    formula = parse_formula("C2H6O")
    mass = formula_mass(formula)
    # Two atom-distinct aliases of one formula deliberately stress ambiguity and
    # exact peak sharing. These are representation fixtures, not chemical labels.
    arrays = {"frozen": np.ones((1, 4, 4), np.float16), "lo": np.array([[1, 2, 4, 7]], np.uint64),
              "hi": np.zeros((1, 4), np.uint64), "formulas": np.tile(formula_vector(formula), (1, 4, 1)),
              "masses": np.full((1, 4), mass), "counts": np.array([4], np.int32),
              "status": np.array([0], np.int8), "fragment_ids": np.arange(4)[None]}
    for name, value in arrays.items():
        np.save(frozen / f"{name}.npy", value)
    (frozen / "manifest.json").write_text(json.dumps({
        "packet_sha256": sha256(packet / "manifest.json"), "checkpoint_sha256": "a" * 64,
        "files": {f"{name}.npy": sha256(frozen / f"{name}.npy") for name in arrays}}))
    np.save(spectra_path / "mz.npy", np.array([mass + PROTON]))
    np.save(spectra_path / "intensity.npy", np.array([1.], np.float32))
    np.save(spectra_path / "peak_off.npy", [0, 1])
    np.save(spectra_path / "ce.npy", [[20.]])
    (spectra_path / "adducts.txt").write_text("[M+H]+")
    pl.DataFrame({"spec_id": [0], "mol_id": [0], "precursor_mz": [mass + PROTON], "adduct_id": [0],
                  "lib_id": [0], "domain_id": [0], "high_res": [True], "adduct": ["[M+H]+"]}).write_parquet(
                      spectra_path / "meta.parquet")
    population = json.loads((packet / "manifest.json").read_text())
    # The runtime source verifier deliberately recognizes the canonical store role.
    canonical_store = tmp_path / "spectra_store"
    spectra_path.rename(canonical_store)
    spectra_path = canonical_store
    population["sources"] = {str(p.resolve()): sha256(p) for p in spectra_path.iterdir()}
    (packet / "manifest.json").write_text(json.dumps(population))
    frozen_binding = json.loads((frozen / "manifest.json").read_text())
    frozen_binding["packet_sha256"] = sha256(packet / "manifest.json")
    (frozen / "manifest.json").write_text(json.dumps(frozen_binding))
    return packet, spectra_path


def test_packed_edges_keep_peak_identity_and_break_control_consistently(tmp_path):
    packet, spectra_path = _packet_fixture(tmp_path)
    q, s = "eval:0", "CCO"
    materialize(packet, spectra_path)
    observation = ObservationStore(packet)
    observation.verify()
    edges = observation.assignments(q, s, 0)
    assert len(edges) == 4
    assert set(edges["peak"]) == {0}
    assert set(edges["fragment"]) == {0, 1, 2, 3}
    assert observation.get(q, s, [0])[:, :, 0].sum() == 1.
    row = {"smiles": s}
    store = FrozenStore(packet)
    intact = features(store, observation, q, [row], [0], 1, 1)
    broken = features(store, observation, q, [row], [0], 1, 1, broken=True)
    # Both controls preserve exact total edge count and peak evidence, while the
    # mapped parent atom-mask representation itself is never shuffled.
    assert np.count_nonzero(intact["ion"]) == np.count_nonzero(broken["ion"]) == 4
    np.testing.assert_array_equal(intact["lo"], broken["lo"])
    np.testing.assert_array_equal(intact["peaks"], broken["peaks"])
    with (spectra_path / "mz.npy").open("ab") as stream:
        stream.write(b"mutation")
    with pytest.raises(ValueError, match="spectrum source changed"):
        verify_spectrum_sources(packet, spectra_path)



def _three_query_fixture(tmp_path):
    packet, spectra = _packet_fixture(tmp_path)
    for name in ("queries", "candidates"):
        frame = pl.read_parquet(packet / f"{name}.parquet")
        pl.concat([frame.with_columns(pl.lit(f"eval:{i}").alias("query_id")) for i in range(3)]).write_parquet(
            packet / f"{name}.parquet")
    path = packet / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["outputs"] = {name: sha256(packet / name) for name in manifest["outputs"]}
    path.write_text(json.dumps(manifest))
    path = packet / "frozen/manifest.json"
    frozen = json.loads(path.read_text())
    frozen["packet_sha256"] = sha256(packet / "manifest.json")
    path.write_text(json.dumps(frozen))
    return packet, spectra


def _stop_after_first_chunk(monkeypatch):
    import casmi.action_evidence.materialize as module

    checks = iter([False, True])
    monkeypatch.setattr(module, "_lease_expired", lambda started, seconds: seconds is not None and next(checks, True))


def test_observation_resume_matches_complete_output_and_keeps_all_rows(tmp_path, monkeypatch):
    _stop_after_first_chunk(monkeypatch)
    packet, spectra = _three_query_fixture(tmp_path / "resumed")
    result = materialize(packet, spectra, chunk_rows=1, session_seconds=1e-12)
    assert result["status"] == "resume"
    assert result["completed_candidate_rows"] == 1
    assert not (packet / "observations").exists()
    journal = json.loads((packet / "observation_preparation/journal.json").read_text())
    digest = journal["chunks"][0]["files"]["edges.bin"]
    completed = materialize(packet, spectra, chunk_rows=1)
    assert completed["status"] == "complete"
    assert completed["manifest"]["candidate_acquisitions"] == 3
    assert completed["manifest"]["edge_count"] == 12
    assert sha256(packet / "observation_preparation/chunks/000000000/edges.bin") == digest
    other, other_spectra = _three_query_fixture(tmp_path / "uninterrupted")
    materialize(other, other_spectra, chunk_rows=1)
    for name in completed["manifest"]["files"]:
        assert sha256(packet / "observations" / name) == sha256(other / "observations" / name)
    assert materialize(packet, spectra, chunk_rows=1)["status"] == "complete"


def test_observation_resume_rejects_corrupt_completed_chunk(tmp_path, monkeypatch):
    _stop_after_first_chunk(monkeypatch)
    packet, spectra = _three_query_fixture(tmp_path)
    materialize(packet, spectra, chunk_rows=1, session_seconds=1e-12)
    with (packet / "observation_preparation/chunks/000000000/edges.bin").open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="checkpoint payload changed"):
        materialize(packet, spectra, chunk_rows=1)
    assert not (packet / "observations").exists()


def test_observation_orphan_chunk_is_verified_and_recovered(tmp_path, monkeypatch):
    import casmi.action_evidence.materialize as module

    packet, spectra = _packet_fixture(tmp_path)
    write = module.write_json

    def interrupted(path, value):
        if path.name == "journal.json" and value["chunks"]:
            raise RuntimeError("journal publication interrupted")
        write(path, value)

    monkeypatch.setattr(module, "write_json", interrupted)
    with pytest.raises(RuntimeError, match="journal publication interrupted"):
        materialize(packet, spectra, chunk_rows=1)
    assert (packet / "observation_preparation/chunks/000000000/manifest.json").exists()
    monkeypatch.setattr(module, "write_json", write)
    monkeypatch.setattr(module, "sparse_evidence", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("completed chunk must not be recomputed")))
    assert materialize(packet, spectra, chunk_rows=1)["status"] == "complete"


def test_spawn_workers_keep_deterministic_edge_order(tmp_path):
    packet, spectra = _three_query_fixture(tmp_path / "parallel")
    parallel = materialize(packet, spectra, chunk_rows=1, workers=2)
    other, other_spectra = _three_query_fixture(tmp_path / "serial")
    serial = materialize(other, other_spectra, chunk_rows=1)
    assert parallel["manifest"]["edge_count"] == serial["manifest"]["edge_count"] == 12
    for name in parallel["manifest"]["files"]:
        assert sha256(packet / "observations" / name) == sha256(other / "observations" / name)
