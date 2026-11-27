from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.aligned.feedback_contract import verify_writer_release
from casmi.aligned.writer_synth import (
    ADMISSION,
    ARRAYS,
    RELEASE,
    RUNTIME,
    SYNTH_ZERO,
    TRAINING_DATA,
    _store,
    open_admitted_writer,
)
from scripts.editsearch import c3_neural_context_v2, c3_neural_score, c3_neural_synth, c3_neural_writer


def test_synthetic_release_requires_separate_admission(tmp_path):
    for name in RUNTIME:
        (tmp_path / name).write_text(name)
    fixture = {name: receipt.file_digest(tmp_path / name) for name in RUNTIME}
    path = tmp_path / "release.json"
    receipt.write(path, {"format": RELEASE, "config": {"training_data": TRAINING_DATA},
                         "inputs": fixture, "paths": dict(zip(RUNTIME, RUNTIME, strict=True))})
    with pytest.raises(ValueError, match="joint fit admission"):
        verify_writer_release(path)
    stamp = tmp_path / "admitted.json"
    receipt.write(stamp, {"format": ADMISSION, "inputs": {"release": receipt.file_digest(path)}, "runtime": fixture})
    assert open_admitted_writer(path, stamp)["checkpoint"] == tmp_path / "checkpoint"
    (tmp_path / "checkpoint").write_text("replaced")
    with pytest.raises(ValueError, match="Content differs"):
        open_admitted_writer(path, stamp)


@pytest.mark.parametrize("damage", ["omitted_audit", "array_bytes", "array_geometry"])
def test_synthetic_store_rejects_nested_ancestry_mismatch(tmp_path: Path, damage: str):
    build_file, manifest_file = (tmp_path / name for name in ("build.json", "manifest.json"))
    writer = {"sha256": "a" * 64, "bytes": 3}
    audit = dict.fromkeys(SYNTH_ZERO, 0) | {"condition_pool_size": 1}
    cohort = {"pack_cohort_sha256": "cohort"}
    cfg = {"cohort_sha256": "cohort", "input_identity_provenance": {"compact": "retrospective"}}
    arrays = {}
    for name in ARRAYS:
        file = tmp_path / f"{name}.npy"
        np.save(file, np.zeros(1, dtype=np.int32))
        arrays[file.name] = receipt.file_digest(file) | {"relpath": file.name, "shape": [1], "dtype": "int32"}
    if damage == "omitted_audit":
        audit.pop("condition_v3_copy_guard_overlap")
    if damage == "array_bytes":
        np.save(tmp_path / "c_ion_mz.npy", np.ones(1, dtype=np.int32))
    if damage == "array_geometry":
        arrays["present.npy"]["shape"] = [1, 1]
    receipt.write(build_file, cohort | {"format": "writer-synth-v4-clean-v1", "v3_copy_closure_sha256": writer["sha256"],
                                       "audit": audit})
    digest = receipt.file_digest(build_file)
    receipt.write(manifest_file, cohort | {"format": "c3-synth-store-manifest-v1", "writer_v3_copy_proof": writer,
                                         "audit": audit, "build_json": digest | {"relpath": build_file.name},
                                         "store_dir": str(tmp_path), "arrays": arrays,
                                         "input_identity_provenance": cfg["input_identity_provenance"]})
    paths = {"synth_build": build_file, "synth_manifest": manifest_file}
    with pytest.raises(ValueError, match="guarded writer fit|Content differs|array geometry"):
        _store(paths, {"synth_build": digest}, cfg, writer)


def test_paired_reader_follows_synth_admission_through_the_tape(tmp_path):
    def bind(name, data):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        receipt.write(target, data)
        return receipt.file_digest(target)

    prompt = bind("prompts.json", {})
    admission = tmp_path / "admission.json"
    admitted = bind(admission.name, {"cohort": "pinned"})
    run = bind("parts/run.json", {"inputs": {"synth_admission": admitted}})
    released = {"sha256": "a" * 64, "bytes": 1}
    tape = dict.fromkeys(c3_neural_synth.TAPE_FIELDS, None) | {"format": c3_neural_writer.FORMAT, "attempts": 330_800}
    draws = bind("tape/draws.json", {"inputs": {"decode": run, "prompts": prompt, "release": released}, "config": tape})
    portfolio = {"sha256": "b" * 64, "bytes": 1}
    writer = bind("writer/ledger.json", {"inputs": {"draws": draws, "prompts": prompt, "portfolio": portfolio}})
    geometry = bind("geometry/geometry.json", {})
    cfg = {"format": c3_neural_score.FORMAT}
    native = bind("native/native.json", {"inputs": {"geometry": geometry}, "config": cfg})
    dest = tmp_path / "read"
    dest.mkdir()
    pl.DataFrame({"qid": [1]}).write_parquet(dest / "per-query.parquet")
    pl.DataFrame({"qid": [1], "lane": ["fitted"], "outside_direct": [True]}).write_parquet(dest / "raw-writer-hits.parquet")
    bind("read/read.json", {"inputs": {"native": native, "geometry": geometry, "writer": writer, "portfolio": portfolio},
                            "config": cfg, "outputs": {p.name: receipt.file_digest(p) for p in dest.iterdir()}})
    args = (tmp_path, tmp_path, tmp_path / "prompts.json", released, admission)
    assert c3_neural_synth._open(*args)[-1].height == 1
    bind(admission.name, {"cohort": "replaced"})
    with pytest.raises(ValueError, match="different CPU ancestry admission"):
        c3_neural_synth._open(*args)


def test_v4_context_projection_preserves_the_measured_fields(tmp_path):
    files = {"prompts": tmp_path / "prompts.json", "release": tmp_path / "release.json",
             "admission": tmp_path / "admission.json"}
    for path in files.values():
        receipt.write(path, {})
    frozen = np.arange(8, dtype=np.float32).reshape(1, 2, 4)
    payload = tmp_path / "c_feat.npy"
    feature = np.pad(frozen, ((0, 0), (0, 0), (0, 2)))
    feature[0, 0, 4] = .25
    stamp = tmp_path / "features.json"

    def seal():
        np.save(payload, feature)
        receipt.write(stamp, {"config": {"format": c3_neural_context_v2.FORMAT},
                              "inputs": {key: receipt.file_digest(path) for key, path in files.items()},
                              "outputs": {payload.name: receipt.file_digest(payload)}})

    prompt = {"c_feat": frozen, "p_w": np.ones((1, 4), np.float32)}
    args = (tmp_path, files["release"], files["admission"], stamp)
    seal()
    c3_neural_context_v2.project(prompt, *args)
    np.testing.assert_array_equal(prompt["c_feat"], feature)
    prompt["c_feat"] = frozen
    feature[0, 0, 3] = -1.
    seal()
    with pytest.raises(ValueError, match="changed frozen measured evidence"):
        c3_neural_context_v2.project(prompt, *args)
