import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.inverse.exclusions import heavy_composition
from casmi.inverse.provenance import negative_masks_and_selection
from scripts.bench.key_fill import _db, cache_root
from scripts.bench.refit_inverse import (
    check_prepared,
    negative_masks,
    normalized_formula,
    record,
    scaffold_veto,
    split_arrays,
)


def test_protected_spectra_and_owners_leave_fit_and_selection():
    arrays = split_arrays(
        legacy_owners=np.array([0]),
        legacy_scans=np.array([0]),
        val=np.array([6, 4, 0, 2]),
        owners=np.array([1]),
        scans=np.array([False, False, False, False, True, False, False]),
        owner_at=np.array([0, 0, 1, 1, 2, 2, 3]),
    )
    np.testing.assert_array_equal(arrays["train_excluded_mols.npy"], [0, 1])
    np.testing.assert_array_equal(arrays["train_excluded_spectra.npy"], [0, 2, 3, 4])
    np.testing.assert_array_equal(arrays["val_spectra.npy"], [6, 0])


def test_identity_and_confirmation_formula_masks_share_physical_row_space(tmp_path: Path):
    data = tmp_path / "data"
    decoys = data / "decoys"
    decoys.mkdir(parents=True)
    cache = cache_root(data)
    cache.mkdir(parents=True)
    pl.DataFrame(
        {"smiles": ["C(C)O", "COC", "CCC", "CCCO"], "key": ["held", "rival", "old", None]}
    ).write_parquet(cache / "existing.parquet")
    frame = pl.DataFrame({
        "formula": ["C2H6O", "C2H6O", "C3H8", "C3H8O", "CH4"],
        "key": ["stale", "unheld", "old", "unkeyed", "confirmation-formula-only"],
        "smiles": ["C(C)O", "COC", "CCC", "CCCO", "C"],
    })
    base = {"sources": {}}
    for name in ("decoys", "foreign", "hard"):
        table = decoys / f"{name}.parquet"
        frame.write_parquet(table)
        old = decoys / f"{name}-old.npy"
        np.save(old, np.array([False, False, True, False, False]))
        base["sources"][name] = {"rows": len(frame), "table": record(table),
                                  "corrected_exclusion_mask": record(old)}
    out = tmp_path / "prepared"
    out.mkdir()
    result = negative_masks(
        data, out, out, base, pl.Series("key", ["held"]),
        {heavy_composition(f) for f in ("C2H6O", "C3H8O", "CH4")},
        {normalized_formula("CH4")}, 0,
    )
    assert result["distinct_literals"] == 3
    assert result["initial_missing_literals"] == 0
    np.testing.assert_array_equal(np.load(out / "decoys-train.npy"), [True, False, True, False, True])
    np.testing.assert_array_equal(np.load(out / "decoys-selection.npy"), [True, False, False, False, True])
    assert sorted(cache.glob("*.parquet")) == [cache / "existing.parquet"]

    overlay = tmp_path / "overlay"
    overlay.mkdir()
    negative_masks(data, overlay, overlay, base, pl.Series("key", ["rival"]), {heavy_composition("C2H6O")}, set(), 0,
                   prior=result)
    np.testing.assert_array_equal(np.load(overlay / "decoys-train.npy"), [True, True, True, False, True])
    np.testing.assert_array_equal(np.load(overlay / "decoys-selection.npy"), [True, True, False, False, True])


def test_prior_preparation_cannot_admit_a_new_fit(tmp_path: Path):
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {}, "data": str(tmp_path), "protected": {}}))
    with pytest.raises(ValueError, match="whole-source veto"):
        check_prepared(tmp_path, require_whole_source=True)


def test_staged_native_batch_checks_shape_and_restores_bytes(tmp_path: Path):
    import pyarrow as pa

    from casmi.inverse.data import InverseShape
    from casmi.inverse.provenance import file_stat
    from casmi.inverse.train import InverseTrainConfig, StagedContrastiveInputs, staged_batch_recipe

    cfg = InverseTrainConfig(batch_mols=2, decoys=0)
    shape = InverseShape(spectra=2, rows=2, row_len=4, peaks=2, mols=3, entries=16, ce_values=1)
    nbytes = shape.layout()[1]
    payload = np.random.default_rng(0).integers(0, 256, nbytes, dtype=np.uint8)
    packed = tmp_path / "00000003.lz4"
    packed.write_bytes(pa.compress(payload, codec="lz4", asbytes=True))
    report = {"format": 1, "codec": "lz4", "shape": shape.record(), "batch_bytes": nbytes, "binding": {},
              "recipe": staged_batch_recipe(cfg), "steps_per_epoch": 6, "start_step": 3, "stop_step": 4,
              "outputs": {packed.name: {"stat": file_stat(packed)}}}
    index = tmp_path / "manifest.json"
    index.write_text(json.dumps(report))
    source = StagedContrastiveInputs(tmp_path, cfg, shape, {}, 6)
    np.testing.assert_array_equal(source.read(3).numpy(), payload)
    item, = source.batches(3, 4, workers=2)
    assert item["index"] == 3
    np.testing.assert_array_equal(item["buf"].numpy(), payload)
    with pytest.raises(ValueError, match="missing for update"):
        source.read(4)
    packed.write_bytes(b"changed")
    with pytest.raises(ValueError, match="staged input changed"):
        source.read(3)
    with pytest.raises(ValueError, match="different training recipe, split or shape"):
        StagedContrastiveInputs(tmp_path, cfg, shape, {"other": True}, 6)


def test_staged_native_batch_reads_appended_part_in_epoch_order(tmp_path: Path):
    import pyarrow as pa

    from casmi.inverse.data import InverseShape
    from casmi.inverse.provenance import file_stat
    from casmi.inverse.train import InverseTrainConfig, StagedContrastiveInputs, staged_batch_recipe

    cfg = InverseTrainConfig(batch_mols=2, decoys=0)
    shape = InverseShape(spectra=2, rows=2, row_len=4, peaks=2, mols=3, entries=16, ce_values=1)
    nbytes = shape.layout()[1]
    index = tmp_path / "manifest.json"
    manifest = {"format": 1, "codec": "lz4", "shape": shape.record(), "batch_bytes": nbytes, "binding": {},
                "recipe": staged_batch_recipe(cfg), "steps_per_epoch": 6, "start_step": 5, "stop_step": 5,
                "target_stop_step": 7, "outputs": {}}
    for step in (5, 6):
        block = tmp_path / f"part-{step}"
        block.mkdir()
        frame = block / f"{step:08d}.lz4"
        frame.write_bytes(pa.compress(bytes([step]) * nbytes, codec="lz4", asbytes=True))
        manifest["outputs"][frame.name] = {"path": str(frame.relative_to(tmp_path)), "stat": file_stat(frame)}
        manifest["stop_step"] = step + 1
        index.write_text(json.dumps(manifest))
        if step == 5:
            prefix = StagedContrastiveInputs(tmp_path, cfg, shape, {}, 6)

    extended = StagedContrastiveInputs(tmp_path, cfg, shape, {}, 6)
    assert prefix.stop == 6
    assert prefix.files["00000005.lz4"] == extended.files["00000005.lz4"]
    assert extended.target == 7
    items = list(extended.batches(5, 7, workers=2))
    assert [item["index"] for item in items] == [5, 0]
    assert [item["buf"].numpy().tobytes() for item in items] == [bytes([step]) * nbytes for step in (5, 6)]


def test_staged_lease_binds_actual_append_only_prefixes(tmp_path: Path):
    from casmi import receipt
    from scripts.bench.refit_inverse_run import staged_lease_inputs

    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    manifest = {"format": 1, "start_step": 6, "target_stop_step": 10, "prepared": {"sha256": "base"},
                "outputs": {}, "chunks": []}
    prefixes = []
    for step in range(7, 11):
        manifest["outputs"][f"{step - 1:08d}.lz4"] = {"sha256": str(step)}
        manifest["chunks"].append({"stop_step": step})
        path = snapshots / f"{step:08d}.json"
        receipt.write(path, manifest | {"stop_step": step})
        prefixes.append({"stop_step": step, "sha256": receipt.file_digest(path)["sha256"]})

    log = (f"staged inverse inputs [6, 8) {prefixes[1]['sha256']}\n"
           f"extended staged inverse inputs to 9 {prefixes[2]['sha256']}\n")
    result = staged_lease_inputs(tmp_path, prefixes[0], log, start=6, stop=9)
    assert result["trainer_prefixes"] == prefixes[1:3]
    with pytest.raises(ValueError, match="do not cover"):
        staged_lease_inputs(tmp_path, prefixes[0], log, start=6, stop=10)

    path = snapshots / "00000009.json"
    changed = json.loads(path.read_text())
    changed["outputs"]["00000006.lz4"]["sha256"] = "changed"
    original_digest = receipt.file_digest(path)["sha256"]
    receipt.write(path, changed)
    digest = receipt.file_digest(path)["sha256"]
    with pytest.raises(ValueError, match="snapshot changed"):
        staged_lease_inputs(tmp_path, prefixes[0], log, start=6, stop=9)
    with pytest.raises(ValueError, match="prefix changed"):
        staged_lease_inputs(tmp_path, prefixes[0], log.replace(original_digest, digest), start=6, stop=9)


def test_selection_mask_is_signed_separately(tmp_path: Path):
    owners, table = tmp_path / "owners.npy", tmp_path / "decoy.parquet"
    train, select = tmp_path / "train.npy", tmp_path / "select.npy"
    table.write_bytes(b"table")
    np.save(owners, np.array([4]))
    np.save(train, np.array([True, True, False]))
    np.save(select, np.array([False, True, False]))
    manifest = tmp_path / "negative-identity.json"
    manifest.write_text(json.dumps({
        "corrected_splits": {"train_excluded_mols.npy": record(owners)},
        "sources": {"decoys": {"rows": 3, "table": record(table),
                               "corrected_exclusion_mask": record(train),
                               "selection_exclusion_mask": record(select)}},
    }))
    masks, validation = negative_masks_and_selection(tmp_path, manifest, np.array([4]), {"decoys": 3})
    np.testing.assert_array_equal(masks["decoys"], [True, True, False])
    np.testing.assert_array_equal(validation["decoys"], [False, True, False])
    np.save(select, np.zeros(3, bool))
    with pytest.raises(ValueError, match="selection_exclusion_mask"):
        negative_masks_and_selection(tmp_path, manifest, np.array([4]), {"decoys": 3})


def test_scaffold_veto_reads_measured_and_cached_literals_before_training(tmp_path: Path):
    core = "c1ccc2ccccc2c1"
    held = core + "C"
    unresolved = core + "O"
    measured = core + "N"
    cache = tmp_path / "cache"
    part = cache / "murcko_stereo_free_v1/existing.parquet"
    part.parent.mkdir(parents=True)
    pl.DataFrame({"smiles": [held, unresolved], "parsed_scaffold": [core, None],
                  "parsed_hill": ["C11H10", "C10H8O"]}).write_parquet(part)
    guard = SimpleNamespace(measured=pl.DataFrame({"smiles": [measured], "scaffold": [core]}),
                            core_held=pl.Series("scaffold", [core]), cache=cache)
    with _db(tmp_path / "work.duckdb", tmp_path / "spill") as con:
        for name in ("decoys", "foreign", "hard"):
            con.execute(f"CREATE TABLE source_{name} AS SELECT unnest(?) AS smiles",
                        [[held, unresolved, measured, "C1CCCCC1"]])
        outcome = scaffold_veto(con, tmp_path, guard, 0)
        assert outcome["unmeasured_multicycle_literals"] == 2
        assert outcome["unmeasured_core_matches"] == 1
        assert outcome["unresolved_veto_literals"] == 1
        assert {row[0] for row in con.execute("SELECT smiles FROM scaffold_veto").fetchall()} == {
            held, unresolved, measured,
        }
