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


def test_verify_inputs_refuses_without_the_staged_code_and_names_its_tag(tmp_path: Path, monkeypatch):
    """The staged replay of the signed whole-source fit runs only from tag inverse-staged-replay; here the mode
    refuses before reading anything, and says how to run it there."""
    from scripts.bench import refit_inverse_run

    monkeypatch.setattr("sys.argv", ["refit_inverse_run", "verify-inputs", "--prepared", str(tmp_path / "absent"),
                                     "--out", str(tmp_path / "leases")])
    with pytest.raises(SystemExit) as refused:
        refit_inverse_run.main()
    message = str(refused.value)
    assert refit_inverse_run.STAGED_REPLAY_TAG == "inverse-staged-replay"
    assert "git worktree add .worktrees/inverse-staged-replay inverse-staged-replay" in message
    assert f"verify-inputs --prepared {tmp_path / 'absent'}" in message
    assert not (tmp_path / "leases").exists()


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
