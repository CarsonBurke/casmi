from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.editsearch import c3_evolve_inputs as inputs
from scripts.editsearch.c3_inputs import SEED_FIELDS

HELD = "AAAAAAAAAAAAAA"
FREE = "BBBBBBBBBBBBBB"
OTHER = "CCCCCCCCCCCCCC"


def _bound(path: Path) -> dict:
    return {"path": str(path), **receipt.file_digest(path)}


@pytest.fixture
def sealed_inputs(tmp_path, monkeypatch):
    root = tmp_path / "sealed"
    root.mkdir()
    queries = pl.DataFrame({
        "panel": ["clean_z", "clean_z", "np500"],
        "qid": [10, 22450, 10],
        "pool": ["z_np", "z_other", "np500"],
        "formula": ["CH4", "C2H6", "CH4"],
        "spectra": [[5], [7], [8]],
    })
    seeds = pl.DataFrame([
        (10, "clean_z", "writer", 1, "C", HELD, "CH4", -1.0, False, None, None, None),
        (10, "clean_z", "writer_guided", 1, "C", OTHER, "CH4", -1.0, True, None, None, None),
        (10, "np500", "db", 1, "C", FREE, "CH4", 1.0, True, None, None, None),
        (22450, "clean_z", "analog_delta", 1, "C", FREE, "CH4", 0.6, True, 4, 3, 7),
    ], schema=SEED_FIELDS, orient="row")
    queries.write_parquet(root / "queries.parquet")
    seeds.write_parquet(root / "seeds.parquet")
    pl.DataFrame({"mkey": [HELD]}).write_parquet(root / "guard_keys.parquet")
    np.save(root / "guard_rows.npy", np.array([6], dtype=np.int64))
    receipt.write(root / "panels.json", {"outputs": {
        name: _bound(root / name) for name in ("queries.parquet", "guard_keys.parquet", "guard_rows.npy")
    }})
    for stage in ("analogs", "db", "writer"):
        receipt.write(root / f"{stage}.json", {})
    receipt.write(root / "manifest.json", {
        "inputs": {str(path): receipt.file_digest(path) for path in sorted(root.glob("*.json"))},
        "outputs": {name: _bound(root / name) for name in ("queries.parquet", "seeds.parquet")},
    })
    monkeypatch.setattr(inputs, "SIZES", {"z_np": 1, "z_other": 1, "np500": 1})
    return root, queries, seeds


def test_sealed_c3_issuance_and_parent_eligibility(sealed_inputs):
    root, queries, seeds = sealed_inputs
    pools = inputs.load_seed_pools(root)
    assert pools.queries.equals(queries)
    assert pools.seeds.equals(seeds)
    assert pools.anchor["source"].to_list() == ["writer", "db"]
    assert HELD in pools.anchor["mkey"]
    assert HELD not in pools.parents["mkey"]
    assert pools.parents["source"].to_list() == ["writer_guided", "db", "analog_delta"]
    assert pools.audit["query_counts"] == {"z_np": 1, "z_other": 1, "np500": 1}
    assert isinstance(pools.guard_rows, np.memmap) and not pools.guard_rows.flags.writeable


@pytest.mark.parametrize("name", ["panels.json", "guard_rows.npy", "seeds.parquet"])
def test_changed_seed_binding_is_rejected(sealed_inputs, name):
    root, _, _ = sealed_inputs
    with (root / name).open("ab") as target:
        target.write(b"changed")
    with pytest.raises(ValueError, match="does not bind"):
        inputs.load_seed_pools(root)


@pytest.mark.parametrize(("expression", "match"), [
    (pl.lit(True).alias("seed_ok"), "metric-key embargo"),
    (pl.when(pl.col("source") == "analog_delta").then(6).otherwise(pl.col("lib_row")).alias("lib_row"),
     "physical acquisition embargo"),
    (pl.when(pl.col("source") == "analog_delta").then(8).otherwise(pl.col("query_row")).alias("query_row"),
     "physical acquisition embargo"),
    (pl.when(pl.col("source") == "analog_delta").then(pl.lit("C2H6")).otherwise(pl.col("formula")).alias("formula"),
     "source lane"),
])
def test_seed_contract_applies_embargo_before_parent_selection(sealed_inputs, expression, match):
    root, queries, seeds = sealed_inputs
    pools = inputs.load_seed_pools(root)
    with pytest.raises(ValueError, match=match):
        inputs._validate_pools(queries, seeds.with_columns(expression), pools.guard_keys, pools.guard_rows)


def test_conditioned_archive_audit_checks_physical_donor_rows(sealed_inputs, tmp_path):
    root, _, _ = sealed_inputs
    pools = inputs.load_seed_pools(root)
    run = tmp_path / "tmp/writer_analog_20261124"
    store = run / "analog_store"
    pack = tmp_path / "tmp/writer_lossless_20261123/wpack2_p128"
    pack.mkdir(parents=True)
    (store / "eval_analogs").mkdir(parents=True)
    archive = run / "stage2_c3/analog_mixed/clean_z_w0p00.npz"
    archive.parent.mkdir(parents=True)
    archive.touch()
    pl.DataFrame({"key": [FREE, OTHER, HELD]}).write_parquet(pack / "molecules.parquet")
    pl.DataFrame({"mol": [0, 1, 2], "spec_id": [6, 5, 8]}).write_parquet(pack / "spectra.parquet")
    np.save(pack / "s_mol.npy", [0, 1, 2])
    np.save(pack / "s_role.npy", [1, 1, 1])
    np.save(store / "clean_lib.npy", [True, True, False])
    np.save(store / "m_canon_len.npy", [20, 129, 6])
    np.save(store / "train_nb.npy", [[-1], [0], [-1]])
    pl.DataFrame({"qid": [10, 22450], "nb_mol": [[1, 0], [1]]}).write_parquet(store / "eval_analogs/clean_z.parquet")
    pl.DataFrame({"qid": [10], "nb_mol": [[1, 2]]}).write_parquet(store / "eval_analogs/np500.parquet")
    audit = inputs.audit_writer_analog(tmp_path, pools)
    assert audit["admitted"] is False
    assert audit["donor_reference_keys_held"] == 0
    assert audit["donor_reference_scans_held"] == 1
    assert audit["panels"]["clean_z"]["queries_with_forbidden_donor"] == [10]
    assert audit["panels"]["np500"]["queries_with_forbidden_donor"] == [10]
    assert audit["pack_train_lists_with_forbidden_donor"] == 1
    assert audit["panels"]["clean_z"]["archives"]["mixed"]["present"] is True
    assert audit["panels"]["np500"]["archives"]["mixed"]["present"] is False
