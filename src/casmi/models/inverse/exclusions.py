"""Negative-exclusion manifests for decoy tables (`casmi.inverse.provenance.negative_exclusion_masks`).

A held-out structure (`train_excluded_mols`: validation and C2/C3 query structures) must never be trained as a
wrong answer. MoleculeData masks decoy rows whose stored key equals a held-out structure's stored key; stored keys
can be stale or computed under another canonicalisation, so the audited manifest adds an exact mask per table: a
row is excluded when the metric key of its SMILES, computed now (`casmi.eval.candidates.metric_keys`), is the
metric key of a held-out structure's SMILES. Only rows whose heavy-atom composition (formula without H or charge)
is a held-out structure's can share its key, so only those are keyed.

`extend` writes a manifest that keeps every source of a base manifest as it is (same tables, same masks, same
corrected splits) and adds new tables audited the same way, e.g. the mined and generated decoy tables the
same-formula list objective samples (`casmi.inverse.train`).

    uv run python -m casmi.inverse.exclusions \
        --base data/tmp/inverse_architecture_packed_v1/audit/negative_identity_audit.json \
        --table mined=data/decoys/mined.parquet --table generated=data/decoys/generated_far.parquet \
        --out data/tmp/inv_sameformula_20261108/exclusions
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import parse_formula
from casmi.eval.candidates import metric_keys
from casmi.inverse.provenance import file_digest

ROOT = Path(__file__).resolve().parents[4]


def heavy_composition(formula: str | None) -> tuple[tuple[str, int], ...] | None:
    """Elements other than H with their counts; None for an unparseable formula (always keyed)."""
    try:
        return tuple(sorted((element, count) for element, count in parse_formula(formula).items()
                            if element != "H" and count))
    except (TypeError, ValueError):
        return None


def entry(path: Path, root: Path = ROOT) -> dict[str, str]:
    return {"path": str(path.resolve().relative_to(root.resolve())), "sha256": file_digest(path)}


def held_out_keys(held_out: np.ndarray, structures: Path, workers: int) -> tuple[set[str], set[str], set]:
    """Metric keys (fresh, of their SMILES), stored keys and heavy compositions of the held-out structures."""
    corpus = pl.read_parquet(structures, columns=["mol_id", "smiles", "key", "formula"])
    held = corpus.filter(pl.col("mol_id").is_in(np.asarray(held_out).tolist()))
    keys = metric_keys(held["smiles"].unique().to_list(), workers)
    fresh = set(held.join(keys.rename({"key": "metric_key"}), on="smiles", how="left")["metric_key"].drop_nulls())
    return fresh, set(held["key"].drop_nulls()), {heavy_composition(f) for f in held["formula"].to_list()}


def audit_table(path: Path, keys: set[str], stored: set[str], compositions: set, workers: int) -> tuple[np.ndarray, dict]:
    """The exclusion mask of a decoy table (rows: those of the table) and its audit counts."""
    frame = pl.read_parquet(path, columns=["smiles", "formula", "key"]).with_row_index("row")
    formulas = frame["formula"].unique().to_list()
    possible = {f for f in formulas if (c := heavy_composition(f)) is None or c in compositions}
    candidates = frame.filter(pl.col("formula").is_in(sorted(possible)))
    fresh = metric_keys(candidates["smiles"].unique().to_list(), workers).rename({"key": "metric_key"})
    checked = candidates.join(fresh, on="smiles", how="left", validate="m:1")
    excluded = checked.filter(pl.col("metric_key").is_in(sorted(keys)))
    mask = np.zeros(frame.height, bool)
    mask[excluded["row"].to_numpy()] = True
    return mask, {"rows": frame.height, "freshly_keyed_prefilter_rows": checked.height,
                  "heldout_equivalent_rows": excluded.height,
                  "allowed_by_historical_key_exclusion": excluded.filter(~pl.col("key").is_in(sorted(stored))).height}


def extend(base: Path, tables: dict[str, Path], out: Path, workers: int, root: Path = ROOT) -> dict:
    """Manifest `out`/negative_identity_audit.json: the base manifest's corrected splits and sources, plus each of
    `tables` (name -> decoy table) with its fresh exclusion mask under `out`/masks."""
    manifest = json.loads((root / base).read_text()) if not base.is_absolute() else json.loads(base.read_text())
    clash = set(tables) & set(manifest["sources"])
    if clash:
        raise ValueError(f"tables already in the base manifest: {sorted(clash)}")
    held_out = np.load(root / manifest["corrected_splits"]["train_excluded_mols.npy"]["path"])
    keys, stored, compositions = held_out_keys(held_out, root / "data/corpus/structures.parquet", workers)
    if len(keys) != manifest["heldout_metric_keys"]:
        raise ValueError(f"{len(keys)} held-out metric keys, the base audit has {manifest['heldout_metric_keys']}")
    (out / "masks").mkdir(parents=True, exist_ok=True)
    result = dict(manifest)
    result["sources"] = dict(manifest["sources"])
    result["extends"] = entry(root / base if not base.is_absolute() else base, root)
    for name, table in tables.items():
        path = table if table.is_absolute() else root / table
        mask, record = audit_table(path, keys, stored, compositions, workers)
        np.save(out / "masks" / f"{name}.npy", mask)
        result["sources"][name] = record | {"table": entry(path, root),
                                            "corrected_exclusion_mask": entry(out / "masks" / f"{name}.npy", root)}
        print(f"negative identity audit {name}: {record}", flush=True)
    target = out / "negative_identity_audit.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--table", action="append", default=[], help="name=path of a decoy table to add")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)
    tables = dict(item.split("=", 1) for item in args.table)
    extend(args.base, {k: Path(v) for k, v in tables.items()}, args.out if args.out.is_absolute() else ROOT / args.out,
           args.workers)


if __name__ == "__main__":
    main()
