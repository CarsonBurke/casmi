"""Count signed formula/ion donor supply without materializing candidate pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.omni import data as odata, train
from scripts.omni_np.assemble import recipe


def census(cfg: train.OConfig, meta_path: Path) -> tuple[dict, list[Path]]:
    fit = train.fit_binding(cfg)
    if fit is None or not cfg.unit_dataset:
        raise ValueError("donor inventory requires a signed fit and separate synthetic source")
    members, _ = train.training_lists(cfg)
    eligible = odata.eligible(members, cfg.unit_members)
    spec_owner = np.repeat(np.arange(len(members.mol_id), dtype=np.int32), np.diff(members.spec_off))
    rows = eligible[spec_owner]
    owner = spec_owner[rows]
    scans = members.spec[rows]
    tier, adduct, minor, _ = odata.coverage_arrays(cfg.unit_coverage)
    meta = pl.read_parquet(meta_path, columns=["mol_id", "adduct_id", "lib", "domain"])
    observed = meta.select(pl.all().gather(pl.Series(scans, dtype=pl.UInt32)))
    if not np.array_equal(observed["mol_id"], members.mol_id[owner]) or not np.array_equal(observed["adduct_id"], adduct[scans]):
        raise ValueError("the donor census addresses a different physical spectrum roster")
    records = observed.drop("adduct_id").with_columns(
        group=pl.Series(members.group[owner]),
        ion=pl.Series(adduct[scans]),
        minor=pl.Series(minor[adduct[scans]]),
        synthetic=pl.Series(members.e180[owner]),
        tier=pl.Series(tier[members.mol_id[owner]]),
    )
    vocab = train.corpus_adducts()
    physical_ions = [i for i, label in enumerate(vocab) if label.startswith("[")]
    records = records.filter(pl.col("ion").is_in(physical_ions))
    public = ~pl.col("synthetic")
    groups = {
        "public_all": public,
        "public_minor": public & pl.col("minor"),
        "public_heavy_minor": public & pl.col("minor") & (pl.col("tier") >= 1),
        "public_heavy_np_minor": public & pl.col("minor") & (pl.col("tier") == 2),
        "synthetic_all": pl.col("synthetic"),
        "synthetic_heavy_minor": pl.col("synthetic") & pl.col("minor") & (pl.col("tier") >= 1),
    }
    scopes = {"ion": ["group", "ion"], "domain": ["group", "ion", "domain"], "library": ["group", "ion", "lib"]}
    support = {}
    for label, predicate in groups.items():
        part = records.filter(predicate)
        info = {}
        for scope, keys in scopes.items():
            by_owner = part.group_by(*keys, "mol_id").len(name="scans")
            info[scope] = {}
            for count in (1, 2, 3):
                owners = by_owner.filter(pl.col("scans") >= count)
                co = owners.group_by(*keys).len(name="owners").filter(pl.col("owners") >= 2)
                paired = owners.join(co.select(keys), on=keys, how="semi")
                info[scope][str(count)] = {
                    "formula_ion_cells": len(co),
                    "groups": co["group"].n_unique(),
                    "owners": paired["mol_id"].n_unique(),
                    "owner_pairs": int(co.select((pl.col("owners").cast(pl.Int64) * (pl.col("owners") - 1) // 2).sum()).item()),
                }
        support[label] = info
    return {"fit": fit, "eligible_owners": int(eligible.sum()), "eligible_scans": len(scans),
            "typed_scans": len(records), "ion_vocab": list(vocab), "support": support}, [
                Path(cfg.sealed_fit), Path(cfg.unit_coverage), meta_path,
            ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipe", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    with usage.Scope() as scope:
        result, sources = census(recipe(args.recipe), Path("data/corpus/spectra_store/meta.parquet"))
        inputs = {str(path): receipt.file_digest(path) for path in [args.recipe, *sources]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(args.out, result | {"inputs": inputs, "usage": scope.report()})
    print(json.dumps(result["support"]["public_heavy_minor"]))


if __name__ == "__main__":
    main()
