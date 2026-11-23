"""Metric keys of the list tables' missing drawings, answered by main's skeleton-gated key gate (lists_masks.py run 2).

Reads DIR/missing.parquet (smiles, their table formulas) and DIR/targets.parquet (protected keys, their SMILES and
formulas), both written by `lists_masks.py --emit DIR`. It writes DIR/keys.parquet (smiles, key) in missing's order:
- A drawing that could share a key with a target, by `casmi.chem.keys_sharing` against every target SMILES, gets
  its metric key.
- A drawing whose heavy composition is that of a protected key with no SMILES anywhere is fully keyed
  (`metric_keys`), since the skeleton gate cannot see that key.
- A protected key with neither SMILES nor formula is invisible to this run and to negative_masks' composition
  prefilter alike: no drawing reaches either for it. keys.json names every such key; main's stored-key filter
  (MoleculeData drops rows whose stored key is a held owner's) is then the only guard.
- Every other drawing gets a null key: its key equals no target's.
Check: a seeded sample of the gated-out drawings is fully keyed, and none may hold a protected key.

    list_keys.py DIR [--workers N] [--check N]

Run with main's source (the repository's src) importable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import keys_sharing, metric_keys
from casmi.inverse.exclusions import heavy_composition


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", type=Path)
    p.add_argument("--workers", type=int, default=2, choices=range(1, 9))
    p.add_argument("--check", type=int, default=2000)
    a = p.parse_args()
    d = a.dir
    if (d / "keys.parquet").exists():
        raise FileExistsError(d / "keys.parquet")
    emitted = json.loads((d / "emit.json").read_text())
    for name, signed in emitted["files"].items():
        if receipt.file_digest(d / name) != signed:
            raise ValueError(f"{name} changed since it was emitted")
    missing = pl.read_parquet(d / "missing.parquet")
    targets = pl.read_parquet(d / "targets.parquet")
    protected = set(targets["key"].to_list())
    with usage.Scope(whole=True) as meter:
        smiles = missing["smiles"].to_list()
        target_smiles = targets["smiles"].drop_nulls().unique().sort().to_list()
        keys = keys_sharing(smiles, target_smiles, a.workers)
        gated = int((keys != b"").sum())
        # Protected keys the gate cannot see: no SMILES. Key every drawing of their heavy compositions.
        blind = targets.group_by("key").agg(pl.col("smiles").drop_nulls().len().alias("n"), pl.col("formula"))
        blind = blind.filter(pl.col("n") == 0)
        unformulated = sorted(blind.filter(pl.col("formula").list.drop_nulls().list.len() == 0)["key"].to_list())
        compositions = {heavy_composition(f) for fs in blind["formula"] for f in fs if f is not None}
        blind_formulas = {f for f in missing["formula"].explode(empty_as_null=True).drop_nulls().unique().to_list()
                          if heavy_composition(f) in compositions}
        fallback = (keys == b"") & missing.select(
            pl.col("formula").list.eval(pl.element().is_in(list(blind_formulas))).list.any().fill_null(False)
        ).to_series().to_numpy()
        if fallback.any():
            keys[fallback] = metric_keys([smiles[i] for i in np.flatnonzero(fallback)], a.workers)
        out = np.flatnonzero(keys == b"")
        sample = np.sort(np.random.default_rng(0).choice(out, min(a.check, out.size), replace=False))
        full = metric_keys([smiles[i] for i in sample], a.workers)
        leaks = [smiles[i] for i, k in zip(sample, full, strict=True) if k and k.decode() in protected]
        if leaks:
            raise RuntimeError(f"the skeleton gate missed protected keys: {leaks[:5]}")
    frame = pl.DataFrame({"smiles": smiles,
                          "key": [k.decode() if k else None for k in keys.tolist()]}, schema={"smiles": pl.String,
                                                                                               "key": pl.String})
    frame.write_parquet(d / "keys.parquet")
    record = {"emit": receipt.file_digest(d / "emit.json"), "missing": len(smiles),
              "targets_with_smiles": len(target_smiles), "keyed_by_gate": gated,
              "blind_keys": blind.height, "blind_unformulated": unformulated, "fallback_keyed": int(fallback.sum()),
              "protected_hits": int(frame["key"].is_in(list(protected)).sum()),
              "check": {"sampled_gated_out": int(sample.size), "of": int(out.size), "leaks": 0},
              "builder": receipt.file_digest(Path(__file__)), "keys": receipt.file_digest(d / "keys.parquet"),
              "usage": meter.report()}
    receipt.write(d / "keys.json", record)
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
