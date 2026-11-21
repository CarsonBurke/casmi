"""Clean refit inverse scores for the np-ex C1 and C3 queries (joint line: realistic neighbour messages).

bench scored np C2 under strict HELD_EXCLUDE with the whole-source-v2 refit (`matched-inverse/census.py`,
`score_e180.py`). The joint model's messages come from the C2 queries' neighbours, most of them C1 or C3, so they
need the same scores: the same roster rule (eval_v2g pool rows of the truth formula that the incumbent scored), the
same checkpoint, recipe and scorer (bench's `refit_inverse_scores`, one mlq job per part).

Run from the bench worktree's root (it owns `scripts.bench`):
    PYTHONPATH=src:. python <joint>/scripts/joint/neighbour_scores.py --out data/tmp/joint_20261121/refit
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.queries import read_queries
from scripts.bench.refit_evidence_run import read_part, scoped, stage

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
MATCHED = DATA / "tmp/bench_20261120/refit/whole-source-v2/matched-inverse"
FIT = MATCHED.parent / "inverse-prepared-selection-ema"
CHECKPOINT = DATA.parent / "runs/inverse/guarded-w1-whole-source-v2/best.pt"
SCOPE = DATA / "tmp/omnifull_20261120/npspec/catalogue_scope.parquet"
POOL = DATA / "eval_v2g/pool.parquet"
SUPPORT = DATA / "eval_v2g/scores/inv_v3_frag.parquet"


def census(out: Path) -> dict:
    cells = (pl.read_parquet(SCOPE, columns=["qid", "pool", "cls", "lab", "n_all", "n_cat", "truth_cat"])
             .filter(pl.col("lab") & pl.col("cls").is_in(["C1", "C3"]) & (pl.col("pool") == "np")))
    bags = read_queries(DATA / "splits/queries.parquet").join(cells, on=["qid", "pool", "cls"], validate="1:1")
    assert len(bags) == len(cells)
    selected = pl.col("qid").is_in(cells["qid"].implode())
    truth_formula = (pl.scan_parquet(POOL).filter(selected & pl.col("is_true"))
                     .group_by("qid", maintain_order=True).agg(pl.col("formula").first()).collect(engine="streaming"))
    rows = (pl.scan_parquet(POOL, row_index_name="ordinal").filter(selected)
            .join(truth_formula.lazy(), on=["qid", "formula"], how="semi")
            .select("ordinal", "qid", "ik14", "smiles", "formula", "is_true",
                    pl.any_horizontal("in_pubchem", "in_coconut", "in_lotus", "in_library").alias("cat"))
            .collect(engine="streaming"))
    supported = (pl.scan_parquet(SUPPORT).select("qid", "ik14").filter(selected)
                 .join(rows.select("qid", "ik14").lazy(), on=["qid", "ik14"], how="semi")
                 .unique().collect(engine="streaming"))
    rows = rows.join(supported, on=["qid", "ik14"], how="semi").sort("qid", "ordinal")
    counts = (rows.group_by("qid", "ik14").agg(pl.col("cat", "is_true").any())
              .group_by("qid").agg(pl.len().alias("all"), pl.col("cat").sum().alias("catalogue")))
    check = cells.join(counts, on="qid", how="left", validate="1:1")
    mismatch = check.filter((pl.col("n_all") != pl.col("all")) | (pl.col("n_cat") != pl.col("catalogue")))
    # Strict HELD_EXCLUDE for C3: the molecule is held out of the refit's training. C1 means the truth has library
    # spectra, and 28 of the 40 np C1 molecules keep those in training, as a C1 test query's would; the query's own
    # scans must still be excluded.
    split = FIT / "splits"
    held = np.isin(bags["mol_id"].to_numpy(), np.load(split / "train_excluded_mols.npy"))
    c3 = (bags["cls"] == "C3").to_numpy()
    assert held[c3].all(), f"{(~held[c3]).sum()} np C3 molecules are not held out of the refit"
    scans = bags.select("qid", "spectra").explode("spectra", empty_as_null=False)
    own = scans.with_columns(excluded=pl.Series(np.isin(scans["spectra"].to_numpy(),
                                                        np.load(split / "train_excluded_spectra.npy"))))
    unheld = own.join(bags.filter(~pl.Series(held)).select("qid"), on="qid", how="semi")
    assert unheld["excluded"].all(), "a C1 query's own scan is in the refit's training"
    source = bags.sort("qid")
    rows.write_parquet(out / "roster.parquet")
    source.write_parquet(out / "queries.parquet")
    return {"bags": len(source), "c1_molecules_in_training": int((~held).sum()), "rows": len(rows), "scans": int(source["spectra"].list.len().sum()),
            "pairs": int(rows.group_by("qid").len().join(source, on="qid")
                         .select((pl.col("len") * pl.col("spectra").list.len()).sum()).item()),
            "scope_count_mismatches": mismatch.select("qid", "n_all", "all", "n_cat", "catalogue").to_dicts()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "census.json").exists():
        with usage.Scope(whole=True) as meter:
            summary = census(out)
        receipt.write(out / "census.json", {"cells": summary, "scope": meter.report()})
    print(json.loads((out / "census.json").read_text())["cells"], flush=True)
    (out / "leases").mkdir(exist_ok=True)
    common = ["--data", DATA, "--roster", out / "roster.parquet", "--donors", out / "queries.parquet"]
    plan = out / "plan"
    stage(scoped("scripts.bench.refit_inverse_scores", "plan", *common, "--out", plan, memory_max="3G"), plan)
    for i, part in enumerate(json.loads((plan / "manifest.json").read_text())["parts"]):
        pack = out / f"pack-{i:04d}"
        stage(scoped("scripts.bench.refit_inverse_scores", "pack", *common, "--plan", plan, "--part", i,
                     "--recipe", FIT / "config.json", "--workers", 1, "--out", pack, "--compact-cache-reads",
                     source=FIT / "runtime/src", memory_max="4G"), pack)
        result = read_part(DATA, out, part, i, pack, out / f"score-{i:04d}", CHECKPOINT,
                           label="joint-np-c1c3", prepared_fit=FIT, max_parallel_runs=1, priority=2)
        print(result, flush=True)


if __name__ == "__main__":
    main()
