"""Price and recover exact listed drawings in the shared fragment cache."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.e2s.fragment_overflow import bind_overflow, compute, overflow_cache
from casmi.molstore import mol_cache
from casmi.receipt import file_digest
from casmi.structure.graph import graph_cache

EVAL = Path("data/eval_lists/v1")


def inventory(roster_path, out):
    pairs = pl.read_parquet(roster_path, columns=["qid", "drawing_id", "source", "is_true", "truth_formula", "fragment_status"])
    pairs = pairs.filter(pl.col("source") == "listed", pl.col("truth_formula"), pl.col("fragment_status").is_in([-1, 1]))
    query = pl.read_parquet(EVAL / "queries.parquet", columns=["qid", "pool", "cls", "judge_weight"])
    pairs = pairs.join(query, on="qid", validate="m:1")
    drawings = (pl.scan_parquet(EVAL / "structures.parquet").select("drawing_id", "sid", "smiles")
                .join(pairs.select("drawing_id").unique().lazy(), on="drawing_id", how="semi").collect())
    if drawings.height != pairs["drawing_id"].n_unique() or drawings["sid"].null_count():
        raise ValueError("Listed fragment recovery requires exact registered graph drawings")
    base = mol_cache()
    rows = base.found(drawings["smiles"])
    bnd = drawings.join(rows, on="smiles", how="left", validate="m:1")
    row = bnd["row"].fill_null(-1).to_numpy()
    status = np.full(len(row), -1, np.int8)
    known = row >= 0
    status[known] = base.columns()["status"][row[known]]
    graph = graph_cache().columns()
    sid = bnd["sid"].to_numpy()
    atom, bond = graph["atom_off"], graph["bond_off"]
    bnd = bnd.with_columns(
        state=pl.Series(status), atoms=pl.Series(atom[sid + 1] - atom[sid]),
        bonds=pl.Series(bond[sid + 1] - bond[sid]), graph_status=pl.Series(graph["status"][sid]))
    pairs = pairs.join(bnd.select("drawing_id", "state"), on="drawing_id", validate="m:1")
    blocked = bnd.filter(pl.col("state").is_in([-1, 1]))
    if blocked.group_by("smiles").agg(pl.col("sid").n_unique().alias("sids")).filter(pl.col("sids") != 1).height:
        raise ValueError("An exact spelling has inconsistent graph witnesses")
    unique = blocked.sort("sid").unique("smiles", keep="first", maintain_order=True)
    unique.write_parquet(out / "drawings.parquet")
    pairs.filter("is_true").sort("qid").write_parquet(out / "truth_rows.parquet")
    economics = []
    for (mode,), group in unique.group_by("state"):
        b = group["bonds"].to_numpy()
        triples = b * (b - 1) * (b - 2) // 6
        economics.append({"state": mode, "drawings": group.height, "bad_graphs": int((group["graph_status"] != 0).sum()),
                          "bonds_p50_p90_p99_max": np.quantile(b, [.5, .9, .99, 1]).tolist(),
                          "bond_triples": int(triples.sum())})
    return {
        "cache": base.root.name, "generation": base.generation(), "drawings": economics,
        "pairs_by_status": pairs.group_by("state").len().sort("state").to_dicts(),
        "truths": pairs.filter("is_true").group_by("state", "pool", "cls").agg(
            rows=pl.len(), queries=pl.col("qid").n_unique(), judge_weight=pl.col("judge_weight").sum()
        ).sort("state", "pool", "cls").to_dicts(),
        "inputs": {str(p): file_digest(p) for p in (roster_path, EVAL / "structures.parquet", EVAL / "queries.parquet")},
    }


def append(out, workers):
    drawings = pl.read_parquet(out / "drawings.parquet").filter(pl.col("state") == -1, pl.col("graph_status") == 0)
    cache = mol_cache()
    reference = json.loads((out / "inventory.json").read_text())
    if (reference["cache"], reference["generation"]) != (cache.root.name, cache.generation()):
        raise ValueError("Recovery inventory was built for a different fragment generation")
    if not (cache.graphs.root / "database.json").exists():
        raise ValueError("The standard append requires the registered drawn-graph store")
    before = len(cache)
    row = cache.rows(drawings["smiles"], workers=workers, chunk=32, commit_rows=4096)
    status = cache.columns()["status"][row]
    draws = drawings.select("sid", "smiles").with_columns(row=pl.Series(row), state=pl.Series(status))
    draws.write_parquet(out / "appended.parquet")
    return {"cache": cache.root.name, "generation": cache.generation(), "before": before, "after": len(cache),
            "resolved": draws.group_by("state").len().to_dicts()}


def upgrades(out, workers, profile):
    b = pl.read_parquet(out / "drawings.parquet").filter(pl.col("state") == 1).select("sid", "smiles", "row", "bonds")
    a = pl.read_parquet(out / "appended.parquet").filter(pl.col("state") == 1).drop("state")
    appended = a.join(pl.read_parquet(out / "drawings.parquet", columns=["sid", "bonds"]),
                      on="sid", how="left", validate="1:1")
    rows = pl.concat([b, appended.select(b.columns)], how="vertical_relaxed").unique("row").sort("bonds", "sid")
    base = mol_cache()
    reference = json.loads((out / "inventory.json").read_text())
    if reference["cache"] != base.root.name:
        raise ValueError("Recovery inventory was built for a different fragment layout")
    bind_overflow(base, reference["generation"])
    overflow = overflow_cache(base)
    if profile:
        truth = (pl.scan_parquet(EVAL / "structures.parquet").select("drawing_id", "sid")
                 .join(pl.read_parquet(out / "truth_rows.parquet").select("drawing_id").unique().lazy(),
                       on="drawing_id", how="semi").collect()["sid"])
        take = np.linspace(0, len(rows) - 1, min(profile, len(rows)), dtype=np.int64)
        rows = pl.concat([rows[take], rows.filter(pl.col("sid").is_in(truth.implode()))]).unique("row").sort("bonds", "sid")
    rows = rows.join(overflow.found(rows["smiles"]).select("smiles"), on="smiles", how="anti")
    n = len(overflow)
    if rows.is_empty():
        return {"before": n, "after": n, "requested": 0}
    sids, base_rows = rows["sid"].to_numpy(), rows["row"].to_numpy()
    chunk = 4
    stats = usage.Workers()
    with tempfile.NamedTemporaryFile(dir=out, prefix="recovery-workers-", suffix=".jsonl") as capture:
        log = Path(capture.name)
        tasks = [(base_rows[i:i + chunk], sids[i:i + chunk], log) for i in range(0, len(rows), chunk)]
        indices = overflow.extend(rows["smiles"].to_list(), compute, tasks, chunk, workers=workers, commit_rows=1024)
        for line in log.read_text().splitlines():
            stats.add(json.loads(line))
    columns = overflow.columns()
    sizes = np.diff(columns["frag_off"])[indices]
    rows = rows.with_columns(overflow_row=pl.Series(indices), three_cut=pl.Series(sizes))
    rows.write_parquet(out / ("profile.parquet" if profile else "upgrade.parquet"))
    bonds = rows["bonds"].to_numpy()
    return {"before": n, "after": len(overflow), "requested": len(rows), "third_cut_records": int(sizes.sum()),
            "bond_triples": int((bonds * (bonds - 1) * (bonds - 2) // 6).sum()),
            "fragments_p50_p90_p99_max": np.quantile(sizes, [.5, .9, .99, 1]).tolist(),
            "workers": stats.report()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "append", "profile", "upgrade"))
    parser.add_argument("roster", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("workers must be 1–8")
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        if args.action == "inventory":
            result = inventory(args.roster, args.out)
        elif args.action == "append":
            result = append(args.out, args.workers)
        else:
            result = upgrades(args.out, args.workers, 128 if args.action == "profile" else 0)
    result.update(scope=scope.report(), main=usage.process())
    (args.out / f"{args.action}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
