"""Replay the sealed atom-guided formula nominees inside the incumbent K25 slate."""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_formula_reach import FORMAT as BASE_FORMAT
from scripts.editsearch.c3_site_benchmark import C3, DRAW_CAP, POOLS, RANKERS, _late, _output

FORMAT = "c3-formula-site-archive-v1"
BASE = Path("tmp/c3_formula_rank_20261125/structures/nomination.json")
SITE = Path("tmp/c3_site_20261125/slate/proposals.json")
ARMS = ("guard_msg", *RANKERS)
ADD_CAP = 5


def append(incumbent: pl.DataFrame, site: pl.DataFrame) -> pl.DataFrame:
    groups = ["qid", "arm"]
    if (incumbent.select("qid", "mkey").is_duplicated().any()
            or site.select(*groups, "mkey").is_duplicated().any()):
        raise ValueError("archive replay requires distinct exact candidate keys")
    columns = incumbent.columns
    used = incumbent.group_by("qid").agg(occupied=pl.len())
    seen = incumbent.select("qid", "mkey")
    extra = (site.sort(*groups, "rank").join(seen, on=["qid", "mkey"], how="anti", maintain_order="left")
             .group_by(groups, maintain_order=True).head(ADD_CAP)
             .join(used, on="qid", how="left", validate="m:1", maintain_order="left")
             .with_columns(order=pl.col("mkey").cum_count().over(groups) + pl.col("occupied").fill_null(0))
             .filter(pl.col("order") <= DRAW_CAP)
             .with_columns(rank=pl.col("order").cast(incumbent.schema["rank"])).select(columns))
    repeated = [incumbent.with_columns(arm=pl.lit(view)) for view in RANKERS]
    return pl.concat([incumbent, *repeated, extra]).sort(*groups, "rank")


def propose(data: Path, out: Path) -> None:
    c3, base, site = (data / path for path in (C3 / "manifest.json", BASE, SITE))
    base_meta, site_meta = read_json(base), read_json(site)
    same = receipt.file_digest(c3)
    if (base_meta["config"]["format"] != BASE_FORMAT or base_meta["inputs"]["panel"] != same
            or site_meta["inputs"]["c3"] != same or base_meta["config"]["draw_cap"] != DRAW_CAP
            or site_meta["config"]["draw_cap"] != DRAW_CAP):
        raise ValueError("the archived source slates do not share the registered C3 panel and capacity")
    with usage.Scope() as scope:
        queries = pl.read_parquet(_output(site.with_name("queries.parquet"), site_meta)).sort("qid")
        old_queries = pl.read_parquet(_output(base.with_name("queries.parquet"), base_meta),
                                       columns=["qid", "pool"]).sort("qid")
        if (not queries.select("qid", "pool").equals(old_queries) or queries["qid"].is_duplicated().any()
                or dict(queries.group_by("pool").len().iter_rows()) != POOLS):
            raise ValueError("the replay requires the same complete set of clean-z queries")
        old = pl.read_parquet(_output(base.with_name("issued.parquet"), base_meta)).filter(arm="guard_msg")
        plan = (pl.read_parquet(_output(base.with_name("plans.parquet"), base_meta)).filter(arm="guard")
                .select("qid", guard_formula="formula"))
        queries = queries.join(plan, on="qid", how="left", validate="1:1", maintain_order="left")
        additions = (pl.read_parquet(_output(site.with_name("proposals.parquet"), site_meta))
                     .filter(pl.col("arm").is_in(RANKERS))
                     .with_columns(source=pl.lit("site"), operation=pl.lit("one_port"), pl_rank=pl.col("rank").cast(pl.UInt8))
                     .drop("rank").rename({"pl_rank": "rank"}))
        if any(frame.join(queries.select("qid"), on="qid", how="anti").height for frame in (old, additions, plan)):
            raise ValueError("an archived candidate or formula is outside its query roster")
        issued = append(old, additions)
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        queries.write_parquet(dest / "queries.parquet")
        issued.write_parquet(dest / "issued.parquet")
        sign = receipt.receipt({"c3": c3, "incumbent": base, "site": site, "code": Path(__file__)},
                               {"format": FORMAT, "draw_cap": DRAW_CAP, "add_cap": ADD_CAP, "scope": scope.report()})
        sign["outputs"] = {p.name: receipt.file_digest(p) for p in sorted(dest.iterdir())}
        receipt.write(dest / "issued.json", sign)


def read(data: Path, stage: Path, out: Path) -> None:
    seal = stage / "issued.json"
    info = read_json(seal)
    if info["config"]["format"] != FORMAT or info["config"]["draw_cap"] != DRAW_CAP:
        raise ValueError("unexpected archived portfolio layout")
    require_digest(data / C3 / "manifest.json", info["inputs"]["c3"])
    with usage.Scope() as scope:
        queries = pl.read_parquet(_output(stage / "queries.parquet", info))
        issued = pl.read_parquet(_output(stage / "issued.parquet", info))
        if (issued.select("qid", "arm", "mkey").is_duplicated().any() or (issued["rank"] > DRAW_CAP).any()
                or not issued["arm"].is_in(ARMS).all()):
            raise ValueError("the archive output violates the exact-key K25 budget")
        truth, truth_path = _late(data, queries)
        hits = issued.join(truth, left_on=["qid", "mkey", "formula"], right_on=["qid", "truth_key", "truth_formula"],
                           how="semi")
        counts = (hits.group_by("qid").agg(
            pl.col("rank").filter(pl.col("arm").eq(arm)).min().alias(arm) for arm in ARMS))
        per_query = (truth.join(queries.select("qid", "guard_formula"), on="qid", validate="1:1")
                     .select("qid", "pool", issued_formula_right=pl.col("truth_formula").eq(
                         pl.col("guard_formula")).fill_null(False)).join(counts, on="qid", how="left", validate="1:1"))
        stats = {}
        for (pool,), frame in per_query.group_by("pool"):
            base = frame["guard_msg"].is_not_null()
            stats[pool] = {arm: {"hits": frame[arm].is_not_null().sum(),
                                 "new_truths": (frame[arm].is_not_null() & ~base).sum(),
                                 "drops": (frame[arm].is_null() & base).sum(),
                                 "new_on_wrong_formula": (frame[arm].is_not_null() & ~base
                                                          & ~frame["issued_formula_right"]).sum(),
                                 "appended": issued.filter(pl.col("qid").is_in(frame["qid"].implode())
                                                           & pl.col("arm").eq(arm) & pl.col("source").eq("site")).height}
                           for arm in ARMS}
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        path = dest / "per-query.parquet"
        per_query.sort("qid").write_parquet(path)
        meta = receipt.receipt({"stage": seal, "truth": truth_path},
                               {"format": FORMAT, "pools": stats, "scope": scope.report()})
        meta["outputs"] = {path.name: receipt.file_digest(path)}
        receipt.write(dest / "read.json", meta)
    print(stats, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("propose", "read"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", type=Path)
    args = parser.parse_args()
    if args.mode == "propose":
        propose(args.data.resolve(), args.out.resolve())
    elif args.stage is not None:
        read(args.data.resolve(), args.stage.resolve(), args.out.resolve())
    else:
        parser.error("read requires --stage")


if __name__ == "__main__":
    main()
