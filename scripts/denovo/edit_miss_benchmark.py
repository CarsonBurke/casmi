"""Compare two blind edit waves with the archived writer on exact C3 roster misses."""

import argparse
import json
from pathlib import Path

import polars as pl

from casmi.data.library import reference_structures
from casmi.eval.candidates import metric_keys
from casmi.generate.products import Generator
from casmi.usage import Scope, process
from scripts.denovo.judge_search import TABLES, EditProposer, drawing_id, file_hash, next_parents
from scripts.denovo.writer_benchmark import ORDER, TRUTH
from scripts.denovo.writer_yardstick import F0_SHA, KEY, F, archive, evaluate

DONORS = Path("tmp/judge_analog_20261119/eval")
ROWS = Path("eval_lists/v1/rows.parquet")
FROZEN = Path("tmp/writer_yardstick_20261120")
CAP = 256
CUTS = (16, 32, 128, 256, 512)
SEED_COLS = ["qid", "formula", "metric_key", "smiles", "drawing", "in_library"]


def bind_sources(data, queries, keys, *, verify_donors=True):
    """Construct blind allowed parents and stock membership from evaluator-owned identities."""
    qids = queries.select("qid")
    actual = pl.scan_parquet(data / ORDER).join(qids.lazy(), on="qid", how="semi").collect()
    native = pl.scan_parquet(data / ROWS).select(
        *KEY, "ik14", "source", "issued_smiles", "in_library", "w1_raw_rank",
    ).join(qids.lazy(), on="qid", how="semi").collect()
    plain_first = native.filter((pl.col("source") == "listed") & (pl.col("w1_raw_rank") == 1))
    if plain_first.join(keys, on=KEY, how="semi").height:
        raise ValueError("The frozen predicted formula depends on a deleted exact-key row")
    stock = native.join(actual, on=["qid", "ik14", "source", "metric_key"], validate="1:1").drop_nulls(
        ["metric_key", "issued_smiles"],
    ).rename({"issued_smiles": "smiles"}).sort("qid", "old_rank")
    # Reserve four slots for each origin. Parents can have different formulas.
    stock = stock.group_by("qid", "source", maintain_order=True).head(4)

    bank = json.loads((data / DONORS / "build.json").read_text())
    if bank["query_input"]["sha256"] != file_hash(data / TRUTH):
        raise ValueError("Analog bank uses a different native query ledger")
    donors = pl.scan_parquet(data / DONORS / "donors.parquet").select("qid", "mol_id", "sim", "lib_row").join(
        qids.lazy(), on="qid", how="semi",
    ).collect()
    library = reference_structures(["mol_id", "smiles", "key"]).cast({"mol_id": donors.schema["mol_id"]})
    donors = donors.join(library.rename({"key": "library_key"}), on="mol_id", validate="m:1")
    if verify_donors:
        certificates = metric_keys(
            donors["smiles"].unique().to_list(), workers=0,
        ).rename({"key": "metric_key"})
        donors = donors.join(certificates, on="smiles", validate="m:1")
    else:
        # The registered reference library stores exact competition keys by mol_id.
        donors = donors.with_columns(metric_key=pl.col("library_key"))
    alias_rows = donors.join(keys.rename({"metric_key": "target_key"}), on="qid", validate="m:1").filter(
        (pl.col("target_key") == pl.col("library_key")) | (pl.col("target_key") == pl.col("metric_key")),
    )
    if len(alias_rows) or donors["metric_key"].null_count():
        raise ValueError("A saved analog was removed or unresolved. Backfill from a masked index before using it.")
    donors = donors.sort("qid", "sim", "lib_row", descending=[False, True, False]).unique(
        KEY, keep="first", maintain_order=True,
    ).group_by("qid", maintain_order=True).head(8).with_columns(
        source=pl.lit("analog"), in_library=pl.lit(True), old_rank=pl.col("lib_row").rank(method="ordinal").over("qid"),
    )
    seeds = pl.concat([stock.select(*KEY, "source", "smiles", "in_library", "old_rank"),
                       donors.select(*KEY, "source", "smiles", "in_library", "old_rank")], how="vertical_relaxed")
    seeds = seeds.with_columns(
        slot=pl.col("smiles").cum_count().over("qid", "source"),
        source_order=pl.col("source").replace_strict({"analog": 0, "listed": 1, "written": 2}),
        drawing=pl.col("smiles").map_elements(drawing_id, return_dtype=pl.String),
    ).sort("qid", "slot", "source_order").unique(KEY, keep="first", maintain_order=True).join(
        queries.select("qid", "formula"), on="qid", validate="m:1", maintain_order="left",
    ).drop_nulls("formula")
    if len(seeds.join(keys, on=KEY, how="semi")):
        raise ValueError("Deleted target remained in the proposal request")
    return seeds, actual.select(*KEY), len(donors), len(alias_rows)


def seal(data, out):
    """Only this adapter can see evaluation keys. Allowed parent slots are filled after deletion."""
    frozen = data / FROZEN
    seal = json.loads((frozen / "release512.json").read_text())
    for f in ("panel.parquet", "bags.parquet", "release512.parquet", "stock.parquet"):
        if file_hash(frozen / f) != seal["outputs"][f]:
            raise ValueError(f"Frozen yardstick changed: {f}")
    panel = pl.read_parquet(frozen / "panel.parquet").filter((pl.col("cls") == "C3") & ~pl.col("stock_present"))
    if len(panel) != 138 or panel["headline"].sum() != 96:
        raise ValueError("Expected exactly 138 C3 full-roster misses, 96 below .7")
    keys = panel.select("qid", metric_key="key")
    split = pl.read_parquet(data / "splits/queries.parquet", columns=["key"]).with_row_index("qid")
    if keys.join(split.rename({"key": "metric_key"}), on=KEY, how="anti").height:
        raise ValueError("The edit statistics' frozen held-out keys differ from the competition identities")
    qids = panel.select("qid")
    queries = pl.read_parquet(frozen / "bags.parquet").join(qids, on="qid", how="semi").rename(
        {"w1_formula": "formula"},
    ).sort("qid")
    actual = pl.scan_parquet(data / ORDER).join(qids.lazy(), on="qid", how="semi").collect()
    if actual.join(keys, on=KEY, how="semi").height:
        raise ValueError("At least one exact target key occurs in the full native roster")
    seeds, blocked, analog_rows, aliases = bind_sources(data, queries, keys)
    queries.write_parquet(out / "queries.parquet")
    seeds.select(*SEED_COLS, "source").write_parquet(out / "parents.parquet")
    blocked.write_parquet(out / "blocked.parquet")
    return {"queries": len(queries), "parents": len(seeds), "parent_sources": seeds.group_by("source").len().to_dicts(),
            "analog_rows": analog_rows, "aliases": aliases, "missing_hypotheses": queries["formula"].null_count(),
            "sources": {str(data / name): file_hash(data / name) for name in (ORDER, ROWS, DONORS / "donors.parquet")},
            "statistics": {f: file_hash(data / TABLES / f) for f in Generator.FILES},
            "requests": {f: file_hash(out / f) for f in ("queries.parquet", "parents.parquet", "blocked.parquet")}}


def propose(data, out):
    parents = pl.read_parquet(out / "parents.parquet")
    blocked = pl.read_parquet(out / "blocked.parquet")
    first, one = EditProposer(data, out, parents, "initial_graphs").expand(
        parents, blocked, 1, width=CAP, drawings=CAP, exchanges=CAP,
    )
    continuation = next_parents(first)
    blocked = pl.concat([blocked, first.select(KEY)])
    second, two = EditProposer(data, out, continuation, "continuation_graphs").expand(
        continuation, blocked, 2, width=CAP, drawings=CAP, exchanges=CAP,
    )
    all_edits = pl.concat([first, second]).sort("qid", "depth", "proposal_order").with_columns(
        edit_rank=pl.col("metric_key").cum_count().over("qid"),
    )
    all_edits.write_parquet(out / "edits.parquet")
    return {"wave1": one, "wave2": two, "keys": len(all_edits), "queries_with_edits": all_edits["qid"].n_unique()}


def physical_cache(data, edits, bags):
    from casmi.structure.graph import graph_cache

    root = data / F
    index = graph_cache()
    seal = json.loads((root / "binding.json").read_text())
    if (seal["checkpoint_sha256"] != F0_SHA or seal["graph_store"] != index.root.name
            or seal["graph_store_generation"] != index.generation()
            or seal["files"]["view_ll.parquet"]["sha256"] != file_hash(root / "view_ll.parquet")):
        raise ValueError("The physical F0 binding changed")
    candidates = edits.select(*KEY, "drawing", "smiles")
    found = index.found(candidates["smiles"].unique()).rename({"row": "sid"}).cast({"sid": pl.UInt32})
    views = candidates.join(found, on="smiles", how="inner", validate="m:1").join(
        bags.select("qid", "spectra"), on="qid", validate="m:1",
    ).explode("spectra", empty_as_null=False).rename({"spectra": "spectrum_row"}).cast({"spectrum_row": pl.UInt32})
    keys = ["sid", "spectrum_row"]
    measured = pl.scan_parquet(root / "view_ll.parquet").select(*keys, pl.col("f0_ll").cast(pl.Float64)).filter(
        pl.col("f0_ll").is_finite(),
    ).join(views.lazy().select(keys).unique(), on=keys, how="semi").collect(engine="streaming")
    scored = views.join(measured, on=keys, how="left", validate="m:1").group_by(*KEY).agg(
        present=pl.col("f0_ll").count(), n=pl.len(), value=pl.col("f0_ll").sum(),
    ).filter(pl.col("present") == pl.col("n")).select(*KEY, f0="value")
    return candidates.select(*KEY, "drawing").join(scored, on=KEY, how="left", validate="1:1")


def curve(rows):
    results = []
    for budget in CUTS:
        r = rows.with_columns(
            edit=(pl.col("edit_rank") <= budget).fill_null(False),
            writer=(pl.col("writer_rank") <= budget).fill_null(False),
        )
        for scope, block in (("far96", r.filter("headline")), ("all138", r)):
            for (pool, correct), group in [(("all", None), block), *block.group_by("pool", "formula_matches")]:
                arms = {
                    "edit": pl.col("edit"), "writer": pl.col("writer"),
                    "union": pl.col("edit") | pl.col("writer"), "both": pl.col("edit") & pl.col("writer"),
                    "edit_new": pl.col("edit") & ~pl.col("writer"),
                }
                results.append({"cohort": scope, "budget": budget, "pool": pool, "formula_matches": correct,
                                "queries": len(group), "native_mass": group["judge_weight"].sum(),
                                **group.select(*(m.sum().alias(k) for k, m in arms.items()),
                                               *((m * pl.col("judge_weight")).sum().alias(f"{k}_mass")
                                                 for k, m in arms.items())).row(0, named=True)})
    return pl.DataFrame(results).sort("cohort", "budget", "pool", "formula_matches")


def score(data, out):
    reference = json.loads((data / FROZEN / "release512.json").read_text())
    f_binding = F / "binding.json"
    for name in (ORDER, ROWS, f_binding):
        if reference["bindings"][str(name)] != file_hash(data / name):
            raise ValueError(f"Frozen archive score input changed: {name}")
    f = json.loads((data / f_binding).read_text())
    if f["files"]["scores.parquet"]["sha256"] != file_hash(data / F / "scores.parquet"):
        raise ValueError("Archived bag scores changed")
    panel = pl.read_parquet(data / FROZEN / "panel.parquet").filter((pl.col("cls") == "C3") & ~pl.col("stock_present"))
    bags = pl.read_parquet(out / "queries.parquet").rename({"formula": "w1_formula"})
    panel = panel.join(bags.select("qid", "w1_formula"), on="qid", validate="1:1").with_columns(
        formula_matches=pl.col("formula").eq(pl.col("w1_formula")).fill_null(False),
    )
    edits = pl.read_parquet(out / "edits.parquet")
    stock, writer, _ = archive(data, panel, bags)
    selection = (pl.scan_parquet(data / ROWS).filter(pl.col("source") == "written")
                 .select(*KEY, "w_rank").drop_nulls().join(panel.lazy().select("qid"), on="qid", how="semi")
                 .join(pl.scan_parquet(out / "blocked.parquet"), on=KEY, how="anti")
                 .group_by(*KEY).agg(w_rank=pl.col("w_rank").min()).sort("qid", "w_rank", "metric_key")
                 .collect(engine="streaming").with_columns(writer_rank=pl.col("metric_key").cum_count().over("qid")))
    targets = panel.select("qid", metric_key="key")
    rows = panel.join(edits.select(*KEY, "edit_rank").join(targets, on=KEY, how="semi").drop("metric_key"),
                      on="qid", how="left", validate="1:1").join(
        selection.join(targets, on=KEY, how="semi").select("qid", "writer_rank"),
        on="qid", how="left", validate="1:1",
    )
    curves = curve(rows)
    curves.write_csv(out / "curve.tsv", separator="\t")
    if rows.filter("headline")["writer_rank"].is_not_null().sum() != 12:
        raise ValueError("The archived writer hit admission changed")
    names = ["best", "worst"]
    scored = physical_cache(data, edits, bags)
    overlap = scored.join(writer, on=KEY, how="anti")
    # Use the established writer's representative when both arms reach one exact key.
    arms = {"edit": scored, "writer": writer, "union": pl.concat([writer, overlap])}
    reported = {}
    for arm, candidates in arms.items():
        result = evaluate(rows, stock, candidates)
        rows = rows.join(result.select(
            "qid", *(pl.col(f"mixed_rr_{side}").alias(f"{arm}_{side}") for side in names),
            pl.col("writer_scored").fill_null(False).alias(f"{arm}_truth_f0"),
        ), on="qid", validate="1:1")
        reported[arm] = {"keys": len(candidates), "exact_complete_F0": candidates["f0"].count()}
    rows.write_parquet(out / "readout.parquet")
    gate = []
    for scope, subset in (("far96", rows.filter("headline")), ("all138", rows)):
        for arm in arms:
            hit = (pl.col("edit_rank").is_not_null() if arm == "edit" else pl.col("writer_rank").is_not_null()
                   if arm == "writer" else pl.any_horizontal(pl.col("edit_rank", "writer_rank").is_not_null()))
            gate.append({"cohort": scope, "arm": arm, **subset.select(
                reached=hit.sum(), scored_truths=pl.col(f"{arm}_truth_f0").sum(),
                cached_F0_top25_best=(pl.col(f"{arm}_best") > 0.).sum(),
                cached_F0_top25_worst=(pl.col(f"{arm}_worst") > 0.).sum(),
                native_F0_gross_lower=(pl.col(f"{arm}_worst") * pl.col("judge_weight")).sum(),
                native_F0_gross_upper=(
                    pl.when(hit & ~pl.col(f"{arm}_truth_f0")).then(1.).otherwise(pl.col(f"{arm}_best"))
                    * pl.col("judge_weight")
                ).sum(),
                native_rank1_ceiling=(hit * pl.col("judge_weight")).sum(),
                native_rank1_ceiling_new_edits=(
                    (pl.col("edit_rank").is_not_null() & pl.col("writer_rank").is_null()) * pl.col("judge_weight")
                ).sum(),
            ).row(0, named=True)})
    return {"arms": reported, "score_bounds": gate, "observed_displacement_within_miss_cohorts": 0,
            "deployment_displacement": None, "gpu_s": 0}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--score-only", action="store_true", help="finish from sealed requests and existing edit proposals")
    args = p.parse_args()
    with Scope() as scope:
        if args.score_only:
            bound = json.loads((args.out / "seal.json").read_text())
            proposed = None
        else:
            bound = seal(args.data, args.out)
            (args.out / "seal.json").write_text(json.dumps(bound, indent=2) + "\n")
            proposed = propose(args.data, args.out)
            (args.out / "proposal.json").write_text(json.dumps(proposed, indent=2) + "\n")
        if any(file_hash(args.out / name) != checksum for name, checksum in bound["requests"].items()):
            raise ValueError("Changed edit requests")
        result = score(args.data, args.out)
    names = ("edits.parquet", "curve.tsv", "readout.parquet")
    result.update(binding=bound, generation=proposed, outputs={n: file_hash(args.out / n) for n in names},
                  scope=scope.report(), main=process())
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
