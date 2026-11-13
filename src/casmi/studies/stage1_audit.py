"""Full-pool no-cross-head audit and cheap formula diagnostic.

`prepare` projects no-XE inverse scores; `diagnose` streams full candidate-query
lists, compares two OOF rankers, and never treats counts as measured T4 latency.
Use casmi.rank for the two actual refits (same pool/folds/recipe).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import polars as pl

from casmi.queries import read_queries
from casmi.rank import shortlist

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data/tmp/refactor_20261106"
KEYS = ["qid", "ik14"]


def cheap_formula_rank(t):
    """Formula evidence from equally weighted within-query score percentiles.

    Fixed heuristic: inv_mean, ana_max, lib_sim_max; each available score is
    oriented higher=better. Missing analog/library evidence contributes zero.
    Formula score is its best candidate's blend, so formula multiplicity cannot
    sum many mediocre candidates into apparent evidence.
    """
    parts = []
    for name in ["inv_mean", "ana_max", "lib_sim_max"]:
        x = pl.col(name).fill_nan(None)
        parts.append((x.rank("average").over("qid") / x.count().over("qid")).fill_null(0))
    t = t.with_columns(cheap=sum(parts) / 3)
    f = t.group_by("qid", "formula").agg(pl.col("cheap").max())
    return f.sort(["qid", "cheap", "formula"], descending=[False, True, False]).with_columns(
        pl.col("cheap").cum_count().over("qid").alias("formula_rank")
    )


def reference_keys(t, score, k):
    """Use guided.reference_smiles rule; boundary ties have unstable ordering."""
    return t.sort(score, descending=True).group_by("qid", maintain_order=True).head(k)


def compare_lists(t, control, arm):
    q = t.select("qid").unique()
    c = t.join(control, on=KEYS, how="left", validate="1:1", maintain_order="left")
    a = t.join(arm, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if not all(d["rank_score"].is_not_null().all() and d["rank_score"].is_finite().all() for d in (c, a)):
        raise ValueError("ranker score coverage must include the full pool")
    rows = []
    for name, d in [("control", c), ("no_xe", a)]:
        selected = d.filter(shortlist(500))
        rows.append(
            q.join(
                selected.group_by("qid").agg(pl.col("is_true").any().alias(name + "_recall500")),
                on="qid",
                how="left",
            ).join(
                d.group_by("qid").agg(
                    *[
                        (
                            (pl.col("rank_score").rank("min", descending=True) <= k)
                            & (pl.col("rank_score").rank("max", descending=True) > k)
                        )
                        .any()
                        .alias(f"{name}_boundary_tie{k}")
                        for k in (5, 500)
                    ]
                ),
                on="qid",
            )
        )
    c5 = reference_keys(c, "rank_score", 5).select(KEYS).with_columns(c5=pl.lit(True))
    a5 = reference_keys(a, "rank_score", 5).select(KEYS).with_columns(a5=pl.lit(True))
    overlap = c5.join(a5, on=KEYS, how="inner").group_by("qid").agg(pl.len().alias("top5_overlap"))
    return (
        rows[0]
        .join(rows[1], on="qid")
        .join(overlap, on="qid", how="left")
        .with_columns(pl.col("top5_overlap").fill_null(0))
        .join(t.group_by("qid").agg(pl.len().clip(upper_bound=5).alias("top5_count")), on="qid")
    )


def workload_counts(full_counts, short_counts, spectrum_counts, full_unique, short_unique, block=16384):
    """Logical spectrum pairs and bounds for the scorer's existing global dedup.

    Sorted graph-cache rows can duplicate a molecule only across a block boundary,
    adding at most one encoder/fragment-enumeration evaluation per boundary. This
    applies to one score_candidates call; separate guided passes may repeat work.
    """
    totals = []
    for counts in (full_counts, short_counts):
        z = counts.join(spectrum_counts, on="qid", how="left", validate="1:1")
        if z["n_spectra"].null_count():
            raise ValueError("candidate queries missing spectrum multiplicities")
        totals.append(
            {
                "candidate_query_rows": int(z["len"].sum()),
                "logical_spectrum_candidate_pairs": int((z["len"].cast(pl.UInt64) * z["n_spectra"]).sum()),
            }
        )
    for total, unique in zip(totals, (full_unique, short_unique), strict=True):
        boundaries = max(0, (total["candidate_query_rows"] + block - 1) // block - 1)
        total.update(
            unique_smiles=unique,
            existing_molecule_encodes_lower_bound=unique,
            existing_molecule_encodes_upper_bound=unique + boundaries,
            additional_molecule_encodes_from_block_boundaries_upper_bound=boundaries,
            maximum_additional_ideal_cache_savings_fraction=boundaries / (unique + boundaries),
        )
    return {
        "full": totals[0],
        "shortlist": totals[1],
        "current_main_block_rows": block,
        "candidate_query_row_reduction": totals[0]["candidate_query_rows"]
        / totals[1]["candidate_query_rows"],
        "logical_crosshead_and_fragment_matching_pair_reduction": totals[0][
            "logical_spectrum_candidate_pairs"
        ]
        / totals[1]["logical_spectrum_candidate_pairs"],
        "hypothetical_naive_molecule_evaluation_reduction": totals[0]["candidate_query_rows"] / full_unique,
        "naive_ratio_is_new_caching_speedup": False,
        "existing_dedup_scope": "valid molecule slots in one whole-pool scorer call; GraphTower and molecule_fragments deduplicate globally sorted graph rows per block; separate calls can repeat molecules; padded tower slots excluded",
        "pair_scope": "logical unpadded spectrum-candidate pairs, not padded CrossHead batch rows or measured CUDA time",
        "shortlist_only_xe_plan_extra_graph_encodes_lower_bound": short_unique,
        "shortlist_only_xe_plan_extra_graph_encodes_upper_bound": totals[1][
            "existing_molecule_encodes_upper_bound"
        ],
        "shortlist_only_xe_tradeoff": "512d global embeddings cannot supply CrossHead atom-token states/KV. Keeping global vectors from Stage1 still requires re-encoding shortlist molecules unless full token/KV states are retained; this adds GraphTower work while removing most pair work",
    }


def diagnose(args):
    started = time.perf_counter()
    # Chunk by complete queries, keeping joins and sorting bounded independently of total pool size.
    pool = pl.scan_parquet(args.pool)
    query_table = read_queries(args.queries)
    query_cells = query_table.select("qid", "pool", "cls")
    inv = pl.scan_parquet(args.inverse).select(*KEYS, "inv_mean")
    ana = pl.scan_parquet(args.analogs).select(*KEYS, "ana_max")
    lib = pl.scan_parquet(args.library).select(*KEYS, "lib_sim_max")
    full_counts = pool.group_by("qid").len().sort("qid").collect(engine="streaming")
    qids = full_counts["qid"].to_numpy()
    short = pl.read_parquet(args.shortlist, columns=["qid", "ik14", "is_true", "formula"])
    present = short.group_by("qid").agg(pl.col("is_true").any().alias("a3_truth_present"))
    control = pl.scan_parquet(args.control).select(*KEYS, "rank_score") if args.arm else None
    arm = pl.scan_parquet(args.arm).select(*KEYS, "rank_score") if args.arm else None
    formulas = []
    formula_costs = []
    recalls = []
    count = 0
    for start in range(0, len(qids), 64):
        qs = qids[start : start + 64].tolist()
        condition = pl.col("qid").is_in(qs)
        t = pool.filter(condition).select(*KEYS, "formula", "is_true").collect(engine="streaming")
        t = t.join(
            inv.filter(condition).collect(engine="streaming"),
            on=KEYS,
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        t = t.join(
            ana.filter(condition).collect(engine="streaming"),
            on=KEYS,
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        t = t.join(
            lib.filter(condition).collect(engine="streaming"),
            on=KEYS,
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        f = cheap_formula_rank(t)
        formula_costs.append(
            t.group_by("qid", "formula")
            .len()
            .join(f.select("qid", "formula", "formula_rank"), on=["qid", "formula"], validate="1:1")
            .group_by("qid")
            .agg(
                *[
                    pl.when(pl.col("formula_rank") <= k)
                    .then(pl.col("len"))
                    .otherwise(0)
                    .sum()
                    .alias(f"rows_top{k}")
                    for k in (1, 2, 3)
                ]
            )
        )
        truth = short.filter(pl.col("qid").is_in(qs) & pl.col("is_true")).select("qid", "formula").unique()
        # Multiple truth-equivalent formulas count their first recovered formula.
        formulas.append(
            truth.join(f, on=["qid", "formula"]).group_by("qid").agg(pl.col("formula_rank").min())
        )
        if arm is not None:
            ctrl = control.filter(condition).collect(engine="streaming")
            treatment = arm.filter(condition).collect(engine="streaming")
            recalls.append(compare_lists(t.select(*KEYS, "is_true"), ctrl, treatment))
        count += len(t)
        print(
            f"audited {min(start + 64, len(qids))}/{len(qids)} queries, {count} candidate pairs", flush=True
        )
    fr = present.join(pl.concat(formulas), on="qid", how="left")
    report = {
        "scope": {
            "pool": str(args.pool),
            "control": str(args.control) if args.arm else None,
            "arm": str(args.arm) if args.arm else None,
            "candidate_pairs": count,
            "queries": len(qids),
            "formula_heuristic": "equal percentile blend of inv_mean + ana_max + lib_sim_max; max over formula; no priors or XE",
            "formula_denominator": "truth present in A3 shortlist; ranking uses full pool; all eligible formulas",
            "ties": "top500 uses production rank.shortlist ordinal ties in original pool order; top5 matches guided.reference_smiles score-only sort/group/head; cheap formula ties formula ascending",
            "top5_scope": "guided reference candidate overlap using guided.reference_smiles selection rule; final database edit-seed selection not rerun",
            "top5_tie_ambiguity": "Polars score-only sort is unstable at boundary ties; chunked selection may differ from whole-table reference_smiles there. Boundary-tie counts and untied-only overlap are reported",
        },
        "formula_recall": fr.filter("a3_truth_present")
        .select(
            pl.len().alias("n"),
            *[(pl.col("formula_rank") <= k).fill_null(False).mean().alias(f"top{k}") for k in (1, 2, 3)],
        )
        .to_dicts(),
    }
    report["formula_recall_cells"] = (
        fr.filter("a3_truth_present")
        .join(query_cells, on="qid")
        .group_by("pool", "cls")
        .agg(
            pl.len().alias("n"),
            *[(pl.col("formula_rank") <= k).fill_null(False).mean().alias(f"top{k}") for k in (1, 2, 3)],
        )
        .sort("pool", "cls")
        .to_dicts()
    )
    fr.write_parquet(args.out / "stage1_formula_ranks.parquet")
    if recalls:
        r = pl.concat(recalls).join(present, on="qid", how="left")
        r.write_parquet(args.out / "stage1_recall.parquet")
        report["shortlist_cells"] = (
            r.join(query_cells, on="qid")
            .group_by("pool", "cls")
            .agg(
                pl.len().alias("n"),
                pl.col("control_recall500").mean(),
                pl.col("no_xe_recall500").mean(),
                (pl.col("control_recall500") & ~pl.col("no_xe_recall500")).sum().alias("lost500"),
                (~pl.col("control_recall500") & pl.col("no_xe_recall500")).sum().alias("rescued500"),
                pl.col("top5_overlap").mean(),
            )
            .sort("pool", "cls")
            .to_dicts()
        )
        report["shortlist"] = r.select(
            pl.len().alias("n"),
            pl.col("control_recall500").mean(),
            pl.col("no_xe_recall500").mean(),
            (pl.col("control_recall500") & ~pl.col("no_xe_recall500")).sum().alias("lost500"),
            (~pl.col("control_recall500") & pl.col("no_xe_recall500")).sum().alias("rescued500"),
            pl.col("top5_overlap").mean(),
            *[
                pl.col(f"{arm}_boundary_tie{k}").sum().alias(f"{arm}_queries_tied_at{k}")
                for arm in ("control", "no_xe")
                for k in (5, 500)
            ],
            (pl.col("top5_overlap") / pl.col("top5_count")).mean().alias("top5_overlap_fraction"),
        ).to_dicts()
        report["guided_reference_overlap_untied_at5"] = (
            r.filter(~(pl.col("control_boundary_tie5") | pl.col("no_xe_boundary_tie5")))
            .select(
                pl.len().alias("n"),
                pl.col("top5_overlap").mean(),
                (pl.col("top5_overlap") / pl.col("top5_count")).mean().alias("top5_overlap_fraction"),
            )
            .to_dicts()
        )
        report["shortlisted_truths"] = (
            r.filter("a3_truth_present")
            .select(pl.len().alias("n"), pl.col("control_recall500").mean(), pl.col("no_xe_recall500").mean())
            .to_dicts()
        )
    # Exact logical workload counts; these do not establish T4 wall-clock savings.
    unique = pool.select(pl.col("smiles").n_unique()).collect(engine="streaming").item()
    short_unique = pl.scan_parquet(args.shortlist).select(pl.col("smiles").n_unique()).collect().item()
    n_spectra = query_table.select("qid", pl.col("spectra").list.len().alias("n_spectra"))
    compute = workload_counts(full_counts, short.group_by("qid").len(), n_spectra, unique, short_unique)
    cost = pl.concat(formula_costs).join(n_spectra, on="qid", how="left", validate="1:1")
    cost.write_parquet(args.out / "stage1_formula_costs.parquet")
    report["cheap_formula_budget_all_full_pool_queries"] = [
        {
            "top_formulas": k,
            "candidate_query_rows": int(cost[f"rows_top{k}"].sum()),
            "logical_spectrum_candidate_pairs": int(
                (cost[f"rows_top{k}"].cast(pl.UInt64) * cost["n_spectra"]).sum()
            ),
            "full_candidate_query_row_share": float(cost[f"rows_top{k}"].sum() / count),
        }
        for k in (1, 2, 3)
    ]
    # Frozen W1 uses a dynamic cache budget. Both fp16 (T4) and bf16 use two bytes.
    cfg = json.loads((ROOT / "runs/inverse/v3_mined8x/config.json").read_text())["model"]
    bytes_per_molecule = 4 * cfg["d_embed"]
    if cfg["cross_layers"]:
        width = 2 * cfg["graph_d"] * cfg["cross_layers"] + (cfg["graph_d"] if cfg["fragment_cuts"] else 0)
        bytes_per_molecule += 129 * (1 + 2 * width)
    old_block = max(1, (5 << 29) // bytes_per_molecule)
    compute["historical_w1_2byte_dtype"] = {
        "source": "data/tmp/fcp_transfer_v3/w1_source/src/casmi/inverse/score.py mol_cache_bytes/JointScorer; 129 tower tokens, 5<<29 cache budget",
        "block_rows": old_block,
        "bytes_per_cached_molecule": bytes_per_molecule,
        "existing_full_molecule_encodes_upper_bound": unique + (count + old_block - 1) // old_block - 1,
        "scope": "v3_mined8x JSON config, default 2.5GiB cache, fp16/bf16; not a measured historical T4 call",
    }
    compute.update(
        historical_t4_inverse_minutes=71.5,
        t4_seconds_saved=None,
        limitation="No component-resolved T4 timing for this checkpoint/population. Existing GraphTower and fragment enumeration already deduplicate molecules; row/unique ratio is a naive counterfactual. Logical pair reductions omit CrossHead padding and do not imply equal wall-clock reduction.",
    )
    report["compute"] = compute
    report["runtime_seconds"] = time.perf_counter() - started
    (args.out / "stage1_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["prepare", "diagnose"])
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--pool", type=Path, default=ROOT / "data/eval_v2/pool.parquet")
    ap.add_argument("--inverse", type=Path, default=ROOT / "data/eval_v2/scores/inv_v3_mined8x.parquet")
    ap.add_argument("--analogs", type=Path, default=ROOT / "data/eval_v2/scores/analogs_k.parquet")
    ap.add_argument("--library", type=Path, default=ROOT / "data/eval_v2/scores/library_k.parquet")
    ap.add_argument(
        "--shortlist", type=Path, default=ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"
    )
    ap.add_argument("--control", type=Path, default=OUT / "stage1_full.parquet")
    ap.add_argument("--arm", type=Path)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "prepare":
        pl.scan_parquet(args.inverse).select(*KEYS, "inv_mean", "inv_max").sink_parquet(
            args.out / "inv_no_xe.parquet"
        )
    else:
        diagnose(args)


if __name__ == "__main__":
    main()
