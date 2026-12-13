from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

from casmi.core.chem import metric_keys
from casmi.pipeline.crossfit import OUT, ROOT, roster

PEER = ROOT / "data/tmp/v13_crossfit_20261212"
RUN = ROOT / "runs/crossfit/heldout/stage_b_engines"
EXPOSURE = ROOT / "data/tmp/exposure_map_20261212/exposure_table.parquet"
SPECTRA = 1 | 32
SEED = 20261212
ENGINES = {"e2e_score": "e2e_v10_2_cascade_s3perm", "e2e_v2_score": "e2e_v2_10x_zeroce",
           "fwd45_tta_ll": "fwd45_hybrid_dag", "fwd45_stock_ll": "fwd45_hybrid_dag", "fwd45_ll": "fwd45_hybrid_dag",
           "fwd5_lce_bilat": "fwd5_10x_zeroce", "fwd5_stock_bilat": "fwd5_10x_zeroce", "fwd5_ll": "fwd5_10x_zeroce", "fwd5_unm": "fwd5_10x_zeroce",
           "fwd6_lce_bilat": "fwd6b_9p6m_libopen2_zeroce", "fwd6_stock_bilat": "fwd6b_9p6m_libopen2_zeroce", "fwd6_ll": "fwd6b_9p6m_libopen2_zeroce",
           "fwd6_unm": "fwd6b_9p6m_libopen2_zeroce",
           "tc_rag": "tc_v7b_rag", "tc_norag": "tc_v7b_rag", "tc_bi": "tc_v7b_rag", "tc_v3_norag": "tc_v3_sev2_rag"}
LOWER_IS_BETTER = ("fwd5_unm", "fwd6_unm")
STAGE_A = ("inverse_v3_frag", "forward_v2", "e2s_kin2_base", "omni_kin2", "ranker_v3_frag_hn_nosid", "ranker_v3_frag_hn_nosid_g", "readout_fwd_v2_g",
           "stage2_omni_boosters_s2o_nbl_mk_em1_r300")
RANDOM_DRAWS = 200
BUDGET = 25


def first(*paths):
    return next(p for p in paths if p.exists())


def pool(arm: str, bags: pl.DataFrame) -> pl.DataFrame:
    run = PEER / f"runs/{arm}/batch00"
    queries = pl.read_parquet(first(run / "keep/data_test_queries.parquet", run / "tree/data/test/queries.parquet")).with_row_index("qid").select(
        pl.col("qid").cast(pl.Int64), "molecule_id")
    live = None
    for f in sorted(first(run / "keep/v8_out/live_scores", run / "tree/v8/out/live_scores").glob("*.parquet")):
        d = pl.read_parquet(f).with_columns(pl.col("qid").cast(pl.Int64))
        assert d.select("qid", "ik14").is_unique().all(), f
        live = d if live is None else live.join(d, on=["qid", "ik14"], how="full", coalesce=True)
    answers = pl.read_parquet(first(run / "keep/v8_out/answers.parquet", run / "tree/v8/out/answers.parquet")).select(
        pl.col("qid").cast(pl.Int64), "ik14", "smiles", pl.col("score").alias("stage_b"))
    assert answers.select("qid", "ik14").is_unique().all()
    stage_a = (pl.scan_parquet(run / "keep/writer_work_ranked.parquet").select(pl.col("qid").cast(pl.Int64), "ik14", pl.col("score").alias("stage_a"),
                                                                              pl.col("smiles").alias("smiles_a"))
               .join(live.select("qid", "ik14").lazy(), on=["qid", "ik14"], how="semi").collect().unique(["qid", "ik14"], keep="first"))
    frame = live.join(answers, on=["qid", "ik14"], how="left").join(stage_a, on=["qid", "ik14"], how="left").with_columns(pl.coalesce("smiles", "smiles_a").alias("smiles"))
    issued = (pl.read_csv(run / "keep/writer_stage_a_submission.csv").with_columns(pl.col("smiles").fill_null("").str.split(";")).explode("smiles")
              .with_columns(slot=pl.int_range(pl.len()).over("molecule_id")).filter(pl.col("smiles") != ""))
    smiles = sorted(set(frame["smiles"].drop_nulls().to_list()) | set(issued["smiles"].to_list()))
    keyed = pl.DataFrame({"smiles": smiles, "ckey": [k.decode() or None for k in metric_keys(smiles, 4)]}, schema={"smiles": pl.String, "ckey": pl.String})
    issued = issued.join(keyed, on="smiles", how="left").drop_nulls("ckey").group_by("molecule_id", "ckey").agg(pl.col("slot").min())
    frame = frame.join(keyed, on="smiles", how="left").join(queries, on="qid").join(bags, on="molecule_id").join(issued, on=["molecule_id", "ckey"], how="left")
    after = BUDGET + pl.col("stage_a").rank("ordinal", descending=True).over("qid")
    frame = frame.with_columns(stage_a_issued=-pl.coalesce(pl.col("slot").cast(pl.Float64), after.cast(pl.Float64)),
                               head_in_pool=(pl.col("slot") == 0).fill_null(False).any().over("qid"))
    return frame.with_columns(is_truth=(pl.col("ckey") == pl.col("key")).fill_null(False), arm=pl.lit(arm))


def place(score: np.ndarray, truth: np.ndarray) -> float:
    s = np.where(np.isfinite(score), score, -np.inf)
    best = s[truth].max()
    return 1.0 + float((s > best).sum()) + 0.5 * float(((s == best) & ~truth).sum())


def per_bag(frame: pl.DataFrame, columns: list[str], rng: np.random.Generator) -> pl.DataFrame:
    rows = []
    for (bag,), g in frame.group_by("bag"):
        truth = g["is_truth"].to_numpy()
        row = {"bag": bag, "pool": g.height, "truth_rows": int(truth.sum())}
        if truth.any():
            a = g["stage_a_issued"].to_numpy().astype(float)
            row["head_in_pool"] = bool(g["head_in_pool"][0])
            order = np.argsort(-a, kind="stable")
            head = order[0]
            rival = next(i for i in order if not truth[i]) if (~truth).any() else None
            row["a_right"] = bool(truth[head])
            draws = np.array([place(rng.random(g.height), truth) for _ in range(RANDOM_DRAWS)])
            row |= {"random__rr": float((1 / draws).mean()), "random__top1": float((draws == 1).mean()), "random__pct": float((1 - (draws - 1) / max(g.height - 1, 1)).mean())}
            for c in columns:
                v = g[c].to_numpy().astype(float)
                v = -v if c in LOWER_IS_BETTER else v
                r = place(v, truth)
                s = np.where(np.isfinite(v), v, -np.inf)
                best = s[truth].max()
                row |= {f"{c}__rr": 1 / r, f"{c}__top1": float(r == 1), f"{c}__pct": 1 - (r - 1) / max(g.height - 1, 1), f"{c}__scored": bool(np.isfinite(best)),
                        f"{c}__cover": float(np.isfinite(v).mean())}
                other = rival if truth[head] else head
                row[f"{c}__vs"] = None if other is None or not np.isfinite(best) or not np.isfinite(s[other]) else float(np.sign(best - s[other]))
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


def boot(v: np.ndarray, cluster: np.ndarray, rng: np.random.Generator, draws: int) -> list[float]:
    ids, inv = np.unique(cluster, return_inverse=True)
    num, den = np.bincount(inv, v), np.bincount(inv)
    pick = rng.integers(0, len(ids), (draws, len(ids)))
    b = num[pick].sum(1) / den[pick].sum(1)
    return [float(v.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=["b0", "a"])
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    table = roster.load()
    labels = pl.read_parquet(OUT / "panel_labels_20261212_s1.parquet").select("bag", "class", pl.col("cell").alias("cell_s1"))
    staged = pl.read_parquet(PEER / "staged_bags.parquet").filter(pl.col("batch") == 0).select("bag", "molecule_id", "key", "nearest_in_fit")
    exposure = pl.read_parquet(EXPOSURE)
    components = sorted(set(ENGINES.values()))
    flag = {c: (pl.col(f"{c}__transitive") if f"{c}__transitive" in exposure.columns else pl.col(c)).cast(pl.Int64) & SPECTRA > 0 for c in components}
    flags = exposure.select("mol_id", *[e.alias(f"trained__{c}") for c, e in flag.items()],
                            pl.any_horizontal([(pl.col(c).cast(pl.Int64) & SPECTRA) > 0 for c in STAGE_A]).alias("trained__stage_a"))
    bags = (staged.join(labels, on="bag").join(table.select("bag", "mol_id", "cluster"), on="bag")
            .join(flags.with_columns(pl.col("mol_id").cast(table.schema["mol_id"])), on="mol_id", how="left"))
    focus = bags.filter(pl.col("cell_s1") == "present|np|timstof")
    print("NP timsTOF batch00 bags", focus.height, "class", dict(focus.group_by("class").len().sort("class").iter_rows()))
    for c in [*components, "stage_a"]:
        print(f"  {c:32s} trained {int(focus[f'trained__{c}'].sum()):3d} untrained {int((~focus[f'trained__{c}']).sum()):3d} untrained class 1",
              int(focus.filter(~pl.col(f"trained__{c}") & (pl.col("class") == 1)).height))
    rng = np.random.default_rng(SEED)
    out, parts = [], []
    for arm in args.arms:
        frame = pool(arm, bags)
        columns = [c for c in ENGINES if c in frame.columns]
        frame.write_parquet(RUN / f"pool_{arm}.parquet")
        per = per_bag(frame, [*columns, "stage_a", "stage_a_issued", "stage_b"], rng).join(bags, on="bag").with_columns(arm=pl.lit(arm))
        parts.append(per)
        f = per.filter(pl.col("cell_s1") == "present|np|timstof")
        print(f"\n== arm {arm}: pool rows {frame.height}, bags with a pool {per.height} of {bags.height}; NP timsTOF with a pool {f.height}, truth in pool {int((f['truth_rows'] > 0).sum())},"
              f" pool size median {f['pool'].median()} min {f['pool'].min()} max {f['pool'].max()}, pool rows missing a Stage A score {int(frame['stage_a'].is_null().sum())},"
              f" unkeyed pool rows {int(frame['ckey'].is_null().sum())}, NP timsTOF bags whose Stage A first answer is in the pool {int(f['head_in_pool'].fill_null(False).sum())}")
        for c in columns:
            comp = ENGINES[c]
            cuts = {"untrained class 1": ~pl.col(f"trained__{comp}") & (pl.col("class") == 1),
                    "untrained class 1, Stage A also untrained": ~pl.col(f"trained__{comp}") & (pl.col("class") == 1) & ~pl.col("trained__stage_a"),
                    "trained": pl.col(f"trained__{comp}")}
            for label, mask in cuts.items():
                s = f.filter(mask)
                g = s.filter(pl.col("truth_rows") > 0)
                if not g.height:
                    continue
                cl = g["cluster"].to_numpy()
                row = {"arm": arm, "engine": c, "component": comp, "slice": label, "bags_in_slice": s.height, "no_pool": focus.filter(mask).height - s.height,
                       "truth_not_in_pool": s.height - g.height, "bags": g.height, "clusters": int(g["cluster"].n_unique()), "pool_median": float(g["pool"].median()),
                       "engine_scored_truth": int(g[f"{c}__scored"].sum()), "engine_cover": float(g[f"{c}__cover"].mean())}
                for name, col in (("engine", c), ("stage_a", "stage_a_issued"), ("stage_a_score", "stage_a"), ("stage_b", "stage_b"), ("random", "random")):
                    for m in ("rr", "top1", "pct"):
                        row[f"{name}_{m}"] = boot(g[f"{col}__{m}"].to_numpy().astype(float), cl, rng, args.draws)
                for m in ("rr", "top1", "pct"):
                    row[f"engine_minus_stage_a_{m}"] = boot((g[f"{c}__{m}"] - g[f"stage_a_issued__{m}"]).to_numpy().astype(float), cl, rng, args.draws)
                wrong, right = g.filter(~pl.col("a_right")), g.filter(pl.col("a_right"))
                vw, vr = wrong[f"{c}__vs"], right[f"{c}__vs"]
                row |= {"a_wrong": wrong.height, "truth_above_a_head": int((vw == 1).sum()), "tied_with_a_head": int((vw == 0).sum()), "truth_below_a_head": int((vw == -1).sum()),
                        "a_wrong_unscored": int(vw.is_null().sum()), "a_wrong_engine_top1": int(wrong[f"{c}__top1"].sum()),
                        "a_right": right.height, "truth_below_a_runner_up": int((vr == -1).sum()), "tied_with_a_runner_up": int((vr == 0).sum()),
                        "truth_above_a_runner_up": int((vr == 1).sum()), "a_right_unscored": int(vr.is_null().sum()), "a_right_engine_not_top1": int(right.height - right[f"{c}__top1"].sum())}
                out.append(row)
    pl.concat(parts, how="diagonal_relaxed").write_parquet(RUN / "per_bag.parquet")
    (RUN / "stage_b_engines.json").write_text(json.dumps(out, indent=1))

    def show(x):
        return f"{x[0]:.3f} [{x[1]:.3f},{x[2]:.3f}]"

    for r in out:
        print(f"\n{r['arm']} {r['engine']} ({r['component']}) | {r['slice']}: slice {r['bags_in_slice']} no pool {r['no_pool']} truth not in pool {r['truth_not_in_pool']} judged {r['bags']}"
              f" clusters {r['clusters']} pool median {r['pool_median']:.0f} truth scored {r['engine_scored_truth']} cover {r['engine_cover']:.3f}")
        for name in ("engine", "stage_a", "stage_a_score", "stage_b", "random"):
            print(f"   {name:13s} rr {show(r[name + '_rr'])} top1 {show(r[name + '_top1'])} pct {show(r[name + '_pct'])}")
        print(f"   engine - stage_a rr {show(r['engine_minus_stage_a_rr'])} top1 {show(r['engine_minus_stage_a_top1'])} pct {show(r['engine_minus_stage_a_pct'])}")
        print(f"   Stage A wrong {r['a_wrong']}: truth above/tied/below A head {r['truth_above_a_head']}/{r['tied_with_a_head']}/{r['truth_below_a_head']} unscored {r['a_wrong_unscored']}"
              f" engine top1 {r['a_wrong_engine_top1']} | Stage A right {r['a_right']}: truth below/tied/above A runner-up {r['truth_below_a_runner_up']}/{r['tied_with_a_runner_up']}/"
              f"{r['truth_above_a_runner_up']} unscored {r['a_right_unscored']} engine not top1 {r['a_right_engine_not_top1']}")


if __name__ == "__main__":
    main()
