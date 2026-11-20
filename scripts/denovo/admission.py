"""Replay metric-key additions to the archived .510 lists with a protected prefix."""

import argparse
import json
from pathlib import Path

import polars as pl

from casmi.usage import Scope, process

CUTOFF = 25
RESERVE = (0, 1, 4, 8)
READERS = ("sampled", "q_cond", "f0", "f0_q")
KEY = "metric_key"


def issue(incumbent, proposals, reserve=0):
    """Append distinct novel keys, preserving every incumbent rank outside the reserved suffix."""
    prefix = incumbent[: CUTOFF - reserve]
    room = CUTOFF - len(prefix)
    if not room:
        return list(prefix)
    seen = set(incumbent)
    tail = []
    for key in proposals:
        if key in seen:
            continue
        seen.add(key)
        tail.append(key)
        if len(tail) == room:
            break
    return [*prefix, *tail, *incumbent[len(prefix) : CUTOFF - len(tail)]]


def rr(keys, truth):
    return 1 / (keys.index(truth) + 1) if truth in keys else 0.0


def write_orders(manifest, incumbent):
    rows = (
        pl.scan_parquet(manifest / "rows.parquet")
        .filter((pl.col("source") == "written") & pl.col("in_chosen_formula"))
        .select("qid", KEY, "drawing_id", "w_rank", "sampled", "q_cond", "q_drawing_matches_key")
        .drop_nulls(["qid", KEY, "w_rank"])
        .join(incumbent.select("qid", KEY).lazy(), on=["qid", KEY], how="anti")
    )
    scores = pl.scan_parquet(manifest / "f0_step4737/scores.parquet").select(
        "qid", "drawing_id", "f0_sum", "n_scored", "n_views"
    )
    paired = (
        rows.join(scores, on=["qid", "drawing_id"], how="left")
        .with_columns(
            q_cond=pl.when(pl.col("q_drawing_matches_key")).then(pl.col("q_cond")),
            f0=pl.when(
                pl.col("q_drawing_matches_key")
                & (pl.col("n_views") > 0)
                & (pl.col("n_scored") == pl.col("n_views"))
            ).then(pl.col("f0_sum")),
        )
        .with_columns(f0_q=pl.col("f0") + 0.1 * pl.col("q_cond"))
        .select("qid", KEY, "w_rank", *READERS)
        .collect(engine="streaming")
    )
    orders = (
        paired.group_by("qid")
        .agg(
            *(pl.col(KEY).sort_by([pl.col(score).fill_nan(None), "w_rank", KEY],
                                 descending=[True, False, False], nulls_last=True)
              .unique(maintain_order=True).head(CUTOFF).alias(score)
              for score in READERS)
        )
    )
    return orders, paired.select("qid", KEY).unique()


def replay(data):
    manifest = data / "eval_lists/v1"
    temp = data / "tmp/toys_20261119"
    astra = temp / "astra"
    placement = astra / "challenge_f0_placement"
    issued = pl.read_parquet(
        placement / "displacement/chem/native_issued25.parquet", columns=["qid", KEY, "issued_rank"]
    )
    if issued.n_unique(["qid", KEY]) != len(issued):
        raise ValueError("Duplicate identities in the native release")
    stock = issued.sort("qid", "issued_rank").group_by("qid").agg(pl.col(KEY).alias("incumbent"))
    if stock["incumbent"].list.len().max() > CUTOFF:
        raise ValueError("Oversize incumbent list")
    orders, writes = write_orders(manifest, issued)
    archive = pl.scan_parquet(placement / "evaluation/query_features.parquet").select(
        "qid", "pool", "cls", "formula", "key", "release", "judge_weight", "true_origin", "w1_formula"
    ).collect()
    absent = (
        pl.scan_parquet(temp / "unlisted/study/truth.parquet")
        .filter(pl.col("s1_above").is_not_null())
        .select("qid", pl.lit(True).alias("pool_truth"))
        .collect()
    )
    found = archive.select("qid", pl.col("key").alias(KEY)).join(writes, on=["qid", KEY], how="semi")
    meta = (
        archive.join(stock, on="qid", how="left", validate="1:1")
        .join(absent, on="qid", how="left", validate="1:1")
        .join(found.select("qid", pl.lit(True).alias("extra_truth")), on="qid", how="left", validate="1:1")
        .with_columns(
            pl.col("incumbent").fill_null([]),
            pl.col("extra_truth").fill_null(False),
            in_pool=pl.col("pool_truth").fill_null(False) | (pl.col("true_origin") == "incumbent"),
        )
        .join(orders, on="qid", how="left", validate="1:1")
    )
    outcomes = []
    for q in meta.iter_rows(named=True):
        stock = q["incumbent"]
        truth = q["key"]
        baseline = rr(stock, truth)
        if abs(baseline - q["release"]) > 1e-12:
            raise ValueError(f"Release parity failed for {q['qid']}")
        result = {
            "qid": q["qid"],
            "cls": q["cls"],
            "pool": q["pool"],
            "formula": q["formula"],
            "judge_weight": q["judge_weight"],
            "in_pool": q["in_pool"],
            "incumbent_length": len(stock),
            "formula_ok": q["formula"] == q["w1_formula"],
            "emitted_truth": q["extra_truth"],
            "baseline_rr": baseline,
        }
        for reserve in RESERVE:
            for reader in (*READERS, "oracle"):
                proposals = [truth] if reader == "oracle" and q["extra_truth"] else q.get(reader) or []
                result[f"{reader}_{reserve}"] = rr(issue(stock, proposals, reserve), truth)
        outcomes.append(result)
    return pl.DataFrame(outcomes)


def clean_summary(data):
    budget = data / "tmp/toys_20261119/astra/challenge_write_budget/per_query.parquet"
    t = pl.scan_parquet(budget).filter(
        (pl.col("k") == 256) & (pl.col("panel") == "union") & (pl.col("arm") == "F_plus_q")
    ).select("pool", "found", "rr").collect()
    if t.height != 688:
        raise ValueError(f"Unexpected clean-z denominator {t.height}")
    return {label: decompose(g["found"], g["rr"]) for label, g in cells(t, "pool").items()}


def decompose(reached, credit):
    found, credited = reached.sum(), (credit > 0).sum()
    if credited > found:
        raise ValueError("Credit exceeds exact-key reach")
    return {
        "n": len(reached),
        "reached": found,
        "credited": credited,
        "mrr": credit.mean(),
        "reach_loss": 1 - reached.mean(),
        "cutoff_loss": (found - credited) / len(reached),
        "within_top25_loss": credited / len(reached) - credit.mean(),
    }


def cells(t, *groups):
    return {"all": t, **{"/".join(key): val for key, val in t.partition_by(groups, as_dict=True).items()}}


def summarize(t):
    absent_c3 = t.filter((pl.col("cls") == "C3") & ~pl.col("in_pool"))
    groups = cells(t, "pool")
    groups.update({f"absent C3/{label}": g for label, g in cells(absent_c3, "pool").items()})
    policy = []
    for name, g in groups.items():
        scopes = [("uniform", g.with_columns(weight=pl.lit(1.0)))]
        if name == "all":
            scopes.append(("native judge", g.drop_nulls("judge_weight").with_columns(weight=pl.col("judge_weight"))))
        for weight_name, group in scopes:
            weight = group["weight"] / group["weight"].sum()
            baseline = group["baseline_rr"]
            for reserve in RESERVE:
                for reader in (*READERS, "oracle"):
                    change = group[f"{reader}_{reserve}"] - baseline
                    gross_up = float((weight * change.clip(lower_bound=0)).sum())
                    gross_down = float(-(weight * change.clip(upper_bound=0)).sum())
                    policy.append(dict(cell=name, weight=weight_name, reserve=reserve, reader=reader,
                                       n=len(group), gained=int((change > 0).sum()),
                                       lost=int((change < 0).sum()), gross_up=gross_up,
                                       gross_down=gross_down, net=gross_up - gross_down))
    return {
        "vacancies": dict(t.group_by("incumbent_length").len().sort("incumbent_length").iter_rows()),
        "serving_reach": {
            label: decompose(g["emitted_truth"] | (g["baseline_rr"] > 0), g["baseline_rr"])
            for label, g in cells(absent_c3, "pool").items()
        },
        "policy": policy,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with Scope(0.05, whole=True) as scope:
        t = replay(args.data)
        report = summarize(t)
        report["clean_z"] = clean_summary(args.data)
        t.write_parquet(args.out / "per_query.parquet")
    report.update(scope=scope.report(), process=process(), gpu_s=0)
    (args.out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
