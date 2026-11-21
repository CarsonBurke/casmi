"""Estimate development recall in measured catalogue windows from signed sampled scores."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import hypergeom

from casmi import receipt, usage
from scripts.bench.refit_reference import checked

HEADS = ("inv_mean", "xe_mean", "joint_mean")
THRESHOLDS = (25, 500, 1000)


def count_interval(hits: np.ndarray, population: np.ndarray, draws: np.ndarray,
                   tail: float) -> tuple[np.ndarray, np.ndarray]:
    """Invert hypergeometric tails to bound the finite population's outranking count."""
    hits, population, draws = (np.asarray(x, dtype=np.int64) for x in (hits, population, draws))
    if np.any((hits < 0) | (hits > draws) | (draws > population)):
        raise ValueError("invalid finite-population counts")
    floor, ceiling = hits, population - draws + hits
    lo, hi = floor.copy(), ceiling.copy()
    while (lo < hi).any():
        mid = (lo + hi) // 2
        keep = hypergeom.sf(hits - 1, np.maximum(population, 1), mid, draws) >= tail
        movable = lo < hi
        hi = np.where(movable & keep, mid, hi)
        lo = np.where(movable & ~keep, mid + 1, lo)
    lower = lo
    lo, hi = floor.copy(), ceiling.copy()
    while (lo < hi).any():
        mid = (lo + hi + 1) // 2
        keep = hypergeom.cdf(hits, np.maximum(population, 1), mid, draws) >= tail
        movable = lo < hi
        lo = np.where(movable & keep, mid, lo)
        hi = np.where(movable & ~keep, mid - 1, hi)
    return lower, lo


def outrank(rows: pl.LazyFrame, targets: pl.DataFrame, prefix: str) -> pl.DataFrame:
    bits = []
    for head in HEADS:
        value, truth = pl.col(head), pl.col(f"truth_{head}")
        above = (value > truth) | ((value == truth) & (pl.col("isomer_row") < pl.col("truth_row")))
        bits += [(above & value.is_finite() & truth.is_finite()).sum().alias(f"{prefix}_{head}"),
                 (~value.is_finite() | value.is_null()).sum().alias(f"{prefix}_unsupported_{head}")]
    return (rows.join(targets.lazy(), on="qid", how="inner", validate="m:1")
            .group_by("qid").agg(pl.len().alias(f"{prefix}_rows"), *bits).collect(engine="streaming"))


def inputs(a) -> tuple[pl.DataFrame, pl.LazyFrame, pl.LazyFrame, dict]:
    paths = {name: getattr(a, name) for name in ("truth", "sample", "truth_plan", "membership")}
    paths["provenance"] = a.provenance or a.truth_plan.parent / "provenance-catalogue-v1"
    manifests = {name: json.loads((root / "manifest.json").read_text()) for name, root in paths.items()}
    truth, sample, plan = (manifests[name] for name in ("truth", "sample", "truth_plan"))
    if (truth["scope_name"] != "truth_formula" or sample["scope_name"] != "other_formula_sample"
            or any(truth[k] != sample[k] for k in ("roster", "checkpoint", "runtime", "canary"))
            or truth["plan"] != receipt.file_digest(a.truth_plan / "manifest.json") or truth["roster"] != plan["roster"]):
        raise ValueError("the recall inputs belong to different roster scores")

    def file(name: str, relative: str) -> Path:
        return checked(paths[name] / relative, manifests[name]["outputs"][relative])

    snap = json.loads(file("truth_plan", "roster.json").read_text())
    provenance = manifests["provenance"]
    checked(a.data / "roster/v2/queries.parquet", snap["outputs"]["queries.parquet"])
    if (provenance["inputs"]["queries.parquet"] != snap["outputs"]["queries.parquet"]
            or provenance["isomer_build"] != plan["isomer_build"] or provenance["origin_bits"]["catalogue"] != 1):
        raise ValueError("the catalogue provenance addresses a different signed roster")
    queries = (pl.scan_parquet(file("provenance", "queries.parquet")).filter(pl.col("pop").is_in(["enveda", "np"]))
               .select("qid", pl.col("pop").cast(pl.String), pl.col("local").cast(pl.UInt32),
                       "cls", "truth_row", "truth_in_window").collect())
    catalogue = pl.concat(
        [pl.scan_parquet(file("provenance", f"{pop}.parquet")) for pop in ("enveda", "np")]
    ).filter(((pl.col("origins") % 2) == 1) & pl.col("in_window"))
    origins = (catalogue.group_by("qid").agg(
        (~pl.col("in_truth_formula")).sum().alias("provenance_population"),
        pl.col("cat_row").filter(pl.col("is_truth")).first().alias("provenance_truth_row"),
        pl.col("origins").filter(pl.col("is_truth")).first().alias("truth_origins"),
    ).collect(engine="streaming"))
    members = (pl.read_parquet(file("membership", "members.parquet"), columns=["arm", "panel_qid", "role"])
               .rename({"panel_qid": "local"}).with_columns(pl.col("arm").str.strip_suffix("-series").alias("pop")))
    weights = pl.read_parquet(file("sample", "weights.parquet"),
                             columns=["qid", "population", "sample_size", "log_inclusion_probability"])
    queries = (queries.join(members.select("pop", "local", "role"), on=["pop", "local"], validate="1:1")
               .join(weights, on="qid", validate="1:1")
               .join(origins, on="qid", how="left", validate="1:1"))
    if len(queries) != len(members) or len(queries) != len(weights):
        raise ValueError("the recall inputs do not share the same query membership")
    mismatch = queries.filter(
        (pl.col("provenance_population").fill_null(0) != pl.col("population"))
        | (pl.col("provenance_truth_row").is_not_null() != pl.col("truth_in_window"))
        | (pl.col("provenance_truth_row").is_not_null()
           & (pl.col("provenance_truth_row") != pl.col("truth_row")))
    )
    if mismatch.height:
        raise ValueError("frozen catalogue origins disagree with the sampling denominator or truth row")
    evidence = {name: receipt.file_digest(root / "manifest.json") for name, root in paths.items()}
    return queries.filter(pl.col("role") == "dev").sort("qid"), pl.scan_parquet(file("truth", "rows.parquet")), \
        pl.scan_parquet(file("sample", "rows.parquet")), evidence


def report(a, out: Path) -> dict:
    queries, truth_rows, sampled, evidence = inputs(a)
    targets = (truth_rows.join(queries.select("qid", "truth_row").lazy(), on="qid", validate="m:1")
               .filter(pl.col("isomer_row") == pl.col("truth_row"))
               .select("qid", *(pl.col(head).alias(f"truth_{head}") for head in HEADS)).collect(engine="streaming"))
    joined = queries.join(targets, on="qid", how="left", validate="1:1")
    ref = joined.select("qid", "truth_row", *(f"truth_{head}" for head in HEADS))
    joined = (joined.join(outrank(truth_rows, ref, "known"), on="qid", how="left", validate="1:1")
              .join(outrank(sampled, ref, "drawn"), on="qid", how="left", validate="1:1"))
    if not (joined["drawn_rows"].fill_null(0) == joined["sample_size"]).all():
        raise ValueError("the sampled score rows differ from their frozen inclusion probabilities")
    alpha = 0.05
    tail = alpha / (2 * len(joined) * len(HEADS))
    parts, totals = [], []
    for head in HEADS:
        count = joined[f"drawn_{head}"].fill_null(0).to_numpy()
        n, m = joined["population"].to_numpy(), joined["sample_size"].to_numpy()
        exact = joined[f"known_{head}"].fill_null(0).to_numpy()
        lower, upper = count_interval(count, n, m, tail)
        estimated = np.divide(n * count, m, out=np.zeros(len(n), dtype=float), where=m > 0)
        ranked = pl.col("truth_in_window") & pl.col(f"truth_{head}").is_finite().fill_null(False)
        result = joined.with_columns(
            head=pl.lit(head),
            status=(pl.when(pl.col("truth_row") < 0).then(pl.lit("catalogue_absent"))
                    .when(~pl.col("truth_in_window")).then(pl.lit("outside_mass_window"))
                    .when(~pl.col(f"truth_{head}").is_finite().fill_null(False)).then(pl.lit("unsupported_truth"))
                    .otherwise(pl.lit("ranked"))),
            rank_estimate=pl.when(ranked).then(pl.Series(1 + exact + estimated)),
            rank_lower=pl.when(ranked).then(pl.Series(1 + exact + lower)),
            rank_upper=pl.when(ranked).then(pl.Series(1 + exact + upper)),
            draws_outranking=pl.Series(count), known_outranking=pl.Series(exact),
            unsupported_rivals=(pl.col(f"known_unsupported_{head}").fill_null(0)
                                + pl.col(f"drawn_unsupported_{head}").fill_null(0)),
        )
        parts.append(result.select("pop", "local", "qid", "cls", "head", "status", "population", "sample_size",
                                   "known_outranking", "draws_outranking", "rank_estimate", "rank_lower",
                                   "rank_upper", "truth_origins", "unsupported_rivals"))
        for k in THRESHOLDS:
            totals.extend(result.group_by("pop", "cls", "head").agg(
                pl.len().alias("queries"), (pl.col("status") == "ranked").sum().alias("ranked"),
                (pl.col("rank_estimate") <= k).fill_null(False).mean().alias("recall_estimate"),
                (pl.col("rank_upper") <= k).fill_null(False).mean().alias("recall_lower"),
                (pl.col("rank_lower") <= k).fill_null(False).mean().alias("recall_upper"),
            ).with_columns(pl.lit(k).alias("k")).sort("pop", "cls").to_dicts())
    pl.concat(parts).write_parquet(out / "per-query.parquet")
    return {"inputs": evidence, "rows": "catalogue_only", "role": "dev", "interval_level": 1 - alpha,
            "interval_method": "simultaneous hypergeometric inversion", "recall": totals}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "truth", "sample", "truth-plan", "membership", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--provenance", type=Path, help="the frozen catalogue provenance snapshot")
    a = parser.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{a.out.name}-", dir=a.out.parent) as temporary:
        stage = Path(temporary)
        with usage.Scope(whole=True) as meter:
            result = report(a, stage)
        receipt.write(stage / "manifest.json", result | {"scope": meter.report(),
                                                        "per_query": receipt.file_digest(stage / "per-query.parquet")})
        for path in stage.iterdir():
            path.chmod(0o600)
        stage.rename(a.out)


if __name__ == "__main__":
    main()
