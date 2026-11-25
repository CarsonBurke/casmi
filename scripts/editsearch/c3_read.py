"""Compare C3 issuance on a frozen union using provenance-free scores and metric-key truths."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.chem import keys_sharing
from casmi.compile_cache import grant
from casmi.metric import grouped_rr
from scripts.editsearch.c3_beam import bag_index

KEY = ["panel", "qid", "ik14"]
QUERY = KEY[:2]


def _calibrate(table: pl.DataFrame, heads: tuple[str, ...], *, panel_fallback: bool = False) -> pl.DataFrame:
    """Use the fixed base slate as the normalization reference for every arm of a query."""
    base = table.filter("base")
    metrics = []
    for col in heads:
        valid = pl.col(col).filter(pl.col(col).is_finite())
        metrics += [valid.mean().alias(f"{col}_mean"), valid.std(ddof=0).alias(f"{col}_sd")]
    centers = base.group_by(QUERY).agg(*metrics)
    table = table.join(centers, on=QUERY, how="left")
    if panel_fallback:
        panel = base.group_by("panel").agg(*metrics).rename(lambda name: f"panel_{name}" if name != "panel" else name)
        table = table.join(panel, on="panel", how="left")
    scores = []
    present = []
    for col in heads:
        value = pl.when(pl.col(col).is_finite()).then(pl.col(col))
        fallback_mean = pl.col(f"panel_{col}_mean").fill_null(0.0) if panel_fallback else value.mean().over(QUERY)
        fallback_sd = pl.col(f"panel_{col}_sd") if panel_fallback else value.std(ddof=0).over(QUERY)
        mean = pl.coalesce(pl.col(f"{col}_mean"), fallback_mean)
        sd = pl.coalesce(pl.col(f"{col}_sd"), fallback_sd)
        sd = pl.when(sd > 1e-8).then(sd).otherwise(1.0)
        scores.append(((value - mean) / sd).fill_null(0.0))
        present.append(value.is_not_null())
    return table.with_columns(score=pl.when(pl.any_horizontal(present)).then(pl.sum_horizontal(scores)))


def _read_arm(rows: pl.DataFrame, truths: pl.DataFrame, arm: str) -> pl.DataFrame:
    rows = rows.sort(*QUERY, "score", "ik14", descending=[False, False, True, False], nulls_last=True)
    if not rows.height:
        return truths.select(*QUERY, "pool").with_columns(arm=pl.lit(arm), rank=pl.lit(None, pl.Int64),
                                                         rr=pl.lit(0.0), found=pl.lit(False), n_scored=pl.lit(0))
    panel, qid = [rows[c].to_numpy() for c in QUERY]
    starts = np.flatnonzero(np.r_[True, (qid[1:] != qid[:-1]) | (panel[1:] != panel[:-1])])
    values = rows["score"].to_numpy()
    hit = rows["is_true"].to_numpy()
    rr = grouped_rr(starts, hit, values, keys=rows["ik14"].to_list())
    counts = np.diff(np.r_[starts, len(rows)])
    found = np.logical_or.reduceat(hit, starts)
    issued_hit = hit & np.isfinite(values)
    positions = np.arange(1, len(rows) + 1) - np.repeat(starts, counts)
    rank = np.minimum.reduceat(np.where(issued_hit, positions, np.iinfo(np.int64).max), starts)
    result = rows[starts].select(*QUERY).with_columns(
        rr=pl.Series(np.nan_to_num(rr)), found=pl.Series(found),
        rank=pl.Series(rank).replace(np.iinfo(np.int64).max, None),
        n_scored=pl.Series(np.add.reduceat(np.isfinite(values).astype(np.int64), starts)),
    )
    return (truths.select(*QUERY, "pool").join(result, on=QUERY, how="left", validate="1:1")
            .with_columns(arm=pl.lit(arm), rr=pl.col("rr").fill_null(0.0),
                          found=pl.col("found").fill_null(False), n_scored=pl.col("n_scored").fill_null(0)))


def choose_rewrites(candidates: pl.DataFrame, writer: pl.DataFrame, draws: int = 8, guidance: float = .6) -> pl.DataFrame:
    """Sample the lossless writer's PMI-guided distribution on each finite masked candidate menu."""
    rows = (candidates.select(KEY).unique().join(writer.select(*KEY, "writer_canon", "writer_prior"),
                                                on=KEY, how="inner", validate="1:1")
            .with_columns(logit=pl.col("writer_canon") * (1 + guidance) - pl.col("writer_prior") * guidance)
            .filter(pl.col("logit").is_finite()).sort(*KEY))
    rng = np.random.default_rng(0)
    chosen = []
    for part in rows.partition_by(QUERY, maintain_order=True):
        logits = part["logit"].to_numpy()
        # Gumbel ranking draws without replacement while avoiding zero-probability underflow.
        order = np.argsort(-(logits + rng.gumbel(size=len(part))), kind="stable")[:draws]
        chosen.append(part[order].select(KEY))
    return pl.concat(chosen) if chosen else rows.select(KEY)


def read(truths: pl.DataFrame, seeds: pl.DataFrame, edits: pl.DataFrame, score_tables: list[pl.DataFrame],
         heads: tuple[str, ...], rewrites: pl.DataFrame | None = None, aliases: pl.DataFrame | None = None) -> pl.DataFrame:
    base = (seeds.filter(pl.col("source").is_in(["db", "writer"])).rename({"mkey": "ik14"})
            .select(*KEY).unique().with_columns(base=pl.lit(True)))
    guided = (seeds.filter(source="writer_guided").rename({"mkey": "ik14"})
              .select(*KEY).unique().with_columns(guided=pl.lit(True)))
    edit_rows = edits.select(*KEY, "depth").group_by(KEY).agg(pl.col("depth").min().alias("edit_depth"))
    extra = [] if rewrites is None else [rewrites.with_columns(rewrite=pl.lit(True))]
    memberships = [base, guided, edit_rows, *extra]
    table = pl.concat([part.select(KEY) for part in memberships]).unique().join(
        truths.select(*QUERY, "mkey"), on=QUERY, validate="m:1").with_columns(is_true=pl.col("mkey") == pl.col("ik14"))
    for attachment in [*memberships, *score_tables]:
        table = table.join(attachment, on=KEY, how="left", validate="1:1")
    if aliases is not None:
        table = (table.join(aliases, on=KEY, how="left", validate="1:1")
                 .with_columns(is_true=pl.col("is_true") | pl.col("match").fill_null(False)))
    table = _calibrate(table.with_columns(pl.col(["base", "guided"]).fill_null(False)), heads)
    base_flag, writer_flag, edit_depth = pl.col("base"), pl.col("guided"), pl.col("edit_depth")
    arms = [
        ("base", base_flag),
        ("base_plus_guided", base_flag | writer_flag),
        ("round1", base_flag | (edit_depth == 1)),
        ("beam", base_flag | edit_depth.is_not_null()),
        ("beam_plus_guided", base_flag | writer_flag | edit_depth.is_not_null()),
    ]
    if rewrites is not None:
        arms.append(("beam_plus_guided_rewrite", base_flag | writer_flag | edit_depth.is_not_null() | pl.col("rewrite")))
    return pl.concat([_read_arm(table.filter(subset), truths, name) for name, subset in arms]).sort("arm", "panel", "qid")


def summarize(readout: pl.DataFrame) -> tuple[list[dict], list[dict]]:
    stats = readout.group_by("pool", "arm").agg(
        n=pl.len(), reach25=(pl.col("rank") <= 25).fill_null(False).mean(),
        reach100=(pl.col("rank") <= 100).fill_null(False).mean(), mrr25=pl.col("rr").mean(),
        generated=pl.col("found").mean(), scored=pl.col("n_scored").mean(),
    ).sort("pool", "arm")
    base = readout.filter(arm="base").select(*QUERY, base_rr="rr", base_found="found")
    contrasts = readout.filter(pl.col("arm") != "base").join(base, on=QUERY, validate="m:1")
    measures = []
    rng = np.random.default_rng(0)
    for (pool, arm), part in contrasts.group_by("pool", "arm", maintain_order=True):
        delta = (part["rr"] - part["base_rr"]).to_numpy()
        ix = rng.integers(0, len(delta), size=(4000, len(delta)))
        lo, hi = np.quantile(delta[ix].mean(axis=1), [.025, .975])
        new = (~part["base_found"] & part["found"]).to_numpy()
        measures.append({"pool": pool, "arm": arm, "delta_mrr25": float(delta.mean()),
                         "ci95": [float(lo), float(hi)], "new_truths": int(new.sum()),
                         "new_truth_mrr": float(np.where(new, delta, 0).mean()),
                         "existing_truth_mrr_delta": float(np.where(~new, delta, 0).mean())})
    return stats.to_dicts(), measures


def truth_aliases(drawings: pl.DataFrame, truths: pl.DataFrame) -> pl.DataFrame:
    """Resolve only candidate drawings capable of matching their held measurement's metric key."""
    groups = bag_index(truths)
    labeled = truths.join(groups, on=QUERY, validate="1:1")
    drawn = (drawings.select(*KEY, "smiles").unique(KEY, maintain_order=True)
             .join(labeled.select(*QUERY, "bag", "mkey"), on=QUERY, validate="m:1"))
    keys = keys_sharing(drawn["smiles"], labeled["smiles"], grant(), groups=drawn["bag"].to_numpy(),
                        target_groups=labeled["bag"].to_numpy()).astype(str)
    return (drawn.with_columns(match=pl.Series(keys) == pl.col("mkey"))
            .filter("match").select(*KEY, "match"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--edits", type=Path, nargs="+", required=True)
    ap.add_argument("--inverse", type=Path, nargs="+", required=True)
    ap.add_argument("--writer", type=Path)
    ap.add_argument("--rewrite", type=Path)
    ap.add_argument("--forward", type=Path)
    ap.add_argument("--omni", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    truths_path, seeds_path = a.inputs / "truths.parquet", a.inputs / "seeds.parquet"
    truths = pl.read_parquet(truths_path)
    seeds = pl.read_parquet(seeds_path)
    if a.omni is not None and a.forward is None:
        truths, seeds = truths.filter(panel="np500"), seeds.filter(panel="np500")
    edits = (pl.concat([pl.read_parquet(p) for p in a.edits])
             .join(truths.select(*QUERY, target="formula"), on=QUERY, validate="m:1")
             .filter(pl.col("formula") == pl.col("target")))
    inverse = pl.concat([pl.read_parquet(p, columns=[*KEY, "joint_mean", "source", "depth"]) for p in a.inverse])
    inverse = (inverse.with_columns(guided=(pl.col("source") == "writer_guided") & (pl.col("depth") == 0))
               .sort("guided", "depth", maintain_order=True).unique(KEY, maintain_order=True)
               .select(*KEY, "joint_mean"))
    scores = [inverse]
    heads = ["joint_mean"]
    if a.writer is not None:
        scores.append(pl.read_parquet(a.writer, columns=[*KEY, "writer_pmi"]))
        heads.append("writer_pmi")
    evidence = pl.read_parquet(a.forward, columns=[*KEY, "fwd_ll"]) if a.forward is not None else None
    if a.omni is not None:
        omni = pl.read_parquet(a.omni, columns=[*KEY, "omni"])
        if omni.filter(pl.col("panel") != "np500").height:
            raise ValueError("Omni is held out only on np500")
        if evidence is None:
            scores.append(omni)
            heads.append("omni")
        else:
            evidence = pl.concat([evidence.filter(pl.col("panel") != "np500"),
                                  omni.rename({"omni": "fwd_ll"})], how="vertical_relaxed")
    if evidence is not None:
        scores.append(evidence)
        heads.append("fwd_ll")
    rewrites = None
    masked = None
    if a.rewrite is not None:
        if a.writer is None:
            ap.error("masked rewrite needs calibrated writer likelihoods")
        masked = pl.read_parquet(a.rewrite)
        rewrites = choose_rewrites(masked, pl.read_parquet(a.writer))
    drawn = [edits.select(*KEY, "smiles")]
    if masked is not None:
        drawn.append(masked.select(*KEY, "smiles"))
    aliases = truth_aliases(pl.concat(drawn), truths)
    readout = read(truths, seeds, edits, scores, tuple(heads), rewrites, aliases)
    stats, contrasts = summarize(readout)
    a.out.mkdir(parents=True, exist_ok=True)
    readout.write_parquet(a.out / "per_query.parquet")
    inputs = {"truths": truths_path, "seeds": seeds_path, "edits": a.edits, "switch": a.inverse}
    inputs |= {name: p for name, p in (("writer", a.writer), ("forward", a.forward), ("omni_np500", a.omni), ("rewrite", a.rewrite)) if p is not None}
    receipt.write(a.out / "read.json", receipt.receipt(inputs, {"heads": heads, "omni_on_np500": a.omni is not None, "metrics": stats, "contrasts": contrasts}))
    print(pl.DataFrame(stats), flush=True)


if __name__ == "__main__":
    main()
