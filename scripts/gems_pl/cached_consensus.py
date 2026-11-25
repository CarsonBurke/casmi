"""Read an optimistic cached NP500 diagnostic. Truth removal leaves cached IsoFormer context intact."""

import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.gems_pl.calibrate import Counts, confidence, minimum_prevalence, precision


SCORES = ("omni_ll", "iso_score", "writer_pmi")
KEYS = ("qid", "ik14")
SOURCES = {
    "roster": "tmp/simdata_20261124/np500-native/panel.parquet",
    "omni": "tmp/verifier_20261122/np500/table/scores/kin2_channels.parquet",
    "iso": "tmp/gemini_20261124/stage1/1b_np500_k128.parquet",
    "writer": "tmp/writer_lossless_20261123/eval/lossless_s0/np500_db.parquet",
}


def joined(paths: dict[str, Path]) -> pl.DataFrame:
    roster = pl.read_parquet(paths["roster"], columns=[*KEYS, "mkey", "is_true"])
    omni = pl.read_parquet(paths["omni"], columns=[*KEYS, "ll"]).rename({"ll": "omni_ll"})
    omni = omni.join(roster.select(*KEYS), on=list(KEYS), how="semi")
    iso = (pl.read_parquet(paths["iso"], columns=[*KEYS, "score", "scored_by_iso"])
           .with_columns(iso_score=pl.when("scored_by_iso").then("score")).select(*KEYS, "iso_score"))
    writer = pl.read_parquet(paths["writer"], columns=[*KEYS, "writer_pmi"])
    for table in (omni, iso, writer):
        if table.height != roster.height or table.select(*KEYS).join(roster.select(*KEYS), on=list(KEYS), how="anti").height:
            raise ValueError("a cached scorer addresses a different physical roster")
        roster = roster.join(table, on=list(KEYS), validate="1:1")
    if roster.height != 303_162 or roster["qid"].n_unique() != 500:
        raise ValueError("the registered NP500 roster changed")
    return (roster.group_by("qid", "mkey")
            .agg(pl.col("is_true").any(), *(pl.col(s).filter(pl.col(s).is_finite()).max() for s in SCORES))
            .sort("qid", "mkey"))


def pick(values: np.ndarray) -> tuple[int, float] | None:
    keep = np.flatnonzero(np.isfinite(values))
    if len(keep) < 2:
        return None
    order = keep[np.argsort(values[keep], kind="stable")]
    second, first = order[-2:]
    gap = values[first] - values[second]
    return (int(first), float(gap / values[keep].std())) if gap > 0 else None


def vote(values: np.ndarray, truth: np.ndarray) -> tuple[float, float, bool]:
    heads = [pick(values[:, i]) for i in range(len(SCORES))]
    if any(head is None for head in heads) or len({head[0] for head in heads}) != 1:
        return -np.inf, -np.inf, False
    winner = heads[0][0]
    return min(head[1] for head in heads), float(values[winner, -1]), bool(truth[winner])


def analyse(roster: pl.DataFrame) -> dict:
    closed, masked = [], []
    for group in roster.partition_by("qid", maintain_order=True):
        truth = group["is_true"].to_numpy()
        values = group.select(*SCORES).to_numpy()
        if truth.sum() != 1:
            raise ValueError("each query requires one canonical truth identity")
        closed.append(vote(values, truth))
        masked.append(vote(values[~truth], truth[~truth]))
    c, o = np.asarray(closed), np.asarray(masked)
    rules = []
    for gap, pmi in product((0.0, .25, .5, 1.0), (0.0, 6.0, 10.0)):
        selected = (c[:, 0] >= gap) & (c[:, 1] >= pmi)
        correct = selected & c[:, 2].astype(bool)
        falsely_selected = (o[:, 0] >= gap) & (o[:, 1] >= pmi)
        counts = Counts(len(c), int(correct.sum()), int((selected & ~correct).sum()), len(o),
                        int(falsely_selected.sum()))
        point = (counts.correct / counts.closed, counts.wrong / counts.closed, counts.open_accepted / counts.opened)
        lower = confidence(counts)
        rules.append({"min_gap_sd": gap, "min_pmi": pmi, "counts": asdict(counts),
                      "closed_precision": precision(1.0, *point),
                      "precision_at_prevalence": {str(p): precision(p, *point) for p in (.05, .10, .25, 1.)},
                      "lower_at_prevalence": {str(p): precision(p, *lower) for p in (.05, .10, .25, 1.)},
                      "min_prevalence_for_95pct_lower": minimum_prevalence(.95, *lower)})
    return {"query_groups": len(c), "identity_rows": roster.height, "rules": rules,
            "roster": "np500 truth-formula cached scores",
            "masked_read": "top-level truth removal only; IsoFormer cross-candidate context retained",
            "release_authorized": False}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    paths = {k: args.data / v for k, v in SOURCES.items()}
    with usage.Scope() as scope:
        inputs = {k: receipt.file_digest(p) for k, p in paths.items()}
        result = analyse(joined(paths)) | {"inputs": inputs, "usage": scope.report()}
        receipt.write(args.out, result)


if __name__ == "__main__":
    main()
