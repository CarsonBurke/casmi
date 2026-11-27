"""Refit only the matched W1 placement calibrator with fixed spectral verifier features."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from casmi import receipt
from scripts.c3_rerank import w1
from scripts.c3_rerank.report import check
from scripts.editsearch.c3_w1_oof_placement import run

READERS = ("omni", "e2e")
KEYS = ["qid", "key"]
WIDTH = 48


@dataclass(frozen=True)
class VerifierFeatures:
    candidates: pl.DataFrame
    queries: pl.DataFrame
    writer_plans: dict[str, pl.DataFrame]
    inputs: dict[str, Path]
    scope: dict


def features(rows: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Transform verifier scores only where the entire candidate list was read."""
    rows = rows.filter(pl.len().over("qid") <= WIDTH)
    if any(not rows[c].is_finite().fill_null(False).all() for c in READERS):
        raise ValueError("a complete W1 slate lacks an admitted verifier score")
    cand, query = [], []
    for reader in READERS:
        score = pl.col(reader)
        center = score.mean().over("qid")
        scale = score.std(ddof=0).over("qid").clip(lower_bound=1e-8)
        rank = score.rank(method="average", descending=True).over("qid")
        top = score.sort(descending=True)
        cand += [
            ((score - center) / scale).alias(f"{reader}_centered"),
            ((pl.len().over("qid") - rank) / (pl.len().over("qid") - 1).clip(lower_bound=1))
            .alias(f"{reader}_percentile"),
        ]
        query += [
            score.max().alias(f"{reader}_top"),
            (top.first() - top.get(1, null_on_oob=True)).alias(f"{reader}_gap"),
        ]
    return rows.select(*KEYS, *cand), rows.group_by("qid").agg(*query)


def load(data: Path, root: Path) -> VerifierFeatures:
    archive_root, archive, _, _ = w1._archives(data)
    pool_path, admission_path = root / "pool/pool.json", root / "exposure.json"
    pool_meta, admission = w1.read(pool_path), w1.read(admission_path)
    if receipt.file_digest(pool_path) != admission["inputs"]["pool"]:
        raise ValueError("W1 verifier audit was signed against a different pool")
    rows = w1.candidate_pool(data).select(*KEYS, "writer_rank")
    frozen = check(root / "pool/pool.parquet", pool_meta["outputs"]["pool.parquet"])
    projected = pl.read_parquet(frozen).filter(panel="w1").select(*KEYS)
    expected = rows.filter(pl.col("writer_rank") <= WIDTH).select(KEYS)
    if not expected.sort(KEYS).equals(projected.cast(expected.schema).sort(KEYS)):
        raise ValueError("frozen W1 scoring prefix differs from archived proposals")
    paths = {"verifier_pool": pool_path, "verifier_admission": admission_path, "verifier_candidates": frozen}
    for reader in READERS:
        own = root / f"score-{reader}"
        stamp = own / "scores.json"
        tape = w1.read(stamp)
        if (tape["config"]["reader"] != reader or tape["config"]["width"] != WIDTH
                or tape["inputs"]["pool"] != receipt.file_digest(pool_path)
                or tape["inputs"]["admission"] != receipt.file_digest(admission_path)
                or tape["inputs"]["checkpoint"] != admission["inputs"][reader]
                or "w1" not in admission["config"]["qualified"][reader]
                or admission["config"].get("excluded", {}).get(reader, {}).get("w1")):
            raise ValueError(f"{reader} W1 scores have a different exposure receipt or candidate scope")
        path = check(own / "w1.parquet", tape["outputs"]["w1.parquet"])
        values = pl.read_parquet(path).select(*KEYS, reader).cast(expected.schema)
        if not expected.sort(KEYS).equals(values.select(KEYS).sort(KEYS)):
            raise ValueError(f"{reader} W1 scores differ from the frozen physical candidates")
        rows = rows.join(values, on=KEYS, how="left", validate="1:1")
        paths |= {f"verifier_{reader}_receipt": stamp, f"verifier_{reader}_w1": path}
    complete, queries = features(rows)
    writer = {}
    for guard in w1.POLICIES:
        name = f"writer-multi-{guard}.parquet"
        path = check(archive_root / "oof_final" / name, archive["outputs"][name])
        writer[guard] = pl.read_parquet(path).sort("qid")
        paths[f"writer_multi_{guard}"] = path
    stats = {"routes": len(writer["guarded"]), "complete_scored_routes": queries.height,
             "empty_routes": len(writer["guarded"]) - rows["qid"].n_unique(),
             "overwidth_routes": rows["qid"].n_unique() - queries.height,
             "verifier_candidate_rows": complete.height, "all_candidate_rows": rows.height}
    return VerifierFeatures(complete, queries, writer, paths, stats)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    source = args.data / w1.ROOT
    run(args.data, source / "oof_features", args.out, source / "oof_h1/w1-acquisition.parquet",
        source / "oof_q/read/scores.parquet", verifier=load(args.data, args.root))


if __name__ == "__main__":
    main()
