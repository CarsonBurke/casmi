"""Freeze archived DB and spectral neighbor slates without reading truth drawings."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned.feedback_contract import require_digest
from casmi.chem import metric_keys
from scripts.editsearch.c3_evolve_inputs import load_seed_pools
from scripts.editsearch.c3_inputs import TRAINING_COPIES

C3 = Path("tmp/c3_search_20261124/inputs")
SPEC2FP = Path("tmp/spec2fp_20261124")
HOLDOUT = Path("aligned/cands_holdout/table.parquet")
ISOMERS = Path("e2s/isomers")
KEY = ("panel", "qid")
SEEDS = (*KEY, "source", "rank", "mkey", "smiles", "formula", "score")
CAP = 8
CLEAN_SOURCES = {"db": "db_pmi", "analog_any": "spectral", "analog_delta": "spectral_delta"}


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def _rerank(rows: pl.DataFrame, cap: int = CAP) -> pl.DataFrame:
    group = [*KEY, "source"]
    return (rows.sort([*group, "rank", "mkey", "smiles"])
            .unique([*group, "mkey"], keep="first", maintain_order=True)
            .group_by(group, maintain_order=True).head(cap)
            .with_columns(rank=pl.col("mkey").cum_count().over(group).cast(pl.Int64))
            .select(*SEEDS))


def _spec2fp(data: Path, queries: pl.DataFrame, blocked: pl.Series) -> tuple[pl.DataFrame, dict]:
    from casmi.compile_cache import grant
    from casmi.e2s.isomers import IsomerStore

    spec = data / SPEC2FP
    release = spec / "v2-scores/score.json"
    pack = spec / "eval/clean-z/pack.json"
    ledger = read(release)["panels"]["clean-z"]
    require_digest(pack, ledger["pack"])
    source = require_digest(release.with_name("clean-z.parquet"), ledger["output"])
    binding = read(pack)["inputs"]
    bucket = require_digest(data / HOLDOUT, binding["clean_z_buckets"])
    require_digest(data / ISOMERS / "meta.json", binding["clean_z_isomer_store"])
    # Negative physical row IDs are injected benchmark drawings, including the
    # truth. Membership in the real catalogue is enough to veto them.
    observed = queries.filter(~pl.col("qid").is_in(list(TRAINING_COPIES))).select(
        pl.col("qid").cast(pl.UInt32), "formula")
    real = (pl.scan_parquet(bucket).filter(pl.col("row") >= 0).select("qid", "ik14", "row")
            .join(observed.lazy(), on="qid", how="inner", validate="m:1"))
    scores = (pl.scan_parquet(source).select("qid", "ik14", "formula", "mkey", score="spec2fp")
              .filter(pl.col("score").is_finite() & ~pl.col("mkey").is_in(blocked.implode())
                      & pl.col("mkey").str.contains(r"^[A-Z]{14}$"))
              .join(real, on=["qid", "ik14", "formula"], how="inner", validate="1:1")
              .sort(["qid", "score", "mkey", "ik14", "row"], descending=[False, True, False, False, False])
              .unique(["qid", "mkey"], keep="first", maintain_order=True)
              .group_by("qid", maintain_order=True).head(CAP).collect())
    store = IsomerStore.open(data / ISOMERS, unmasked=True)
    physical = scores["row"].to_numpy()
    if not np.array_equal(scores["ik14"].to_numpy(), store.ik14[physical].astype(str)):
        raise ValueError("Spec2FP drawing rows refer to another isomer-store release")
    unique, reverse = np.unique(physical, return_inverse=True)
    drawings = np.asarray(store.smiles(unique), dtype=object)[reverse].tolist()
    actual = metric_keys(drawings, min(grant(), 2)).astype(str)
    if not np.array_equal(scores["mkey"].to_numpy(), actual):
        raise ValueError("Spec2FP score rows disagree with the exact competition key")
    candidates = (scores.with_columns(panel=pl.lit("clean_z"), source=pl.lit("db_spec2fp"),
                                     rank=pl.col("row").cum_count().over("qid").cast(pl.Int64),
                                     qid=pl.col("qid").cast(pl.Int64), smiles=pl.Series(drawings, dtype=pl.String),
                                     score=pl.col("score").cast(pl.Float64)).select(*SEEDS))
    return candidates, {"release": receipt.file_digest(release), "pack": ledger["pack"], "scores": ledger["output"],
                        "bucket": binding["clean_z_buckets"], "isomers": binding["clean_z_isomer_store"],
                        "selection": "archive Spec2FP v2 over physical same-formula DB rows; no injected rows"}


def clean_inputs(data: Path, blocked: pl.Series) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    original = data / C3
    root = load_seed_pools(original)
    queries = root.queries.filter(panel="clean_z")
    candidates = (root.seeds.filter((pl.col("panel") == "clean_z") & pl.col("seed_ok")
                                   & pl.col("source").is_in(list(CLEAN_SOURCES))
                                   & ~pl.col("mkey").is_in(blocked.implode()))
                  .select(*SEEDS).with_columns(pl.col("source").replace_strict(CLEAN_SOURCES)))
    candidates = _rerank(candidates)
    rerank, spec = _spec2fp(data, queries, blocked)
    binding = {"manifest": receipt.file_digest(original / "manifest.json"), "guard_keys": receipt.file_digest(
        original / "guard_keys.parquet"), "spec2fp": spec}
    return queries, pl.concat([candidates, rerank]), binding
