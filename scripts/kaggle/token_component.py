"""The domain-token read as a release-train component (docs/briefs/2026-11-21/new-lines.md: qid u32, ik14, numeric
scores, S2o-nbL's 1,371,319 shortlist rows in order): the served inverse's inv_mean/inv_max with every query's spectra
read under qtof and under unknown, and the "replace" pair (qtof where the query's own token is timstof, own elsewhere:
what the kernel would serve if it conditioned timsTOF spectra as qtof).

Strictness: the scores are W1's v3_frag, trained on the training split only, as the stored inv_* stage 2 already reads;
they read no reference, so the score copy is also the fit copy.

usage: token_component.py TOKEN_DIR OUT_DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

from casmi.queries import read_queries

DATA = Path("/home/marvin/Documents/repositories/casmi/data")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("token", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    s = pl.read_parquet(args.token / "scores.parquet")
    # A query's own token is its spectra's domain (the store's `domain`, `casmi.data.domains.instrument_domain` of the
    # instrument type, as the kernel conditions test spectra). Scores can't tell: own and timstof differ by float noise.
    # the store's rows are its spectrum ids (`SpectrumStore` indexes by position)
    meta = pl.read_parquet(DATA / "corpus/spectra_store/meta.parquet", columns=["domain"]).with_row_index("row")
    queries = read_queries(DATA / "splits/queries.parquet").select(pl.col("qid").cast(pl.UInt32), "spectra")
    own = (queries.filter(pl.col("qid").is_in(s["qid"].unique().implode())).explode("spectra")
           .join(meta, left_on=pl.col("spectra").cast(pl.UInt32), right_on="row", how="left").group_by("qid")
           .agg(own_is_timstof=(pl.col("domain") == "timstof").all(),
                mixed=(pl.col("domain") == "timstof").any() & (pl.col("domain") != "timstof").any(),
                unmapped=pl.col("domain").is_null().any()))
    if own["unmapped"].any() or own.height != s["qid"].n_unique():
        raise SystemExit("a query's spectra are not all in the store")
    if own["mixed"].any():
        raise SystemExit(f"{int(own['mixed'].sum())} queries mix timstof with other domains: decide what replace means for them")
    own_ts = own.select("qid", "own_is_timstof")  # (pub queries mixing orbitrap, qtof and itft stay own)
    t = s.join(own_ts, on="qid", how="left", maintain_order="left")
    out = t.select(
        pl.col("qid").cast(pl.UInt32), "ik14",
        *(pl.col(f"inv_{a}_{d}").alias(f"inv_{a}_{d}") for d in ("qtof", "unknown") for a in ("mean", "max")),
        *(pl.when("own_is_timstof").then(pl.col(f"inv_{a}_qtof")).otherwise(pl.col(f"inv_{a}_own")).alias(f"inv_{a}_rep")
          for a in ("mean", "max")))
    assert out.height == 1_371_319 and out.select("qid", "ik14").is_unique().all()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "score.parquet"
    out.write_parquet(path)
    receipt = {"rows": out.height, "columns": out.columns[2:], "queries_own_timstof": int(own_ts["own_is_timstof"].sum()),
               "queries": own_ts.height, "inputs": {"scores": sha(args.token / "scores.parquet")},
               "score_sha256": sha(path), "source": sha(Path(__file__))}
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    main()
