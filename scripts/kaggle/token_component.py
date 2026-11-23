"""The domain-token read as a release-train component (docs/briefs/2026-11-21/new-lines.md: qid u32, ik14, numeric
scores, S2o-nbL's 1,371,319 shortlist rows in order): the served inverse's six stage-2 scores (inv_, xe_ and joint_,
each mean and max) with every query's spectra read under qtof and under unknown; the "replace" set (`_rep`: qtof where
the query's own token is timstof, own elsewhere: what the kernel would serve if it conditioned timsTOF spectra as qtof);
and the board condition (`_pubts`: timstof for pub queries, own elsewhere: pub chemistry read as the board serves
Enveda's timsTOF spectra). Their "own" rows are the stored stage-2 columns themselves (`STAGE2`), so a replace arm leaves
every other query bit-identical to what stage 2 was fit on; the rescore's own differs from them by float noise.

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
STAGE2 = DATA / "tmp/anatomy_20261120/s2/cands.parquet"  # token_rescore.py's: S2o-nbL's rows, in its order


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
    queries = read_queries(DATA / "splits/queries.parquet").select(pl.col("qid").cast(pl.UInt32), "pool", "spectra")
    own = (queries.filter(pl.col("qid").is_in(s["qid"].unique().implode())).explode("spectra")
           .join(meta, left_on=pl.col("spectra").cast(pl.UInt32), right_on="row", how="left").group_by("qid")
           .agg(pub=(pl.col("pool") == "pub").first(), own_is_timstof=(pl.col("domain") == "timstof").all(),
                mixed=(pl.col("domain") == "timstof").any() & (pl.col("domain") != "timstof").any(),
                unmapped=pl.col("domain").is_null().any()))
    if own["unmapped"].any() or own.height != s["qid"].n_unique():
        raise SystemExit("a query's spectra are not all in the store")
    if own["mixed"].any():
        raise SystemExit(f"{int(own['mixed'].sum())} queries mix timstof with other domains: decide what replace means for them")
    own_ts = own.select("qid", "own_is_timstof", "pub")  # (pub queries mixing orbitrap, qtof and itft stay own)
    t = s.join(own_ts, on="qid", how="left", maintain_order="left")
    scores = [f"{k}_{a}" for k in ("inv", "xe", "joint") for a in ("mean", "max")]
    stored = pl.read_parquet(STAGE2, columns=["qid", "ik14", *scores])
    if not stored.select(pl.col("qid").cast(pl.UInt32), "ik14").equals(t.select("qid", "ik14")):
        raise SystemExit("the stored stage-2 rows are not the rescore's, in order")
    t = t.with_columns(stored.select(pl.col(c).cast(pl.Float32).alias(f"{c}_own") for c in scores))
    out = t.select(
        pl.col("qid").cast(pl.UInt32), "ik14",
        *(pl.col(f"{c}_{d}") for d in ("qtof", "unknown") for c in scores),
        *(pl.when("own_is_timstof").then(pl.col(f"{c}_qtof")).otherwise(pl.col(f"{c}_own")).alias(f"{c}_rep")
          for c in scores),
        *(pl.when("pub").then(pl.col(f"{c}_timstof")).otherwise(pl.col(f"{c}_own")).alias(f"{c}_pubts")
          for c in scores))
    assert out.height == 1_371_319 and out.select("qid", "ik14").is_unique().all()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "score.parquet"
    out.write_parquet(path)
    receipt = {"rows": out.height, "columns": out.columns[2:], "queries_own_timstof": int(own_ts["own_is_timstof"].sum()),
               "queries_pub": int(own_ts["pub"].sum()),
               "queries": own_ts.height, "inputs": {"scores": sha(args.token / "scores.parquet"), "stage2": sha(STAGE2)},
               "score_sha256": sha(path), "source": sha(Path(__file__))}
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    main()
