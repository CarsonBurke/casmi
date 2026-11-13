"""Per-query offline out-of-fold MRR@25 terms of the LB-scored systems, with the truth's attributes, for the
stratum search of `strata.py` (CPU; existing OOF scores only).

Systems (each the out-of-fold score of the exact production fit an LB entry served, as-is lists, expected ties):
  W1      eval_v2g ranked_v3frag_g_s2 (v3_frag inverse, no env prior; the submitted overlay's ranker_s2)
  A3      a3_artifact ranked_mined8x_g_s2_env_fit (mined8x inverse + env prior; the A3 release's ranker_s2)
  P6      lb_diag oof_scores s_full (the P6 PoE release, held-out folds) on the A3 shortlist
  RFX2    stage2_repair rf_lme_dppm_ext2 PoE artifact, each query scored by its held-out fold member, on the A3
          shortlist with its extended curated flags; checked against the study's saved out-of-fold RR
and for attribution W1E (W1's stack + env prior, ranked_v3frag_g_s2_env), W1bag and A3bag (8-fit bags).

Truth attributes: pool, class, real database membership and PubChem literature of the truth structure
(`data/db/structures.parquet`, also for C3, whose truths the simulation removes from the candidate databases),
RDKit NP-likeness of the truth, the truth's within-query env-prior (`env_np`) percentile in the A3 shortlist, the
query spectra's majority library / instrument domain / ion mode, and nearest-training-structure similarity.

Writes <out>/per_query.parquet.
"""

from __future__ import annotations

import argparse
import gzip
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDConfig

from casmi.eval.report import NON_NP_SHARE, reciprocal_ranks
from casmi.poe import load_ranker
from casmi.queries import read_queries
from casmi.rank import as_non_np

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "data/eval_v2g"
SHORT = ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"
FOLDS = ROOT / "data/tmp/repair_top_20261025/gate/fold_map.parquet"
REPAIR = ROOT / "data/tmp/stage2_repair_20261108"
RANKED = {"W1": G / "ranked_v3frag_g_s2.parquet",
          "A3": ROOT / "data/tmp/a3_artifact_20261025/ranked_mined8x_g_s2_env_fit.parquet",
          "W1E": G / "ranked_v3frag_g_s2_env.parquet",
          "W1bag": G / "ranked_v3_frag_s2_readout_bag8.parquet"}


def rr(t: pl.DataFrame, score: str) -> pl.DataFrame:
    """(qid, rr) as-is MRR@25 term with expected ties; queries without a truth row are absent (RR 0)."""
    return reciprocal_ranks(t.select("qid", "is_true", pl.col(score).alias("s")), "s", ties="expected")


def ranked(name: str) -> pl.DataFrame:
    t = pl.read_parquet(RANKED[name], columns=["qid", "is_true", "rank_score"])
    return rr(t, "rank_score").rename({"rr": name})


def poe_held_out(rows: pl.DataFrame, path: Path, folds: pl.DataFrame) -> np.ndarray:
    """Each row's score by the PoE fold member that held its query out."""
    model = load_ranker(path)
    fold = rows.select("qid").join(folds, on="qid", how="left", maintain_order="left")["fold"].to_numpy()
    out = np.full(rows.height, np.nan)
    for k in range(5):
        idx = np.flatnonzero(fold == k)
        part = rows[idx]
        scored = model.score_candidates(part.select(model.required_columns), fold=k)
        out[idx] = part.select("qid", "ik14").join(scored, on=["qid", "ik14"], how="left", validate="1:1",
                                                    maintain_order="left")["poe_score"].to_numpy()
    if np.isnan(out).any():
        raise ValueError(f"{path}: unscored rows")
    return out


def short_systems(q: pl.DataFrame) -> pl.DataFrame:
    folds = pl.read_parquet(FOLDS).select(pl.col("qid").cast(pl.UInt32), pl.col("fold").cast(pl.Int8))
    t = (pl.read_parquet(SHORT).join(pl.read_parquet(REPAIR / "ext_flags.parquet"), on=["qid", "ik14"], how="left",
                                     validate="1:1", maintain_order="left")
         .join(pl.read_parquet(ROOT / "data/tmp/lb_diag_20261108/oof_scores.parquet"), on=["qid", "ik14"],
               how="left", validate="1:1", maintain_order="left"))
    t = t.with_columns(pl.Series("rfx2", poe_held_out(t, REPAIR / "artifacts_current/rf_lme_dppm_ext2", folds)))
    cleared = as_non_np(t)
    t = t.with_columns(pl.Series("rfx2_c", poe_held_out(cleared, REPAIR / "artifacts_current/rf_lme_dppm_ext2", folds)))
    out = q.select("qid")
    for name, col in (("A3bag", "rank_score"), ("P6", "s_full"), ("RFX2", "rfx2"), ("RFX2_c", "rfx2_c")):
        out = out.join(rr(t, col).rename({"rr": name}), on="qid", how="left")
    out = out.with_columns(pl.exclude("qid").fill_null(0.0))
    # Parity: the study's saved RR mixes the cleared list in for member (C1/C2) queries only.
    member = q.select(pl.col("cls") != "C3")["cls"].to_numpy()
    mixed = np.where(member, (1 - NON_NP_SHARE) * out["RFX2"].to_numpy() + NON_NP_SHARE * out["RFX2_c"].to_numpy(),
                     out["RFX2"].to_numpy())
    saved = np.load(REPAIR / "rf_lme_dppm_ext2_oof_0.03.npy")
    gap = float(np.abs(mixed - saved).max())
    print(f"RFX2 parity with the study's out-of-fold RR: max |diff| {gap:.2e}", flush=True)
    if gap > 1e-6:
        raise ValueError("rf_lme_dppm_ext2 held-out scores do not reproduce the study's out-of-fold RR")
    # The shortlist's env-prior percentile of the truth within its query.
    env = (t.with_columns(pct=(pl.col("env_np").rank("average").over("qid") - 1) / (pl.len().over("qid") - 1))
           .filter("is_true").group_by("qid").agg(pl.col("pct").max().alias("truth_env_pct")))
    return out.drop("RFX2_c").join(env, on="qid", how="left")


def np_likeness(smiles: list[str]) -> list[float | None]:
    sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
    import npscorer

    with gzip.open(os.path.join(RDConfig.RDContribDir, "NP_Score", "publicnp.model.gz"), "rb") as f:
        model = pickle.load(f)
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        out.append(None if mol is None else npscorer.scoreMol(mol, model))
    return out


def attributes() -> pl.DataFrame:
    q = read_queries(ROOT / "data/splits/queries.parquet").filter(pl.col("qid") != 910).sort("qid")
    db = pl.read_parquet(ROOT / "data/db/structures.parquet",
                         columns=["ik14", "in_pubchem", "in_coconut", "in_lotus", "pc_literature"])
    db = db.group_by("ik14").agg(pl.col("in_pubchem", "in_coconut", "in_lotus").any(), pl.col("pc_literature").max())
    meta = pl.read_parquet(ROOT / "data/corpus/spectra_store/meta.parquet", columns=["lib", "domain", "mode"])
    spec = q.select("qid", "spectra").explode("spectra", empty_as_null=False)
    spec = spec.with_columns(meta[spec["spectra"].to_numpy()].get_columns())

    def majority(col: str) -> pl.DataFrame:
        return (spec.group_by("qid", col).len().sort("qid", "len", col, descending=[False, True, False])
                .group_by("qid", maintain_order=True).first().select("qid", col))

    novelty = pl.read_parquet(ROOT / "data/tmp/novelty_inverse_20261025/truth_novelty.parquet",
                              columns=["qid", "maxsim_train", "wh"]).cast({"qid": pl.UInt32})
    out = (q.select("qid", "pool", "cls", "key", "smiles")
           .join(db, left_on="key", right_on="ik14", how="left")
           .with_columns(pl.col("in_pubchem", "in_coconut", "in_lotus").fill_null(False))
           .join(majority("lib"), on="qid").join(majority("domain"), on="qid").join(majority("mode"), on="qid")
           .join(novelty, on="qid", how="left"))
    return out.with_columns(pl.Series("np_score", np_likeness(out["smiles"].to_list()), pl.Float64))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    q = attributes()
    print(f"attributes: {q.height} queries", flush=True)
    q = q.join(short_systems(q), on="qid", how="left")
    for name in RANKED:
        q = q.join(ranked(name), on="qid", how="left").with_columns(pl.col(name).fill_null(0.0))
        print(f"ranked {name}", flush=True)
    check = pl.read_parquet(ROOT / "data/tmp/lb_diag_20261108/oof_query_rr.parquet", columns=["qid", "A3", "P6full"])
    c = q.join(check.rename({"A3": "judge_A3"}), on="qid")
    print(f"A3bag vs judge A3 max |diff| {(c['A3bag'] - c['judge_A3']).abs().max():.2e}; "
          f"P6 vs judge P6full {(c['P6'] - c['P6full']).abs().max():.2e}", flush=True)
    q.drop("spectra", strict=False).write_parquet(args.out / "per_query.parquet")
    print(q.select("W1", "A3", "P6", "RFX2", "W1E", "W1bag", "A3bag").mean(), flush=True)


if __name__ == "__main__":
    main()
