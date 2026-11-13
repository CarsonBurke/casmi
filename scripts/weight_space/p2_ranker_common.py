"""Shared paths and helpers for the phase-2 ranker study (A3 stage 1 / stage 2 LightGBM, single fit 0).

Run with the frozen W1 tree first on the path (it is the code that fitted A3's boosters):
    PYTHONPATH=data/tmp/fcp_transfer_v3/w1_source/src:. uv run python -m scripts.weight_space.p2_ranker_<x>
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/weight_space_20261108/phase2/ranker"
POOL = ROOT / "data/eval_v2g/pool.parquet"
P1 = ROOT / "data/tmp/w2_p1_20261022"
A3 = ROOT / "data/tmp/a3_artifact_20261025"
STAGE1 = P1 / "ranked_mined8x_hn_nosid_g.parquet"          # A3 guided stage 1 OOF (all pool rows)
STAGE1_MODEL = P1 / "models/ranker_mined8x_hn_nosid_g"     # its fold boosters
STAGE2 = A3 / "ranked_mined8x_g_s2_env_fit.parquet"         # A3 stage 2 fit 0 OOF (headline 0.5624)
STAGE2_MODEL = A3 / "models/ranker_mined8x_g_s2_env"        # fit 0's fold boosters (production)
BAG = P1 / "ranked_mined8x_g_s2_env_bag8.parquet"           # A3 8-fit bag OOF
SHORT = ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"   # A3 shortlist with every input column
FOLDS = ROOT / "data/tmp/repair_top_20261025/gate/fold_map.parquet"
QUERIES = ROOT / "data/tmp/novelty_inverse_20261025/truth_novelty.parquet"
NON_NP_SHARE = 0.22
LB_MIX = {"C1": 0.20, "C2": 0.61, "C3": 0.19}
MAX_RANK = 25


def queries() -> pl.DataFrame:
    q = pl.read_parquet(QUERIES).with_columns(pl.col("wh").fill_null(0.0))
    return q.join(pl.read_parquet(FOLDS), on="qid", how="left").sort("qid")


def lb_weights(q: pl.DataFrame) -> np.ndarray:
    """wh rescaled so the classes carry the LB calibration mix (as casmi.studies.poe.lb_mix)."""
    share = pl.col("wh").sum().over("cls") / pl.col("wh").sum()
    target = pl.col("cls").replace_strict(LB_MIX, return_dtype=pl.Float64)
    return q.select((pl.col("wh") * target / share).fill_nan(0.0))["wh"].to_numpy()


def family(f: str) -> str:
    """Feature family of a stage-2 LightGBM feature name (casmi.rank.features)."""
    b = f
    for p in ("ens_",):
        b = b.removeprefix(p)
    if b.startswith(("inv_mean", "inv_max")):
        return "inv_retrieval"
    if b.startswith(("xe_", "joint_")):
        return "inv_cross"
    if b.startswith("fwd_readout") or b.startswith("comb_readout"):
        return "fwd_readout"
    if b.startswith("fwd_"):
        return "fwd_ll"
    if b.startswith("env_"):
        return "env_prior"
    if b.startswith("lib_"):
        return "library"
    if b.startswith(("ana_", "tana_")):
        return "analog"
    if b.startswith(("prior", "log_pc_", "np_likeness", "log_coconut", "log_lotus", "pathway_")):
        return "db_prior"
    if b in ("in_pubchem", "in_coconut", "in_lotus", "in_library"):
        return "db_flags"
    if b.startswith(("generated", "guided", "n_routes", "edit_kind", "log_seed", "seed_", "log_guided")) or b.endswith("_np"):
        return "generation"
    if b in ("ppm", "abs_ppm"):
        return "mass"
    if b.startswith(("n_cands", "n_formulas", "query_mass", "spec_")):
        return "query_const"
    if b.startswith("formula_"):
        return "formula_comp"
    return "other"


def rr_mid(better: np.ndarray, tied: np.ndarray) -> np.ndarray:
    r = 1 + better + 0.5 * tied
    return np.where(r <= MAX_RANK, 1.0 / r, 0.0)


def truth_ranks(t: pl.DataFrame, score: str) -> pl.DataFrame:
    """(qid, better, tied) of the best-scored true row per query (other true rows never count)."""
    s = pl.col(score).cast(pl.Float64).fill_nan(None).fill_null(-float("inf"))
    st = t.select("qid", "is_true", s.alias("s"))
    best = st.filter(pl.col("is_true")).group_by("qid").agg(pl.col("s").max().alias("st"))
    return (st.filter(~pl.col("is_true")).join(best, on="qid", how="right")
            .group_by("qid").agg(better=(pl.col("s") > pl.col("st")).sum(), tied=(pl.col("s") == pl.col("st")).sum())
            .with_columns(pl.col("better").fill_null(0), pl.col("tied").fill_null(0)))
