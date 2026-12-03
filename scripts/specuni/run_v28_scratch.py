"""End-to-end pipeline for `SpecUni v28-ScratchHead1-Physics` — breaking the `0.999` Head-1 `ll_fwd` monoculture.

Every previous strong `SpecUni` model (`data10x_v1`, `data10x_v3`, `v19`, `v21`, `v23`, `v25`, `v26`)
warm-started `forward_v5` from `runs/forward/v5-physics-v3/ema_fixed.pt` (`seed=2603`, `absence_weight=0.15`,
`grass_tau=0.0005`), causing `ll_fwd` correlation `0.9991` (H1) / `0.9985` (NP500).

`v28-ScratchHead1-Physics` builds a genuinely orthogonal, full-strength second `SpecUni` basin with
ZERO `V5_CKPT` weights:
  1. `stage1_fwd`: Train a brand-new `ForwardPhysicsV5` (`runs/forward/v5-scratch-v28/ema_fixed.pt`)
     100% FROM SCRATCH (`seed=7777`, independent 12-epoch shuffle = 19.2M V4-clean scan views,
     `absence_weight=0.35`, `grass_tau=0.003`, `domain_weights=timstof:0.55,orbitrap:1.35,qtof:1.65,itft:1.35`,
     `frag_cascade_dag=False`, `no_ce_quadrature=True`, `learned_stepped_weights=True`, `ce_noise_summary=True`,
     `energy_before_hidden=True`, `ce_param_temp=4.0`).
  2. `stage1_specuni`: Adapt the scratch Head-1 jointly with `LatentCEEstimator` (`ce_drop_prob=0.45`,
     `ce_aux_weight=0.10`) + `SpecDenoise ABC` + `use_bilat_unmatched=True` on `10xData`
     (`4,000` steps `B=8, K=20, S=4`, `80%` V4Expanded `min_same_formula=0` / `20%` S3, `d_cross=256`,
     `--v5-run-dir runs/forward/v5-scratch-v28`) -> `runs/specuni/v28_scratch_stage1/ema_stage2a.pt`.
  3. `check_head1`: Score `v28_scratch_stage1` Head-1 `ll_fwd` on `H1-k128` & `NP500-k128` vs
     `v26_physics_sev2_pf3` (reporting solo MRR, `0.5/0.5` Head-1 blend MRR, global Pearson `r`,
     and within-query centered Pearson `r`).
  4. `stage2a`: `8,000` steps `100%` S3 (proven generalization optimum in `v27`) with frozen scratch
     Head-1 (`217/217` bit-identical `forward_v5` + `10/10` warm `latent_ce_est`) + winning `v26`
     physics recipe (`use_bilat_unmatched=True`, `use_frag_tree_pair_bias=True`,
     `use_peak_residual_duel=True`, `use_zeroce_multice_head1=False`, `ce_drop_prob=0.45`,
     `SpecDenoise ABC`, `seed=7777`) -> `runs/specuni/v28_scratch_v26_stage2a/ema_stage2a.pt`.
  5. `stage2b`: `6` epochs `SpecEmbed-ANN v2` 406k Stage-2b (`PF3 g8`, `--c1-min-prob 0.70`,
     `--sg-perm-weight 0.0`, `--analog-zero-mean-weight 0.01`, reusing
     `data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/` and `data/tmp/specuni_stage2b_pf3_cache/`)
     -> `runs/specuni/v28_scratch_v26_sev2_pf3/ema_stage2b.pt`.
  6. `eval`: Full 5-panel eager eval (`W1`, `NP500`, `H1`, `SwapGuard`, `TTA`), Zero-CE diagnostic
     (`H1-ZeroCE`, `NP500-ZeroCE`), paired 5,000-draw family-cluster bootstraps, pairwise global &
     within-query correlations (`ll_fwd`, `r_cross`, `s_duel`, `rag`, `score`), and 2/3/4-model blends
     with `v26_physics_sev2_pf3`, `data10x_v1_sev2_pf3`, `v21_sev2_pf3`, and `v7_arch_sev2_pf3`.

NEVER touches sealed `H2` (`data/splits/h2_frozen_20261127/`). ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

_HERE = Path(__file__).resolve().parents[2]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from casmi.isoformer.c1_sidecar import C1CandidateStore  # noqa: E402
from casmi.specuni.config import SpecUniConfig  # noqa: E402
from casmi.specuni.data import ROOT  # noqa: E402
from casmi.specuni.eval import (  # noqa: E402
    _eval_rag_swapguard,
    _resolve_panel_sidecar,
    mrr25_denom,
    mrr25_per_query,
    paired_family_bootstrap,
    score_specuni_panel,
)
from casmi.specuni.eval import main as eval_main  # noqa: E402
from casmi.specuni.model import SpecUni  # noqa: E402
from casmi.specuni.train import main as train_main  # noqa: E402
from casmi.treecross.rag import LibrarySidecar  # noqa: E402
from scripts.specuni.run_v27_physics12k import (  # noqa: E402
    DEFAULT_PF3_CACHE_DIR,
    DEFAULT_SEV2_SIDECAR_ROOT,
    _assert_inputs_present,
    _drift_and_spike_audit,
    _inspect_stage2a_diagnostics,
    _paired_comparison,
    _per_head_breakdown,
    _score_sev2_ref_panels,
)

DATA = ROOT / "data"
RUNS = ROOT / "runs"


def _pairwise_corr_stats(dfa: pl.DataFrame, dfb: pl.DataFrame, col: str) -> dict | None:
    """Compute both global and within-query centered Pearson correlation on matching `(bag_id, row)`."""
    if col not in dfa.columns or col not in dfb.columns:
        return None
    j = (
        dfa.select("bag_id", "row", pl.col(col).alias("_a"))
        .join(dfb.select("bag_id", "row", pl.col(col).alias("_b")), on=["bag_id", "row"], how="inner")
        .filter(pl.col("_a").is_finite() & pl.col("_b").is_finite())
    )
    if j.height < 3:
        return None
    a = j["_a"].to_numpy().astype(np.float64)
    b = j["_b"].to_numpy().astype(np.float64)
    r_glob = float(np.corrcoef(a, b)[0, 1]) if (np.std(a) > 1e-12 and np.std(b) > 1e-12) else float("nan")
    jc = j.with_columns(
        (pl.col("_a") - pl.col("_a").mean().over("bag_id")).alias("_ac"),
        (pl.col("_b") - pl.col("_b").mean().over("bag_id")).alias("_bc"),
    )
    ac = jc["_ac"].to_numpy().astype(np.float64)
    bc = jc["_bc"].to_numpy().astype(np.float64)
    r_wq = float(np.corrcoef(ac, bc)[0, 1]) if (np.std(ac) > 1e-12 and np.std(bc) > 1e-12) else float("nan")
    return {
        "global_r": round(r_glob, 5),
        "within_query_r": round(r_wq, 5),
        "n_rows": int(j.height),
    }


def _check_head1_orthogonality(
    s1_ckpt: Path,
    ref_ckpt: Path,
    out_dir: Path,
    device: torch.device,
) -> dict:
    """Score Stage-1 scratch Head-1 vs reference `v26_physics_sev2_pf3` on H1-k128 and NP500-k128."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    panels = (
        ("h1", DATA / "tmp/iso_rag_20261125/wide-donors/h1-k128-input", DATA / "tmp/iso_unified_20261124/eval/h1-k128"),
        ("np500", DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input", DATA / "tmp/iso_unified_20261124/eval/np500-k128"),
    )
    scored: dict[str, dict[str, pl.DataFrame]] = {"v28_s1": {}, "v26_sev2": {}}
    panel_meta: dict[str, tuple[int, pl.DataFrame]] = {}

    for pname, p_in, p_ev in panels:
        lbl_b = pl.read_parquet(p_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        lbl_c = pl.read_parquet(p_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        p_ids = lbl_b["bag_id"].implode()
        qdf = pl.read_parquet(p_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
        cdf = (
            pl.read_parquet(p_in / "lists_s3.parquet")
            .filter(pl.col("bag_id").is_in(p_ids))
            .join(lbl_c, on=["bag_id", "qid", "ik14"], how="left")
            .with_columns(pl.col("is_true").fill_null(False))
        )
        fam_col = "truth_key" if "truth_key" in lbl_b.columns else "bag_id"
        q_order = lbl_b.select("bag_id", pl.col(fam_col).alias("_fam"))
        panel_meta[pname] = (lbl_b.height, q_order)

        for tag, ck_path in (("v28_s1", s1_ckpt), ("v26_sev2", ref_ckpt)):
            pq = out_dir / f"{tag}_{pname}.parquet"
            if pq.is_file():
                scored[tag][pname] = pl.read_parquet(pq)
                continue
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            cfg = SpecUniConfig(**ck["config"])
            m = SpecUni(cfg)
            m.load_state_dict(ck["model"], strict=True)
            m.to(device).eval()
            dmode = str(getattr(cfg, "denoise_mode", "raw"))
            df = score_specuni_panel(
                m, qdf, cdf, p_in / "read-table/spectra", p_in / "read-table/packed",
                device, id_col="bag_id", batch_queries=1, library_sidecar=None, c1_store=None,
                use_tta=False, denoise_mode=dmode,
            )
            df.write_parquet(pq)
            scored[tag][pname] = df
            del m
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    rep: dict = {"s1_ckpt": str(s1_ckpt), "ref_ckpt": str(ref_ckpt), "panels": {}}
    for pname, (n_q, q_order) in panel_meta.items():
        da = scored["v28_s1"][pname]
        db = scored["v26_sev2"][pname]
        j = da.select("bag_id", "row", "is_true", pl.col("specuni_ll_fwd").alias("_a")).join(
            db.select("bag_id", "row", pl.col("specuni_ll_fwd").alias("_b")), on=["bag_id", "row"], how="inner"
        )
        # Raw 0.5/0.5 and z-scored 0.5/0.5 Head-1 blends
        jb = j.with_columns(
            (0.5 * pl.col("_a") + 0.5 * pl.col("_b")).alias("_blend_raw"),
            (
                0.5 * (pl.col("_a") - pl.col("_a").mean().over("bag_id")) / pl.col("_a").std().over("bag_id").clip(lower_bound=1e-6)
                + 0.5 * (pl.col("_b") - pl.col("_b").mean().over("bag_id")) / pl.col("_b").std().over("bag_id").clip(lower_bound=1e-6)
            ).alias("_blend_z"),
        )
        mrr_a = mrr25_denom(jb, "bag_id", "is_true", "_a", n_q)
        mrr_b = mrr25_denom(jb, "bag_id", "is_true", "_b", n_q)
        mrr_raw = mrr25_denom(jb, "bag_id", "is_true", "_blend_raw", n_q)
        mrr_z = mrr25_denom(jb, "bag_id", "is_true", "_blend_z", n_q)

        def _align(df_: pl.DataFrame, c_: str, qo_: pl.DataFrame = q_order) -> np.ndarray:
            pq_ = mrr25_per_query(df_, "bag_id", "is_true", c_)
            return qo_.join(pq_, on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()

        fams = q_order["_fam"].to_numpy()
        rep["panels"][pname] = {
            "n_queries": n_q,
            "v28_s1_ll_fwd_mrr25": round(mrr_a, 5),
            "v26_sev2_ll_fwd_mrr25": round(mrr_b, 5),
            "blend_50_50_raw_mrr25": round(mrr_raw, 5),
            "blend_50_50_zscore_mrr25": round(mrr_z, 5),
            "corr_ll_fwd": _pairwise_corr_stats(da, db, "specuni_ll_fwd"),
            "bootstrap_v28_vs_v26": paired_family_bootstrap(_align(jb, "_a"), _align(jb, "_b"), fams),
            "bootstrap_blend_z_vs_v26": paired_family_bootstrap(_align(jb, "_blend_z"), _align(jb, "_b"), fams),
            "n_nan_v28": int(da["specuni_ll_fwd"].is_nan().sum()),
        }
    rep["elapsed_s"] = round(time.monotonic() - t0, 1)
    return rep


def _diversity_and_blends_v28(eval_dir: Path, refs: dict[str, Path], c1_cache_dir: Path) -> dict:
    """Compute equal-weight & z-scored blends across H1, NP500, and W1, paired bootstraps, and global+within-query corr."""
    from scripts.w1_autopsy.inputs import load as load_w1
    from scripts.w1_autopsy.report import rank as rank_w1

    out: dict = {"blends": {}, "paired_blend_bootstraps": {}, "pairwise_corr": {}}
    np_ev_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet").filter(
        pl.col("variant") == "primary"
    )
    h1_ev_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet").filter(
        pl.col("variant") == "primary"
    )
    np_q_order = np_ev_b.select("bag_id", pl.col("truth_key" if "truth_key" in np_ev_b.columns else "bag_id").alias("_fam"))
    h1_q_order = h1_ev_b.select("bag_id", pl.col("truth_key" if "truth_key" in h1_ev_b.columns else "bag_id").alias("_fam"))

    pack = load_w1(DATA, include_v3=True)
    w1_c1_df = pl.read_parquet(c1_cache_dir / "w1_c1_scores.parquet")
    strict_q = pack.queries.filter("guarded")
    truth_in_ca_bags = set(
        w1_c1_df.join(strict_q.select("bag_id", key=pl.col("truth_key")), on=["bag_id", "key"], how="inner")
        .select("bag_id")
        .unique()["bag_id"]
        .to_list()
    )

    def _blend_df(fname: str, dirs: list[Path], col: str = "specuni_rag", *, zscore: bool = False) -> pl.DataFrame | None:
        dfs = []
        for d in dirs:
            fp = d / fname
            if not fp.is_file():
                return None
            df = pl.read_parquet(fp)
            if col not in df.columns:
                return None
            dfs.append(df)
        key_cols = ["bag_id", "row"]
        keep0 = key_cols + (["is_true"] if "is_true" in dfs[0].columns else []) + (["ik14"] if "ik14" in dfs[0].columns else [])
        s0 = pl.col(col)
        if zscore:
            s0 = (s0 - pl.col(col).mean().over("bag_id")) / pl.col(col).std().over("bag_id").clip(lower_bound=1e-6)
        base = dfs[0].select(*keep0, s0.alias("_s0"))
        for i, df in enumerate(dfs[1:], start=1):
            si = pl.col(col)
            if zscore:
                si = (si - pl.col(col).mean().over("bag_id")) / pl.col(col).std().over("bag_id").clip(lower_bound=1e-6)
            base = base.join(df.select(*key_cols, si.alias(f"_s{i}")), on=key_cols, how="inner")
        expr = sum(pl.col(f"_s{i}") for i in range(len(dfs))) / float(len(dfs))
        return base.with_columns(expr.alias("_ens"))

    def _align_mrr(df: pl.DataFrame, col: str, q_order: pl.DataFrame) -> np.ndarray:
        pq = mrr25_per_query(df, "bag_id", "is_true", col)
        return q_order.join(pq, on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()

    def _w1_slices(df_sc: pl.DataFrame, col: str) -> tuple[dict, pl.DataFrame]:
        agg = df_sc.group_by(["bag_id", "ik14"]).agg(pl.col(col).max().alias("_sc"))
        df = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
        per = rank_w1(pack.queries, df, ("_sc",)).filter("guarded").sort("bag_id")
        masks = {
            "strict_2736": np.ones(per.height, dtype=bool),
            "disj_1713": (~per["any_candidate_identity_donor"]).to_numpy(),
            "envnp": (per["pool"] == "np").to_numpy(),
            "C1_175": (per["cls"] == "C1").to_numpy(),
            "C2_1420": (per["cls"] == "C2").to_numpy(),
            "C3_1141": (per["cls"] == "C3").to_numpy(),
            "truth_in_ca": np.array([int(b) in truth_in_ca_bags for b in per["bag_id"].to_list()], dtype=bool),
            "e180": (per["pool"] == "e180").to_numpy(),
        }
        scores = {}
        for k, m in masks.items():
            arr = per["_sc"].to_numpy()[m]
            scores[k] = round(float(arr.mean()), 5)
            if k in ("strict_2736", "envnp", "truth_in_ca"):
                scores[f"{k}_t1"] = round(float((arr == 1.0).mean()), 5)
        return scores, per

    all_dirs = {"v28_sev2": eval_dir, **refs}
    combos: list[tuple[str, list[str]]] = [
        ("v28_sev2", ["v28_sev2"]),
        ("v26_sev2", ["v26_sev2"]),
        ("d10x1_sev2", ["d10x1_sev2"]),
        ("v7_sev2", ["v7_sev2"]),
        ("v28+v26", ["v28_sev2", "v26_sev2"]),
        ("v28+d10x1", ["v28_sev2", "d10x1_sev2"]),
        ("v28+v7", ["v28_sev2", "v7_sev2"]),
        ("v26+d10x1", ["v26_sev2", "d10x1_sev2"]),
        ("v26+v7", ["v26_sev2", "v7_sev2"]),
        ("v28+v26+d10x1", ["v28_sev2", "v26_sev2", "d10x1_sev2"]),
        ("v28+v26+v7", ["v28_sev2", "v26_sev2", "v7_sev2"]),
        ("v26+d10x1+v7", ["v26_sev2", "d10x1_sev2", "v7_sev2"]),
        ("v28+v26+d10x1+v7", ["v28_sev2", "v26_sev2", "d10x1_sev2", "v7_sev2"]),
    ]

    per_cache: dict[str, dict[str, np.ndarray]] = {}
    w1_per_cache: dict[str, pl.DataFrame] = {}
    for cname, keys in combos:
        dirs = [all_dirs[k] for k in keys if k in all_dirs and all_dirs[k].is_dir()]
        if len(dirs) != len(keys):
            continue
        rec: dict = {}
        per_cache[cname] = {}
        for pname, fname, q_ord in (
            ("h1_rag", "h1_k128.parquet", h1_q_order),
            ("np500_rag", "np500_k128.parquet", np_q_order),
        ):
            bdf = _blend_df(fname, dirs, "specuni_rag", zscore=False)
            if bdf is not None:
                arr = _align_mrr(bdf, "_ens", q_ord)
                rec[pname] = round(float(arr.mean()), 5)
                per_cache[cname][pname] = arr
            bdf_z = _blend_df(fname, dirs, "specuni_rag", zscore=True)
            if bdf_z is not None and len(dirs) > 1:
                rec[f"{pname}_zscore"] = round(float(_align_mrr(bdf_z, "_ens", q_ord).mean()), 5)
            bdf_nr = _blend_df(fname, dirs, "specuni_score", zscore=False)
            if bdf_nr is not None:
                rec[pname.replace("_rag", "_norag")] = round(float(_align_mrr(bdf_nr, "_ens", q_ord).mean()), 5)
            bdf_fwd = _blend_df(fname, dirs, "specuni_ll_fwd", zscore=True)
            if bdf_fwd is not None and len(dirs) > 1:
                rec[pname.replace("_rag", "_ll_fwd_z")] = round(float(_align_mrr(bdf_fwd, "_ens", q_ord).mean()), 5)
        w1_b = _blend_df("w1.parquet", dirs, "specuni_rag", zscore=False)
        if w1_b is not None:
            w1_sc, w1_per = _w1_slices(w1_b, "_ens")
            rec["w1_rag"] = w1_sc
            w1_per_cache[cname] = w1_per
        out["blends"][cname] = rec

    for label, a_k, b_k in (
        ("v28+v26_vs_v26", "v28+v26", "v26_sev2"),
        ("v28+v26+d10x1_vs_v26+d10x1", "v28+v26+d10x1", "v26+d10x1"),
        ("v28+v26+d10x1+v7_vs_v26+d10x1+v7", "v28+v26+d10x1+v7", "v26+d10x1+v7"),
    ):
        if a_k not in per_cache or b_k not in per_cache:
            continue
        bp: dict = {}
        for pname, q_ord in (("h1_rag", h1_q_order), ("np500_rag", np_q_order)):
            if pname in per_cache[a_k] and pname in per_cache[b_k]:
                bp[pname] = paired_family_bootstrap(per_cache[a_k][pname], per_cache[b_k][pname], q_ord["_fam"].to_numpy())
        if a_k in w1_per_cache and b_k in w1_per_cache:
            pa, pb = w1_per_cache[a_k], w1_per_cache[b_k]
            fams = pa["truth_key"].to_numpy()
            bp["w1_strict_2736"] = paired_family_bootstrap(pa["_sc"].to_numpy(), pb["_sc"].to_numpy(), fams)
            disj = (~pa["any_candidate_identity_donor"]).to_numpy()
            bp["w1_disj_1713"] = paired_family_bootstrap(pa["_sc"].to_numpy()[disj], pb["_sc"].to_numpy()[disj], fams[disj])
            envnp = (pa["pool"] == "np").to_numpy()
            bp["w1_envnp"] = paired_family_bootstrap(pa["_sc"].to_numpy()[envnp], pb["_sc"].to_numpy()[envnp], fams[envnp])
        out["paired_blend_bootstraps"][label] = bp

    for label, ka, kb in (
        ("v28_vs_v26", "v28_sev2", "v26_sev2"),
        ("v28_vs_d10x1", "v28_sev2", "d10x1_sev2"),
        ("v28_vs_v7", "v28_sev2", "v7_sev2"),
        ("v26_vs_d10x1", "v26_sev2", "d10x1_sev2"),
        ("v26_vs_v7", "v26_sev2", "v7_sev2"),
    ):
        if ka not in all_dirs or kb not in all_dirs:
            continue
        da, db = all_dirs[ka], all_dirs[kb]
        if not (da.is_dir() and db.is_dir()):
            continue
        crec: dict = {}
        for pname, fname in (("h1", "h1_k128.parquet"), ("np500", "np500_k128.parquet")):
            fa, fb = da / fname, db / fname
            if not (fa.is_file() and fb.is_file()):
                continue
            dfa, dfb = pl.read_parquet(fa), pl.read_parquet(fb)
            p_corr: dict = {}
            for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel"):
                st = _pairwise_corr_stats(dfa, dfb, col)
                if st is not None:
                    p_corr[col] = st
            crec[pname] = p_corr
        out["pairwise_corr"][label] = crec
    return out


def _run_zeroce_diagnostic_v28(
    v28_ckpt: Path,
    v28_eval_dir: Path,
    ref_specs: list[tuple[str, Path, Path]],
    sidecar_root: Path,
    c1_cache_dir: Path,
    c1_min_prob: float,
    out_dir: Path,
    device: torch.device,
) -> dict:
    """Evaluate H1-ZeroCE and NP500-ZeroCE (query CE=NaN) + 2-model `v28+v26` Zero-CE blend."""
    t_z0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    panels: dict[str, dict] = {}
    for pname, in_sub, ev_sub, sc_panel, c1_name in (
        ("h1_zeroce", "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input", "data/tmp/iso_unified_20261124/eval/h1-k128", "h1", "h1_c1_scores.parquet"),
        ("np500_zeroce", "data/tmp/iso_rag_20261125/wide-donors/np500-k128-input", "data/tmp/iso_unified_20261124/eval/np500-k128", "np500", "np500_c1_scores.parquet"),
    ):
        p_in = ROOT / in_sub
        p_ev = ROOT / ev_sub
        lbl_b = pl.read_parquet(p_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        lbl_c = pl.read_parquet(p_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        p_ids = lbl_b["bag_id"].implode()
        qdf = pl.read_parquet(p_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
        cdf = (
            pl.read_parquet(p_in / "lists_s3.parquet")
            .filter(pl.col("bag_id").is_in(p_ids))
            .join(lbl_c, on=["bag_id", "qid", "ik14"], how="left")
            .with_columns(pl.col("is_true").fill_null(False))
        )
        lib = LibrarySidecar.open(
            _resolve_panel_sidecar(sidecar_root, sc_panel, "r25"),
            p_in,
            p_in / "read-table/spectra",
            p_in / "read-table/packed",
            donor_readout=True,
            flash_analog=True,
        )
        fams = lbl_b["truth_key"].to_list() if "truth_key" in lbl_b.columns else [str(x) for x in lbl_b["bag_id"].to_list()]
        panels[pname] = {
            "in_dir": p_in,
            "qdf": qdf,
            "cdf": cdf,
            "ids": lbl_b["bag_id"].to_list(),
            "fams": fams,
            "lib": lib,
            "c1": C1CandidateStore.load(c1_cache_dir / c1_name, min_prob=c1_min_prob),
            "norm_fname": "h1_k128.parquet" if pname == "h1_zeroce" else "np500_k128.parquet",
        }

    scored: dict[str, dict[str, pl.DataFrame]] = {}
    all_specs = [("v28_sev2", v28_ckpt, v28_eval_dir)] + ref_specs
    for mname, ckpt, _edir in all_specs:
        scored[mname] = {}
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = SpecUniConfig(**ck["config"])
        m = SpecUni(cfg)
        m.load_state_dict(ck["model"], strict=True)
        m.to(device).eval()
        dmode = str(getattr(cfg, "denoise_mode", "raw"))
        for pname, pd in panels.items():
            out_pq = out_dir / f"{mname}_{pname}.parquet"
            if out_pq.is_file():
                df_z = pl.read_parquet(out_pq)
            else:
                df_z = score_specuni_panel(
                    m, pd["qdf"], pd["cdf"],
                    pd["in_dir"] / "read-table/spectra", pd["in_dir"] / "read-table/packed",
                    device, id_col="bag_id", batch_queries=1,
                    library_sidecar=pd["lib"], c1_store=pd["c1"],
                    use_tta=False, denoise_mode=dmode, mask_zero_ce=True,
                )
                df_z.write_parquet(out_pq)
            scored[mname][pname] = df_z
        del m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def _align_mrr(df: pl.DataFrame, ids: list[int], col: str) -> np.ndarray:
        mp = dict(mrr25_per_query(df, "bag_id", "is_true", col).iter_rows())
        return np.array([float(mp.get(i, 0.0)) for i in ids], dtype=np.float64)

    diag: dict = {"elapsed_s": round(time.monotonic() - t_z0, 1), "panels": {}}
    for pname, pd in panels.items():
        ids = pd["ids"]
        fams = pd["fams"]
        norm_v28 = pl.read_parquet(v28_eval_dir / pd["norm_fname"])
        z_v28 = scored["v28_sev2"][pname]
        p_res: dict = {"n_queries": len(ids)}
        for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel"):
            if col not in z_v28.columns:
                continue
            m_z = _align_mrr(z_v28, ids, col)
            m_n = _align_mrr(norm_v28, ids, col)
            col_rec: dict = {
                "v28_zeroce": round(float(m_z.mean()), 5),
                "v28_normal": round(float(m_n.mean()), 5),
                "v28_drop_zeroce_vs_normal": paired_family_bootstrap(m_z, m_n, fams),
                "n_nan_v28": int(z_v28[col].is_nan().sum()),
            }
            for rname, _rckpt, redir in ref_specs:
                z_r = scored[rname][pname]
                m_rz = _align_mrr(z_r, ids, col)
                col_rec[f"{rname}_zeroce"] = round(float(m_rz.mean()), 5)
                col_rec[f"v28_vs_{rname}_zeroce"] = paired_family_bootstrap(m_z, m_rz, fams)
                if (redir / pd["norm_fname"]).is_file():
                    m_rn = _align_mrr(pl.read_parquet(redir / pd["norm_fname"]), ids, col)
                    col_rec[f"{rname}_normal"] = round(float(m_rn.mean()), 5)
                if col in ("specuni_rag", "specuni_score"):
                    jb = z_v28.select("bag_id", "row", "is_true", pl.col(col).alias("_a")).join(
                        z_r.select("bag_id", "row", pl.col(col).alias("_b")), on=["bag_id", "row"], how="inner"
                    ).with_columns((0.5 * pl.col("_a") + 0.5 * pl.col("_b")).alias("_ens"))
                    m_b = _align_mrr(jb, ids, "_ens")
                    col_rec[f"blend_v28_{rname}_zeroce"] = round(float(m_b.mean()), 5)
                    col_rec[f"blend_v28_{rname}_vs_{rname}_zeroce"] = paired_family_bootstrap(m_b, m_rz, fams)
            p_res[col] = col_rec
        diag["panels"][pname] = p_res
    return diag


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="SpecUni v28-ScratchHead1-Physics end-to-end runner")
    ap.add_argument("--stages", type=str, default="stage1_fwd,stage1_specuni,check_head1,stage2a,stage2b,eval")
    ap.add_argument("--fwd-dir", type=Path, default=RUNS / "forward/v5-scratch-v28")
    ap.add_argument("--fwd-epochs", type=int, default=12)
    ap.add_argument("--fwd-absence-weight", type=float, default=0.35)
    ap.add_argument("--fwd-grass-tau", type=float, default=0.003)
    ap.add_argument("--fwd-domain-weights", type=str, default="timstof=0.55,orbitrap=1.35,qtof=1.65,itft=1.35")
    ap.add_argument("--s1-steps", type=int, default=4000)
    ap.add_argument("--s1-batch-bags", type=int, default=8)
    ap.add_argument("--s2a-steps", type=int, default=8000)
    ap.add_argument("--s2a-batch-bags", type=int, default=8)
    ap.add_argument("--s3-perm-weight", type=float, default=0.25)
    ap.add_argument("--s2b-epochs", type=int, default=6)
    ap.add_argument("--c1-gate-scale", type=float, default=8.0)
    ap.add_argument("--c1-lr-scale", type=float, default=1.5)
    ap.add_argument("--c1-min-prob", type=float, default=0.70)
    ap.add_argument("--analog-zero-mean-weight", type=float, default=0.01)
    ap.add_argument("--cache-batch-bags", type=int, default=10)
    ap.add_argument("--sidecar-root", type=Path, default=DEFAULT_SEV2_SIDECAR_ROOT)
    ap.add_argument("--pf3-cache-dir", type=Path, default=DEFAULT_PF3_CACHE_DIR)
    ap.add_argument("--out-work", type=Path, default=DATA / "tmp/specuni_v28_scratch_20261203")
    ap.add_argument("--seed", type=int, default=7777)
    args = ap.parse_args(argv)

    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    args.out_work.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fwd_ckpt = args.fwd_dir / "ema_fixed.pt"
    s1_dir = RUNS / "specuni/v28_scratch_stage1"
    s2a_dir = RUNS / "specuni/v28_scratch_v26_stage2a"
    s2b_dir = RUNS / "specuni/v28_scratch_v26_sev2_pf3"
    s1_ckpt = s1_dir / "ema_stage2a.pt"
    s2a_ckpt = s2a_dir / "ema_stage2a.pt"
    s2b_ckpt = s2b_dir / "ema_stage2b.pt"

    if "stage1_fwd" in stages:
        if fwd_ckpt.is_file():
            print(f"[v28] Scratch ForwardPhysicsV5 already exists: {fwd_ckpt}", flush=True)
        else:
            t0 = time.monotonic()
            cmd = [
                sys.executable,
                str(_HERE / "scripts/forward_v5/train.py"),
                "--audit", str(DATA / "tmp/path_ion_full_20261126/audit.json"),
                "--epoch", str(DATA / "tmp/path_ion_full_20261126/epoch"),
                "--features", str(DATA / "tmp/forward_v3_20261126/fit-peak-features"),
                "--admission", str(DATA / "tmp/forward_v3_20261126/admission/receipt.json"),
                "--data", str(DATA),
                "--out", str(args.fwd_dir),
                "--epochs", str(args.fwd_epochs),
                "--seed", str(args.seed),
                "--cascade-dag", "none",
                "--grass-tau", str(args.fwd_grass_tau),
                "--no-censored-floor",
                "--absence-weight", str(args.fwd_absence_weight),
                "--energy-before-hidden",
                "--ce-noise-summary",
                "--ce-param-temp", "4.0",
                "--no-ce-quadrature",
                "--learned-stepped-weights",
                "--domain-weights", args.fwd_domain_weights,
                "--workers", "2",
            ]
            print(f"[v28] Launching 100%-scratch ForwardPhysicsV5 (ZERO V5_CKPT): {' '.join(cmd)}", flush=True)
            env = os.environ.copy()
            prev_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{_HERE}:{prev_pp}" if prev_pp else str(_HERE)
            env["CASMI_SRC"] = str(_HERE / "src")
            # Current boot natively matches the sealed st_dev=33 raw identities; prevent stale Nov-27 rebind file override.
            env.setdefault("CASMI_FILE_IDENTITY_REBIND", "")
            subprocess.run(cmd, check=True, cwd=str(ROOT), env=env)
            print(f"[v28] Scratch ForwardPhysicsV5 done in {time.monotonic() - t0:.1f}s -> {fwd_ckpt}", flush=True)

    if "stage1_specuni" in stages:
        if not fwd_ckpt.is_file():
            raise FileNotFoundError(f"Missing scratch ForwardPhysicsV5 ckpt: {fwd_ckpt}")
        if s1_ckpt.is_file():
            print(f"[v28] Stage-1 SpecUni checkpoint already exists: {s1_ckpt}", flush=True)
        else:
            t0 = time.monotonic()
            print(
                f"[v28] Starting Stage-1 SpecUni (10xData + LatentCE ce_drop=0.45 + ABC + bilat_unmatched, "
                f"{args.s1_steps} steps B={args.s1_batch_bags}, v5_run_dir={args.fwd_dir})",
                flush=True,
            )
            train_main(
                [
                    "stage2a",
                    "--out-dir", str(s1_dir),
                    "--v5-run-dir", str(args.fwd_dir),
                    "--v7-arch",
                    "--d-cross", "256",
                    "--cross-layers", "4",
                    "--duel-axial-layers", "3",
                    "--layerscale-init", "0.28",
                    "--freeze-bottom-gnn", "0",
                    "--bottom-gnn-lr-scale", "0.08",
                    "--backbone-lr-scale", "0.15",
                    "--cascade-lr-scale", "0.10",
                    "--bottom-gnn-layers", "3",
                    "--domain-rebalance",
                    "--expanded-v4-data",
                    "--expanded-v4-frac", "0.80",
                    "--expanded-absent-frac", "0.15",
                    "--expanded-min-same-formula", "0",
                    "--denoise-mode", "ABC",
                    "--use-atom-peak",
                    "--atom-peak-gate-init", "0.05",
                    "--use-peak-duel",
                    "--use-bilat-unmatched",
                    "--use-latent-ce",
                    "--ce-drop-prob", "0.45",
                    "--ce-aux-weight", "0.10",
                    "--use-mass-self-cal",
                    "--batch-bags", str(args.s1_batch_bags),
                    "--cands", "20",
                    "--train-s-max", "4",
                    "--total-steps", str(args.s1_steps),
                    "--wall-budget-s", "0",
                    "--lr", "3e-4",
                    "--min-lr", "2e-5",
                    "--warmup-steps", "250",
                    "--s3-perm-weight", "0.25",
                    "--perm-ramp-start", "400",
                    "--perm-ramp-steps", "800",
                    "--l2sp-weight", "5e-3",
                    "--seed", str(args.seed),
                ]
            )
            print(f"[v28] Stage-1 SpecUni done in {time.monotonic() - t0:.1f}s -> {s1_ckpt}", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "check_head1" in stages:
        ref_v26 = RUNS / "specuni/v26_physics_sev2_pf3/ema_stage2b.pt"
        rep = _check_head1_orthogonality(s1_ckpt, ref_v26, args.out_work / "head1_check", device)
        (args.out_work / "head1_orthogonality.json").write_text(json.dumps(rep, indent=2) + "\n")
        print(f"[v28] Head-1 orthogonality check: {json.dumps(rep, indent=2)}", flush=True)

    if "stage2a" in stages:
        if s2a_ckpt.is_file():
            print(f"[v28] Stage-2a checkpoint already exists: {s2a_ckpt}", flush=True)
        else:
            t0 = time.monotonic()
            print(
                f"[v28] Starting Stage-2a ({args.s2a_steps} steps 100% S3, frozen scratch Head-1 + v26 physics, "
                f"v5_run_dir={args.fwd_dir}, head1={s1_ckpt})",
                flush=True,
            )
            train_main(
                [
                    "stage2a",
                    "--out-dir", str(s2a_dir),
                    "--v5-run-dir", str(args.fwd_dir),
                    "--init-ckpt", str(s1_ckpt),
                    "--init-head1-only",
                    "--init-latent-ce",
                    "--freeze-head1",
                    "--l2sp-weight", "0.0",
                    "--v7-arch",
                    "--d-cross", "256",
                    "--cross-layers", "4",
                    "--duel-axial-layers", "3",
                    "--layerscale-init", "0.28",
                    "--domain-rebalance",
                    "--denoise-mode", "ABC",
                    "--use-atom-peak",
                    "--atom-peak-gate-init", "0.05",
                    "--use-latent-ce",
                    "--ce-drop-prob", "0.45",
                    "--ce-aux-weight", "0.10",
                    "--use-mass-self-cal",
                    "--use-bilat-unmatched",
                    "--use-frag-tree-pair-bias",
                    "--use-peak-residual-duel",
                    "--batch-bags", str(args.s2a_batch_bags),
                    "--cands", "20",
                    "--train-s-max", "4",
                    "--total-steps", str(args.s2a_steps),
                    "--lr", "3e-4",
                    "--min-lr", "2e-5",
                    "--warmup-steps", "300",
                    "--s3-perm-weight", str(args.s3_perm_weight),
                    "--perm-ramp-start", "400",
                    "--perm-ramp-steps", "800",
                    "--wall-budget-s", "0",
                    "--seed", str(args.seed),
                ]
            )
            print(f"[v28] Stage-2a done in {time.monotonic() - t0:.1f}s -> {s2a_ckpt}", flush=True)
        diag_info = _inspect_stage2a_diagnostics(s2a_ckpt, s1_ckpt)
        ck_cfg = torch.load(s2a_ckpt, map_location="cpu", weights_only=False)["config"]
        diag_info["absence_weight"] = ck_cfg.get("absence_weight")
        diag_info["fwd_grass_tau"] = ck_cfg.get("fwd_grass_tau")
        diag_info["use_zeroce_multice_head1"] = ck_cfg.get("use_zeroce_multice_head1")
        (args.out_work / "stage2a_diagnostics.json").write_text(json.dumps(diag_info, indent=2) + "\n")
        print(f"[v28] Stage-2a diagnostics: {json.dumps(diag_info)}", flush=True)
        if not diag_info["head1_exact_match"]:
            raise RuntimeError(f"Head-1 bit-identical check FAILED: {diag_info['head1_bit_identical']}")
        if bool(diag_info["use_zeroce_multice_head1"]):
            raise RuntimeError("use_zeroce_multice_head1 must be False!")
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "stage2b" in stages:
        _assert_inputs_present(args.sidecar_root, args.pf3_cache_dir)
        if s2b_ckpt.is_file():
            print(f"[v28] Stage-2b checkpoint already exists: {s2b_ckpt}", flush=True)
        else:
            t0 = time.monotonic()
            print(
                f"[v28] Starting Stage-2b ({args.s2b_epochs} ep, SEv2-406k, PF3 g={args.c1_gate_scale}, "
                f"c1_min_prob={args.c1_min_prob}, sg_perm=0.0, azm={args.analog_zero_mean_weight})",
                flush=True,
            )
            train_main(
                [
                    "stage2b",
                    "--out-dir", str(s2b_dir),
                    "--init-ckpt", str(s2a_ckpt),
                    "--fit-sidecar", str(args.sidecar_root / "s3_fit"),
                    "--cache-batch-bags", str(args.cache_batch_bags),
                    "--rag-batch-bags", "32",
                    "--cands", "24",
                    "--epochs", str(args.s2b_epochs),
                    "--lr", "3e-4",
                    "--weight-decay", "0.03",
                    "--rag-dropout", "0.35",
                    "--use-exact-flash-feat",
                    "--use-c1-readout",
                    "--c1-dropout", "0.45",
                    "--c1-gate-scale", str(args.c1_gate_scale),
                    "--c1-lr-scale", str(args.c1_lr_scale),
                    "--c1-oos-weight", "1.0",
                    "--c1-scores-path", str(args.pf3_cache_dir / "s3_fit_c1_scores.parquet"),
                    "--c1-min-prob", str(args.c1_min_prob),
                    "--sg-perm-bags", "0",
                    "--sg-perm-weight", "0.0",
                    "--analog-zero-mean-weight", str(args.analog_zero_mean_weight),
                    "--no-compile",
                    "--seed", str(args.seed),
                ]
            )
            print(f"[v28] Stage-2b done in {time.monotonic() - t0:.1f}s -> {s2b_ckpt}", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "eval" in stages:
        _assert_inputs_present(args.sidecar_root, args.pf3_cache_dir)
        eval_dir = args.out_work / "eval_full"
        eval_dir.mkdir(parents=True, exist_ok=True)
        if not (eval_dir / "eval_report.json").is_file():
            t0 = time.monotonic()
            print("[v28] Starting Full 5-Panel Eager Eval on SEv2-406k (bq=1, TTA ON)", flush=True)
            eval_main(
                [
                    "--ckpt", str(s2b_ckpt),
                    "--out-dir", str(eval_dir),
                    "--mode", "full",
                    "--batch-queries", "1",
                    "--no-compile",
                    "--rag-eval",
                    "--tta",
                    "--sidecar-root", str(args.sidecar_root),
                    "--c1-cache-dir", str(args.pf3_cache_dir),
                    "--c1-min-prob", str(args.c1_min_prob),
                ]
            )
            print(f"[v28] Full 5-panel eval done in {time.monotonic() - t0:.1f}s", flush=True)

        # RAG+C1 SwapGuard (NP500-k128 on SEv2-406k)
        sg_rag_path = args.out_work / "rag_swapguard.json"
        if not sg_rag_path.is_file():
            ck = torch.load(s2b_ckpt, map_location="cpu", weights_only=False)
            cfg = SpecUniConfig(**ck["config"])
            m = SpecUni(cfg)
            m.load_state_dict(ck["model"], strict=True)
            m.to(device).eval()
            dmode = str(getattr(cfg, "denoise_mode", "raw"))
            c1_np = C1CandidateStore.load(args.pf3_cache_dir / "np500_c1_scores.parquet", min_prob=args.c1_min_prob)
            sg_rag = _eval_rag_swapguard(
                m, args.out_work / "rag_swapguard", device,
                batch_queries=1, c1_store=c1_np, denoise_mode=dmode, sidecar_root=args.sidecar_root,
            )
            sg_rag_path.write_text(json.dumps(sg_rag, indent=2) + "\n")
            print(f"[v28] RAG+C1 SwapGuard: {json.dumps(sg_rag)}", flush=True)
            del m
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Score SEv2-406k reference panels for exact offline apples-to-apples comparisons & blends
        ref_root = args.out_work / "ref_sev2_panels"
        ref_ckpts = {
            "v26_sev2": RUNS / "specuni/v26_physics_sev2_pf3/ema_stage2b.pt",
            "d10x1_sev2": RUNS / "specuni/data10x_v1_sev2_pf3/ema_stage2b.pt",
            "v7_sev2": RUNS / "specuni/v7_arch_sev2_pf3/ema_stage2b.pt",
        }
        refs: dict[str, Path] = {}
        for rname, rckpt in ref_ckpts.items():
            if rckpt.is_file():
                rdir = ref_root / rname
                _score_sev2_ref_panels(rckpt, args.sidecar_root, args.pf3_cache_dir, args.c1_min_prob, rdir, device)
                refs[rname] = rdir

        summary: dict = {
            "stage2a_diagnostics": _inspect_stage2a_diagnostics(s2a_ckpt, s1_ckpt),
            "drift_and_spikes": {
                "v28_h1": _drift_and_spike_audit(pl.read_parquet(eval_dir / "h1_k128.parquet")),
                "v28_np500": _drift_and_spike_audit(pl.read_parquet(eval_dir / "np500_k128.parquet")),
            },
            "per_head": {
                "v28_h1": _per_head_breakdown(eval_dir, "h1_k128.parquet"),
                "v28_np500": _per_head_breakdown(eval_dir, "np500_k128.parquet"),
            },
            "paired_vs": {},
        }
        for rname, rdir in refs.items():
            summary["drift_and_spikes"][f"{rname}_h1"] = _drift_and_spike_audit(pl.read_parquet(rdir / "h1_k128.parquet"))
            summary["drift_and_spikes"][f"{rname}_np500"] = _drift_and_spike_audit(pl.read_parquet(rdir / "np500_k128.parquet"))
            summary["per_head"][f"{rname}_h1"] = _per_head_breakdown(rdir, "h1_k128.parquet")
            summary["per_head"][f"{rname}_np500"] = _per_head_breakdown(rdir, "np500_k128.parquet")
            summary["paired_vs"][rname] = _paired_comparison(eval_dir, rdir, args.pf3_cache_dir, rname)

        summary["diversity_and_blends"] = _diversity_and_blends_v28(eval_dir, refs, args.pf3_cache_dir)
        (args.out_work / "comparison_report.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("[v28] saved comparison_report.json", flush=True)

        # Zero-CE Diagnostic vs v26_physics_sev2_pf3
        z_refs = []
        if "v26_sev2" in refs:
            z_refs.append(("v26_sev2", ref_ckpts["v26_sev2"], refs["v26_sev2"]))
        z_diag = _run_zeroce_diagnostic_v28(
            s2b_ckpt, eval_dir, z_refs,
            args.sidecar_root, args.pf3_cache_dir, args.c1_min_prob,
            args.out_work / "zeroce_diag", device,
        )
        (args.out_work / "zeroce_diagnostic.json").write_text(json.dumps(z_diag, indent=2) + "\n")
        print(f"[v28] saved zeroce_diagnostic.json (elapsed {z_diag['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
