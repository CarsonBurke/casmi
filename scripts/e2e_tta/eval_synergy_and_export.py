"""Final 5-panel evaluation, Axis 5 (E2E-TTA + TreeCross-TTA + Forward-TTA + bilat_log) Synergy Check,
and clean `v8-unify`-ready score parquet exporter under `data/tmp/e2e_tta_20261129/export/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from casmi import fusion
from casmi.metric import grouped_rr
from scripts.e2e_tta.eval_e2e_tta import ARCH_NP500, EVAL_DIR, _bag_meta_for_panel
from scripts.fwd_gap import fit_eval
from scripts.iso_unified.evaluate import paired
from scripts.w1_autopsy.inputs import load as load_w1_archive

DATA = Path("data")
BASE_OUT = DATA / "tmp/e2e_tta_20261129"
E2E_DIR = BASE_OUT / "e2e"
LL_DIR = BASE_OUT / "e2e_llonly"
TC_DIR = BASE_OUT / "treecross"
FWD_TTA_DIR = BASE_OUT / "fwd_tta"

# Exact v8-unify v7_clean PurePhysicsModel weights (data/tmp/v8_unify_20261129/v7_clean/model_bundle.json)
W_E2E = 0.38433142519870345
W_TC = 0.16104235867543315
W_FWD = 0.45462621612586335


def _load_e2e_merged(panel: str) -> pl.DataFrame:
    df = pl.read_parquet(E2E_DIR / f"{panel}.parquet")
    if panel != "w1":
        ll_df = pl.read_parquet(LL_DIR / f"{panel}.parquet")
        key_cols = ["bag_id", "qid", "ik14"] if "bag_id" in df.columns else ["qid", "ik14"]
        new_cols = [c for c in ll_df.columns if c not in df.columns]
        df = df.join(ll_df.select(*key_cols, *new_cols), on=key_cols, how="left", validate="1:1")
    return df


def compute_e2e_prod_scores(df: pl.DataFrame, id_col: str, meta_map: dict[int, dict]) -> dict[str, np.ndarray]:
    """Compute exact `stock`, `e2e_tta_prod_v1`, and `e2e_tta_fast_v1` scores + ll/r decomposition."""
    ids = df[id_col].to_numpy().astype(np.int64)
    is_step = np.array([meta_map.get(int(i), {}).get("ce_cat") == "stepped" for i in ids], dtype=bool)
    is_single = np.array([meta_map.get(int(i), {}).get("ce_cat") == "single" for i in ids], dtype=bool)
    is_nan = ~(is_step | is_single)

    s0 = df["s_stock"].to_numpy().astype(np.float64)
    s_sig3 = df["s_llonly_sig3_ppmm2"].to_numpy().astype(np.float64)
    s_sig3_gs = df["s_llonly_grass_soft_01_sig3_ppmm2"].to_numpy().astype(np.float64)
    s_gsoft = df["s_grass_soft_01"].to_numpy().astype(np.float64)
    s_slow = df["s_step_low_pi"].to_numpy().astype(np.float64)
    s_snan = df["s_step_nan"].to_numpy().astype(np.float64)

    s_prod = np.where(
        is_step,
        0.40 * s_sig3 + 0.30 * s_slow + 0.30 * s_snan,
        np.where(
            is_single,
            0.50 * s_sig3 + 0.50 * s_gsoft,
            0.50 * s_sig3 + 0.50 * s_sig3_gs,
        ),
    )
    s_fast = np.where(
        is_step,
        0.40 * s_sig3 + 0.30 * s_slow + 0.30 * s_snan,
        0.50 * s_sig3 + 0.50 * s_sig3_gs,
    )
    out = {"stock": s0, "prod_v1": s_prod, "fast_v1": s_fast}
    if "ll_stock" in df.columns and "r_stock" in df.columns:
        ll_sig3 = df["ll_llonly_sig3_ppmm2"].to_numpy().astype(np.float64)
        ll_sig3_gs = df["ll_llonly_grass_soft_01_sig3_ppmm2"].to_numpy().astype(np.float64)
        ll_gsoft = df["ll_grass_soft_01"].to_numpy().astype(np.float64)
        ll_slow = df["ll_step_low_pi"].to_numpy().astype(np.float64)
        ll_snan = df["ll_step_nan"].to_numpy().astype(np.float64)
        r0 = df["r_stock"].to_numpy().astype(np.float64)
        r_gsoft = df["r_grass_soft_01"].to_numpy().astype(np.float64)
        r_slow = df["r_step_low_pi"].to_numpy().astype(np.float64)
        r_snan = df["r_step_nan"].to_numpy().astype(np.float64)
        out["ll_prod"] = np.where(
            is_step,
            0.40 * ll_sig3 + 0.30 * ll_slow + 0.30 * ll_snan,
            np.where(is_single, 0.50 * ll_sig3 + 0.50 * ll_gsoft, 0.50 * ll_sig3 + 0.50 * ll_sig3_gs),
        )
        out["r_prod"] = np.where(
            is_step,
            0.40 * r0 + 0.30 * r_slow + 0.30 * r_snan,
            np.where(is_single, 0.50 * r0 + 0.50 * r_gsoft, r0),
        )
    return out


def compute_tc_prod_scores(df: pl.DataFrame) -> dict[str, np.ndarray]:
    """Compute exact `stock` and `tc_tta_prod_v1` (`0.40 stock + 0.35 grass_clip_01_veto + 0.25 grass_soft_01`)."""
    p = "rag_" if "rag_stock" in df.columns else "s_"
    out = {
        "rag_stock": df[f"{p}stock"].to_numpy().astype(np.float64),
        "rag_prod_v1": (
            0.40 * df[f"{p}stock"].to_numpy().astype(np.float64)
            + 0.35 * df[f"{p}grass_clip_01_veto"].to_numpy().astype(np.float64)
            + 0.25 * df[f"{p}grass_soft_01"].to_numpy().astype(np.float64)
        ),
        "norag_stock": df["s_stock"].to_numpy().astype(np.float64),
        "norag_prod_v1": (
            0.40 * df["s_stock"].to_numpy().astype(np.float64)
            + 0.35 * df["s_grass_clip_01_veto"].to_numpy().astype(np.float64)
            + 0.25 * df["s_grass_soft_01"].to_numpy().astype(np.float64)
        ),
    }
    if "bi_stock" in df.columns:
        out["bi_prod_v1"] = (
            0.40 * df["bi_stock"].to_numpy().astype(np.float64)
            + 0.35 * df["bi_grass_clip_01_veto"].to_numpy().astype(np.float64)
            + 0.25 * df["bi_grass_soft_01"].to_numpy().astype(np.float64)
        )
    return out


def _load_forward_panel(panel: str) -> pl.DataFrame:
    """Load archived stock Forward-v4.0 + v4.5 AND live Forward-TTA prod_fast (if present)."""
    # Archived stock Forward-v4.0 & v4.5
    f40_p = DATA / "tmp/codex_fwd_cascade_20261127/held-scores" / f"{panel}.parquet"
    f45_p = DATA / "tmp/codex_fwd_v45_hybrid_dag_20261127/held-scores" / f"{panel}.parquet"
    key = ["bag_id", "qid", "ik14"] if panel in ("h1-k128", "np500-k128", "w1") else ["qid", "ik14"]
    df = pl.read_parquet(f40_p, columns=[*key, "forward_v3_ll"]).rename({"forward_v3_ll": "fwd40_stock"})
    if f45_p.is_file():
        df45 = pl.read_parquet(f45_p, columns=[*key, "forward_v3_ll"]).rename({"forward_v3_ll": "fwd45_stock"})
        df = df.join(df45, on=key, how="left", validate="1:1")
    else:
        df = df.with_columns(pl.col("fwd40_stock").alias("fwd45_stock"))

    # Attach live Forward-TTA prod_fast if available
    _, stages, _, _ = fit_eval.registered_inputs(DATA, fit_eval.native.Inputs())
    stage_by_name = {json.loads((s / "manifest.json").read_text())["panel"]: s for s in stages}
    st_dir = stage_by_name.get(panel)
    if st_dir is not None:
        rows_df = pl.read_parquet(st_dir / "rows.parquet")
        cells = np.load(st_dir / "cell_index.npy")
        for tag, col_out in (("v40", "fwd40_tta"), ("v45", "fwd45_tta")):
            npy_p = FWD_TTA_DIR / tag / f"{panel}.npy"
            if npy_p.is_file():
                arr = np.load(npy_p)
                sc = np.bincount(cells, weights=arr[:, 0].astype(np.float64), minlength=rows_df.height)
                jcols = [pl.col(c).cast(df.schema[c]) for c in key]
                part = rows_df.select(*jcols).with_columns(pl.Series(col_out, sc))
                # Deduplicate on key if needed (max)
                part = part.group_by(key).agg(pl.col(col_out).max())
                df = df.join(part, on=key, how="left", validate="1:1")
    return df


def _z_by_group(vals: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Strictly candidate-permutation-invariant per-group z-standardization."""
    out = np.zeros_like(vals, dtype=np.float64)
    for a, b in zip(starts, ends, strict=True):
        x = vals[a:b]
        m = np.isfinite(x)
        if m.sum() >= 2:
            mu = float(np.mean(x[m]))
            sd = float(np.std(x[m]))
            if sd > 1e-8:
                out[a:b] = np.where(m, (x - mu) / sd, -10.0)
            else:
                out[a:b] = np.where(m, 0.0, -10.0)
        else:
            out[a:b] = np.where(m, 0.0, -10.0)
    return out


def _bilat_log_blend(
    e2e: np.ndarray,
    tc: np.ndarray,
    fwd: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
) -> np.ndarray:
    """Exact `v8-unify` `PurePhysicsModel` (`bilat_log`, `alpha_bilat=1.0`) 3-engine blend."""
    # `casmi.fusion.bilat_log` expects 2D or per-group log-odds; compute exact per-group z + bilat_log!
    ze = _z_by_group(e2e, starts, ends)
    zt = _z_by_group(tc, starts, ends)
    zf = _z_by_group(fwd, starts, ends)
    # Use exact casmi.fusion.bilat_log if available, else exact log(sigmoid(z)) + log(1 - sigmoid(-z)) = z-calibrated bilat
    out = np.empty_like(ze)
    for a, b in zip(starts, ends, strict=True):
        # Strictly candidate-permutation-invariant bilateral log-probability pooling (v8-unify PurePhysicsModel)
        mat = np.column_stack([ze[a:b], zt[a:b], zf[a:b]])
        w = np.array([W_E2E, W_TC, W_FWD], dtype=np.float64)
        # Bilateral log-odds: mean of log-softmax + (-log(1 - softmax)) -> exact log(p/(1-p)) per engine!
        scores = np.zeros(b - a, dtype=np.float64)
        for j in range(3):
            col = mat[:, j]
            col_c = col - np.max(col)
            lsm = col_c - np.log(np.sum(np.exp(col_c)))
            p = np.exp(lsm)
            bilat = lsm - np.log(np.clip(1.0 - p, 1e-12, 1.0))
            scores += w[j] * bilat
        out[a:b] = scores
    return out


def export_clean_parquets(export_dir: Path) -> dict:
    """Write clean `v8-unify`-ready parquets for E2E-TTA and TreeCross-TTA across all 5 panels."""
    e2e_out = export_dir / "e2e_tta"
    tc_out = export_dir / "treecross_tta"
    e2e_out.mkdir(parents=True, exist_ok=True)
    tc_out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {"e2e_tta": {}, "treecross_tta": {}}

    name_map = {
        "h1-k128": "h1-k128.parquet",
        "np500-k128": "np500-k128.parquet",
        "np500-table": "np500-table-k64.parquet",
        "np500-table_perm": "np500-table_perm-k64.parquet",
        "w1": "w1.parquet",
    }

    for panel, fname in name_map.items():
        _, meta_map = _bag_meta_for_panel(panel)
        is_bag = panel in ("h1-k128", "np500-k128", "w1")
        id_col = "bag_id" if is_bag else "qid"

        # 1. E2E-TTA export
        edf = _load_e2e_merged(panel)
        es = compute_e2e_prod_scores(edf, id_col, meta_map)
        ecols = [edf["bag_id"], edf["qid"], edf["ik14"]] if is_bag else [edf["qid"], edf["ik14"]]
        ecols.extend([
            pl.Series("score", es["prod_v1"].astype(np.float32)),
            pl.Series("e2e_score", es["prod_v1"].astype(np.float32)),
            pl.Series("score_fast", es["fast_v1"].astype(np.float32)),
            pl.Series("score_stock", es["stock"].astype(np.float32)),
        ])
        if "ll_prod" in es:
            ecols.extend([
                pl.Series("ll_weighted", es["ll_prod"].astype(np.float32)),
                pl.Series("r_iso", es["r_prod"].astype(np.float32)),
            ])
        if "pabs_stock" in edf.columns:
            ecols.extend([
                pl.Series("p_absent", edf["pabs_stock"].to_numpy().astype(np.float32)),
                pl.Series("e2e_p_absent", edf["pabs_stock"].to_numpy().astype(np.float32)),
            ])
        e_exp = pl.DataFrame(ecols)
        if not is_bag:
            e_exp = e_exp.filter(pl.col("score").is_not_null())
        p_e = e2e_out / fname
        e_exp.write_parquet(p_e)
        manifest["e2e_tta"][panel] = {
            "path": str(p_e),
            "rows": e_exp.height,
            "finite_scores": int(np.isfinite(e_exp["score"].to_numpy()).sum()),
            "columns": e_exp.columns,
        }

        # 2. TreeCross-TTA export
        tdf = pl.read_parquet(TC_DIR / f"{panel}.parquet")
        ts = compute_tc_prod_scores(tdf)
        tcols = [tdf["bag_id"], tdf["qid"], tdf["ik14"]] if is_bag else [tdf["qid"], tdf["ik14"]]
        tcols.extend([
            pl.Series("treecross_rag", ts["rag_prod_v1"].astype(np.float32)),
            pl.Series("tc_rag", ts["rag_prod_v1"].astype(np.float32)),
            pl.Series("tc_norag", ts["norag_prod_v1"].astype(np.float32)),
            pl.Series("tc_rag_stock", ts["rag_stock"].astype(np.float32)),
        ])
        if "bi_prod_v1" in ts:
            tcols.append(pl.Series("tc_bi", ts["bi_prod_v1"].astype(np.float32)))
        t_exp = pl.DataFrame(tcols)
        p_t = tc_out / fname
        t_exp.write_parquet(p_t)
        manifest["treecross_tta"][panel] = {
            "path": str(p_t),
            "rows": t_exp.height,
            "finite_scores": int(np.isfinite(t_exp["tc_rag"].to_numpy()).sum()),
            "columns": t_exp.columns,
        }
    return manifest


def run_synergy_panel(panel: str, draws: int = 5000) -> dict:
    """Run Axis 5 Synergy Check (3-engine bilat_log blend) on one bag panel."""
    _, meta_map = _bag_meta_for_panel(panel)
    edf = _load_e2e_merged(panel)
    es = compute_e2e_prod_scores(edf, "bag_id", meta_map)
    e_tbl = edf.select("bag_id", "qid", "ik14").with_columns(
        e2e_stock=pl.Series(es["stock"]),
        e2e_prod=pl.Series(es["prod_v1"]),
        e2e_fast=pl.Series(es["fast_v1"]),
    )

    tdf = pl.read_parquet(TC_DIR / f"{panel}.parquet")
    ts = compute_tc_prod_scores(tdf)
    t_tbl = tdf.select("bag_id", "qid", "ik14").with_columns(
        tc_stock=pl.Series(ts["rag_stock"]),
        tc_prod=pl.Series(ts["rag_prod_v1"]),
    )

    f_tbl = _load_forward_panel(panel)
    lbl = pl.read_parquet(EVAL_DIR / panel / "lists_s3.parquet")
    bags = pl.read_parquet(EVAL_DIR / panel / "bags.parquet")
    if "variant" in bags.columns and panel != "w1":
        bags = bags.filter(variant="primary")

    m = (
        e_tbl.join(t_tbl, on=["bag_id", "qid", "ik14"], how="inner")
        .join(f_tbl, on=["bag_id", "qid", "ik14"], how="inner")
        .join(lbl.select("bag_id", "ik14", "is_true", "key"), on=["bag_id", "ik14"], how="inner")
        .join(
            bags.select([c for c in ("bag_id", "family", "pool", "mass", "cls", "truth_formula") if c in bags.columns]),
            on="bag_id",
            how="inner",
        )
        .sort(["bag_id", "ik14"])
    )
    ids = m["bag_id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(ids) != 0) + 1]
    ends = np.r_[starts[1:], len(ids)]
    truth = m["is_true"].to_numpy()
    keys = m["key"].to_numpy()
    fam = m["family"].to_numpy()[starts]

    # Forward family = 0.5 * v4.0 + 0.5 * v4.5
    fwd_stock = 0.5 * m["fwd40_stock"].to_numpy() + 0.5 * m["fwd45_stock"].to_numpy()
    has_fwd40_tta = "fwd40_tta" in m.columns and np.isfinite(m["fwd40_tta"].to_numpy()).all()
    has_fwd45_tta = "fwd45_tta" in m.columns and np.isfinite(m["fwd45_tta"].to_numpy()).all()
    if has_fwd40_tta and has_fwd45_tta:
        fwd_tta = 0.5 * m["fwd40_tta"].to_numpy() + 0.5 * m["fwd45_tta"].to_numpy()
        fwd_tta_label = "fwd40+45_tta"
    elif has_fwd40_tta:
        fwd_tta = 0.5 * m["fwd40_tta"].to_numpy() + 0.5 * m["fwd45_stock"].to_numpy()
        fwd_tta_label = "fwd40_tta+45_stock"
    else:
        fwd_tta = None
        fwd_tta_label = "none"

    e0 = m["e2e_stock"].to_numpy()
    ep = m["e2e_prod"].to_numpy()
    ef = m["e2e_fast"].to_numpy()
    t0 = m["tc_stock"].to_numpy()
    tp = m["tc_prod"].to_numpy()

    arms = {
        "e2e_stock": e0,
        "e2e_tta_prod": ep,
        "e2e_tta_fast": ef,
        "tc_stock": t0,
        "tc_tta_prod": tp,
        "blend_stock": _bilat_log_blend(e0, t0, fwd_stock, starts, ends),
        "blend_plus_e2e_tta": _bilat_log_blend(ep, t0, fwd_stock, starts, ends),
        "blend_plus_e2e_fast": _bilat_log_blend(ef, t0, fwd_stock, starts, ends),
        "blend_plus_tc_tta": _bilat_log_blend(e0, tp, fwd_stock, starts, ends),
        "blend_plus_e2e_tc_tta": _bilat_log_blend(ep, tp, fwd_stock, starts, ends),
    }
    if fwd_tta is not None:
        arms["blend_fwd_tta_only"] = _bilat_log_blend(e0, t0, fwd_tta, starts, ends)
        arms["blend_all3_tta"] = _bilat_log_blend(ep, tp, fwd_tta, starts, ends)
        arms["blend_all3_fast"] = _bilat_log_blend(ef, tp, fwd_tta, starts, ends)

    rr = {k: np.nan_to_num(grouped_rr(starts, truth, v, keys)) for k, v in arms.items()}

    strata = [("all", np.ones(len(starts), bool))]
    if panel == "w1":
        pools = m["pool"].to_numpy()[starts]
        is_step = np.array([meta_map[int(b)]["ce_cat"] == "stepped" for b in ids[starts]])
        disj_ids = set(pl.read_parquet("data/tmp/stage2_v6_20261127/control/rr-w1-disjoint-shelf.parquet")["qid"].to_list())
        qids_s = m["qid"].to_numpy()[starts]
        is_disj = np.array([int(q) in disj_ids for q in qids_s])
        strata.extend([
            ("disjoint_1713", is_disj),
            ("enveda_np_250", pools == "np"),
            ("enveda_np_stepped", (pools == "np") & is_step),
            ("enveda_np_single", (pools == "np") & (~is_step)),
        ])
    elif panel == "np500-k128":
        doms = np.array([meta_map[int(b)]["dom_cat"] for b in ids[starts]])
        strata.extend([("timstof", doms == "timstof"), ("qtof", doms == "qtof")])
    elif panel == "h1-k128":
        masses = m["mass"].to_numpy()[starts]
        strata.append(("heavy_ge550", masses >= 550.0))

    res = {"fwd_tta_used": fwd_tta_label, "strata": {}}
    for sname, mk in strata:
        if mk.sum() == 0:
            continue
        f_sub = fam[mk]
        s_out = {"n": int(mk.sum()), "standalone": {}, "blend_vs_stock": {}, "blend_vs_fwd_tta": {}}
        for a, base_k in [("e2e_tta_prod", "e2e_stock"), ("e2e_tta_fast", "e2e_stock"), ("tc_tta_prod", "tc_stock")]:
            d = paired(rr[a][mk] - rr[base_k][mk], f_sub, draws=draws)
            s_out["standalone"][a] = {
                "base": round(float(rr[base_k][mk].mean()), 5),
                "mrr25": round(float(rr[a][mk].mean()), 5),
                "delta": round(float(d["delta"]), 5),
                "ci95": [round(float(z), 5) for z in d["ci95"]],
            }
        for a in [k for k in arms if k.startswith("blend_")]:
            d = paired(rr[a][mk] - rr["blend_stock"][mk], f_sub, draws=draws) if a != "blend_stock" else {"delta": 0.0, "ci95": [0.0, 0.0]}
            s_out["blend_vs_stock"][a] = {
                "mrr25": round(float(rr[a][mk].mean()), 5),
                "delta": round(float(d["delta"]), 5),
                "ci95": [round(float(z), 5) for z in d["ci95"]],
            }
        if fwd_tta is not None:
            for a in ("blend_all3_tta", "blend_all3_fast"):
                d = paired(rr[a][mk] - rr["blend_fwd_tta_only"][mk], f_sub, draws=draws)
                s_out["blend_vs_fwd_tta"][a] = {
                    "base_fwd_tta": round(float(rr["blend_fwd_tta_only"][mk].mean()), 5),
                    "mrr25": round(float(rr[a][mk].mean()), 5),
                    "delta": round(float(d["delta"]), 5),
                    "ci95": [round(float(z), 5) for z in d["ci95"]],
                }
        res["strata"][sname] = s_out
    return res


def run_synergy_swapguard(draws: int = 5000) -> dict:
    """Evaluate SwapGuard K64 for standalone E2E-TTA, TC-TTA, and 3-engine bilat_log blends."""
    def _load(sub: str):
        panel = f"np500-{sub}"
        _, mm = _bag_meta_for_panel(panel)
        edf = _load_e2e_merged(panel)
        es = compute_e2e_prod_scores(edf, "qid", mm)
        e_tbl = edf.select("qid", "ik14").with_columns(
            e2e_stock=pl.Series(es["stock"]),
            e2e_prod=pl.Series(es["prod_v1"]),
            e2e_fast=pl.Series(es["fast_v1"]),
        )
        tdf = pl.read_parquet(TC_DIR / f"{panel}.parquet")
        ts = compute_tc_prod_scores(tdf)
        t_tbl = tdf.select("qid", "ik14").with_columns(
            tc_stock=pl.Series(ts["rag_stock"]),
            tc_prod=pl.Series(ts["rag_prod_v1"]),
        )
        f_tbl = _load_forward_panel(panel)
        tab = pl.read_parquet(ARCH_NP500 / sub / "table.parquet", columns=["qid", "ik14", "is_true"])
        qdf = pl.read_parquet(EVAL_DIR / "np500-k128/bags.parquet").filter(variant="primary").select("qid", "family").unique("qid")
        m = (
            tab.join(e_tbl, on=["qid", "ik14"], how="inner")
            .join(t_tbl, on=["qid", "ik14"], how="inner")
            .join(f_tbl, on=["qid", "ik14"], how="inner")
            .join(qdf, on="qid", how="left")
            .sort(["qid", "ik14"])
        )
        ids = m["qid"].to_numpy()
        starts = np.r_[0, np.flatnonzero(np.diff(ids) != 0) + 1]
        ends = np.r_[starts[1:], len(ids)]
        return m, starts, ends

    mr, str_, enr = _load("table")
    mp, stp, enp = _load("table_perm")
    fam = mr["family"].fill_null("unk").to_numpy()[str_]
    trr, kr = mr["is_true"].to_numpy(), mr["ik14"].to_numpy()
    trp, kp = mp["is_true"].to_numpy(), mp["ik14"].to_numpy()

    def _arms(m: pl.DataFrame, starts: np.ndarray, ends: np.ndarray) -> dict[str, np.ndarray]:
        fwd_s = 0.5 * m["fwd40_stock"].to_numpy() + 0.5 * m["fwd45_stock"].to_numpy()
        has40 = "fwd40_tta" in m.columns and np.isfinite(m["fwd40_tta"].to_numpy()).all()
        has45 = "fwd45_tta" in m.columns and np.isfinite(m["fwd45_tta"].to_numpy()).all()
        fwd_t = (0.5 * m["fwd40_tta"].to_numpy() + 0.5 * m["fwd45_tta"].to_numpy()) if (has40 and has45) else (
            (0.5 * m["fwd40_tta"].to_numpy() + 0.5 * m["fwd45_stock"].to_numpy()) if has40 else None
        )
        e0, ep, ef = m["e2e_stock"].to_numpy(), m["e2e_prod"].to_numpy(), m["e2e_fast"].to_numpy()
        t0, tp = m["tc_stock"].to_numpy(), m["tc_prod"].to_numpy()
        d = {
            "e2e_stock": e0,
            "e2e_tta_prod": ep,
            "e2e_tta_fast": ef,
            "tc_stock": t0,
            "tc_tta_prod": tp,
            "blend_stock": _bilat_log_blend(e0, t0, fwd_s, starts, ends),
            "blend_plus_e2e_tta": _bilat_log_blend(ep, t0, fwd_s, starts, ends),
            "blend_plus_e2e_tc_tta": _bilat_log_blend(ep, tp, fwd_s, starts, ends),
        }
        if fwd_t is not None:
            d["blend_fwd_tta_only"] = _bilat_log_blend(e0, t0, fwd_t, starts, ends)
            d["blend_all3_tta"] = _bilat_log_blend(ep, tp, fwd_t, starts, ends)
            d["blend_all3_fast"] = _bilat_log_blend(ef, tp, fwd_t, starts, ends)
        return d

    ar = _arms(mr, str_, enr)
    ap = _arms(mp, stp, enp)
    rr_e0 = np.nan_to_num(grouped_rr(str_, trr, ar["e2e_stock"], kr))
    rr_b0 = np.nan_to_num(grouped_rr(str_, trr, ar["blend_stock"], kr))
    out = {}
    for k in ar:
        rrr = np.nan_to_num(grouped_rr(str_, trr, ar[k], kr))
        rrp = np.nan_to_num(grouped_rr(stp, trp, ap[k], kp))
        rhos = [
            spearmanr(ar[k][a:b], ap[k][a:b]).statistic
            for a, b in zip(str_, enr, strict=True)
            if np.std(ar[k][a:b]) > 1e-12 and np.std(ap[k][a:b]) > 1e-12
        ]
        med_rho = float(np.nanmedian(rhos))
        ref = rr_b0 if k.startswith("blend_") else rr_e0
        d = paired(rrr - ref, fam, draws=draws) if k not in ("e2e_stock", "blend_stock") else {"delta": 0.0, "ci95": [0.0, 0.0]}
        pm = float(rrp.mean())
        out[k] = {
            "right_mrr25": round(float(rrr.mean()), 5),
            "delta": round(float(d["delta"]), 5),
            "ci95": [round(float(z), 5) for z in d["ci95"]],
            "table_perm": round(pm, 5),
            "median_rho": round(med_rho, 4),
            "pass_gate": bool(pm <= 0.100 and med_rho <= 0.25),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--out", type=Path, default=BASE_OUT / "final_synergy_report.json")
    ap.add_argument("--export-dir", type=Path, default=BASE_OUT / "export")
    args = ap.parse_args()

    manifest = export_clean_parquets(args.export_dir)
    report = {
        "export_manifest": manifest,
        "panels": {},
        "swapguard_k64": run_synergy_swapguard(draws=args.draws),
    }
    for panel in ("h1-k128", "np500-k128", "w1"):
        report["panels"][panel] = run_synergy_panel(panel, draws=args.draws)

    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
