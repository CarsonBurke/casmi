"""Head-to-head offline 5-panel & live `v10-Native` analysis + OOD shift forensics for `stage2b-sev2-406k`.

Compares:
  - `v21_zeroce_peakduel_sev2_pf3` vs `v21_zeroce_peakduel_pf3_g8`
  - `data10x_v1_sev2_pf3` vs `data10x_v1_pf3_g8`
across:
  1. Offline 5-Panel (`W1 strict/disj/EnvNP/C1_175/C2/C3/truth_IN_ca/e180`, `NP500-k128`, `H1-k128`, `SwapGuard`)
     on the identical `SpecEmbed-v2` 406k Union sidecars + PF3 (`c1_min_prob=0.70`).
  2. Live `v10-Native` (`H1` 154q, `NP500` 500q, `SwapGuard` NP500-k64) under `library_open_v2 (406k) +
     SpecEmbed-ANN v2 + C1PeakFormer v3 (c1_min_prob=0.70)`, including `lib_readout` OOD shift forensics
     (`mean(rag-norag)`, `q_d_sd`, within-query `std` inflation, `>5`/`>10` FP spikes, Rank-1 `z_su` margin)
     and `RC2` ensemble replay against `rc2-final-sel`.

Strict compliance: ZERO sealed `H2`, ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

_HERE = Path(__file__).resolve().parents[2]
_REPO_ROOT = (
    _HERE
    if (_HERE / "data/library").exists()
    else (_HERE.parents[1] if len(_HERE.parents) > 1 and (_HERE.parents[1] / "data/library").exists() else _HERE)
)
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from casmi.specuni.eval import mrr25_denom, mrr25_per_query, paired_family_bootstrap  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    eval_issued_rr,
    load_h1_panel,
    load_np500_panel,
)
from casmi.v8_unify.replay import (  # noqa: E402
    paired_family_bootstrap as paired_family_bootstrap_v8,
)
from casmi.v10_native.serve import (  # noqa: E402
    V10NativeDecisionParams,
    allocate_v10_native_slots,
    combine_specuni_ensemble,
)


def _offline_spike_audit(df: pl.DataFrame, id_col: str = "bag_id") -> dict:
    if "specuni_rag" not in df.columns or "specuni_score" not in df.columns:
        return {}
    rag = df["specuni_rag"].to_numpy().astype(np.float64)
    nr = df["specuni_score"].to_numpy().astype(np.float64)
    is_t = df["is_true"].to_numpy().astype(bool)
    d = rag - nr
    gids = df[id_col].to_numpy()
    q_d_sds = []
    std_ratios = []
    for _g, grp in df.group_by(id_col):
        if grp.height < 4:
            continue
        r_g = grp["specuni_rag"].to_numpy().astype(np.float64)
        n_g = grp["specuni_score"].to_numpy().astype(np.float64)
        q_d_sds.append(float(np.std(r_g - n_g)))
        sn = float(np.std(n_g))
        if sn > 1e-6:
            std_ratios.append(float(np.std(r_g) / sn))
    return {
        "n_rows": int(len(d)),
        "n_nan": int((~np.isfinite(rag)).sum()),
        "min": round(float(np.min(d)), 3),
        "mean": round(float(np.mean(d)), 3),
        "sd": round(float(np.std(d)), 3),
        "max": round(float(np.max(d)), 3),
        "gt3_total": int((d > 3.0).sum()),
        "gt3_true": int(((d > 3.0) & is_t).sum()),
        "gt3_fp": int(((d > 3.0) & ~is_t).sum()),
        "gt5_total": int((d > 5.0).sum()),
        "gt5_true": int(((d > 5.0) & is_t).sum()),
        "gt5_fp": int(((d > 5.0) & ~is_t).sum()),
        "gt10_total": int((d > 10.0).sum()),
        "gt10_true": int(((d > 10.0) & is_t).sum()),
        "gt10_fp": int(((d > 10.0) & ~is_t).sum()),
        "q_d_sd_p50": round(float(np.median(q_d_sds)), 3) if q_d_sds else 0.0,
        "q_d_sd_p90": round(float(np.percentile(q_d_sds, 90)), 3) if q_d_sds else 0.0,
        "std_ratio_p50": round(float(np.median(std_ratios)), 3) if std_ratios else 1.0,
        "std_ratio_p90": round(float(np.percentile(std_ratios, 90)), 3) if std_ratios else 1.0,
        "n_groups": int(len(np.unique(gids))),
    }


def _offline_h2h(data_root: Path, new_dir: Path, ref_dir: Path, c1_cache_dir: Path) -> dict:
    from scripts.w1_autopsy.inputs import load as load_w1
    from scripts.w1_autopsy.report import rank as rank_w1

    out: dict = {"new_dir": str(new_dir), "ref_dir": str(ref_dir)}

    def _align_mrr(df: pl.DataFrame, col: str, q_order: pl.DataFrame) -> np.ndarray:
        pq = mrr25_per_query(df, "bag_id", "is_true", col)
        return q_order.join(pq, on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()

    for panel_key, pq_name, ev_sub in (
        ("np500_k128", "np500_k128.parquet", "np500-k128"),
        ("h1_k128", "h1_k128.parquet", "h1-k128"),
    ):
        df_new = pl.read_parquet(new_dir / pq_name)
        df_ref = pl.read_parquet(ref_dir / pq_name)
        ev_b = pl.read_parquet(data_root / f"tmp/iso_unified_20261124/eval/{ev_sub}/bags.parquet").filter(
            pl.col("variant") == "primary"
        )
        fam_col = "truth_key" if "truth_key" in ev_b.columns else "bag_id"
        q_order = ev_b.select("bag_id", pl.col(fam_col).alias("_fam"))
        out[panel_key] = {
            "rag_vs_ref": paired_family_bootstrap(
                _align_mrr(df_new, "specuni_rag", q_order),
                _align_mrr(df_ref, "specuni_rag", q_order),
                q_order["_fam"].to_numpy(),
            ),
            "new_rag_vs_norag": paired_family_bootstrap(
                _align_mrr(df_new, "specuni_rag", q_order),
                _align_mrr(df_new, "specuni_score", q_order),
                q_order["_fam"].to_numpy(),
            ),
            "ref_rag_vs_norag": paired_family_bootstrap(
                _align_mrr(df_ref, "specuni_rag", q_order),
                _align_mrr(df_ref, "specuni_score", q_order),
                q_order["_fam"].to_numpy(),
            ),
            "spikes_new": _offline_spike_audit(df_new),
            "spikes_ref": _offline_spike_audit(df_ref),
        }

    # W1 slices
    pack = load_w1(data_root, include_v3=True)
    w1_new = pl.read_parquet(new_dir / "w1.parquet")
    w1_ref = pl.read_parquet(ref_dir / "w1.parquet")
    w1_c1_df = pl.read_parquet(c1_cache_dir / "w1_c1_scores.parquet")
    strict_q = pack.queries.filter("guarded")
    truth_in_ca_bags = set(
        w1_c1_df.join(strict_q.select("bag_id", key=pl.col("truth_key")), on=["bag_id", "key"], how="inner")
        .select("bag_id")
        .unique()["bag_id"]
        .to_list()
    )

    def _w1_per_query(df_sc: pl.DataFrame, col: str) -> pl.DataFrame:
        agg = df_sc.group_by(["bag_id", "ik14"]).agg(pl.col(col).max().alias("_sc"))
        df = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
        return rank_w1(pack.queries, df, ("_sc",)).filter("guarded").sort("bag_id")

    per_new = _w1_per_query(w1_new, "specuni_rag")
    per_ref = _w1_per_query(w1_ref, "specuni_rag")
    per_nr = _w1_per_query(w1_new, "specuni_score")
    fams = per_new["truth_key"].to_numpy()
    masks = {
        "strict_2736": np.ones(per_new.height, dtype=bool),
        "disj_1713": (~per_new["any_candidate_identity_donor"]).to_numpy(),
        "envnp": (per_new["pool"] == "np").to_numpy(),
        "C1_175": (per_new["cls"] == "C1").to_numpy(),
        "C2_1420": (per_new["cls"] == "C2").to_numpy(),
        "C3_1141": (per_new["cls"] == "C3").to_numpy(),
        "truth_IN_ca": per_new["bag_id"].is_in(list(truth_in_ca_bags)).to_numpy(),
        "e180": (per_new["pool"] == "e180").to_numpy(),
    }
    a_all = per_new["_sc"].to_numpy()
    b_all = per_ref["_sc"].to_numpy()
    nr_all = per_nr["_sc"].to_numpy()
    w1_res = {}
    for k, m in masks.items():
        if m.sum() > 0:
            res_k = paired_family_bootstrap(a_all[m], b_all[m], fams[m])
            res_k["t1_a"] = round(float((a_all[m] >= 0.999999).mean()), 5)
            res_k["t1_b"] = round(float((b_all[m] >= 0.999999).mean()), 5)
            res_k["norag_mean"] = round(float(nr_all[m].mean()), 5)
            w1_res[k] = res_k
    out["w1_rag"] = w1_res
    return out


def _load_per_model(npz_path: Path) -> dict[str, dict[str, np.ndarray]]:
    z = np.load(npz_path, allow_pickle=False)
    names = [str(x) for x in z["ckpt_names"].tolist()]
    out: dict[str, dict[str, np.ndarray]] = {}
    for i, nm in enumerate(names):
        out[nm] = {f: z[f"m{i}__{f}"].astype(np.float32) for f in ("rag", "norag", "fwd", "p_absent")}
    return out


def _live_ood_forensics(
    slate: pl.DataFrame,
    owners: pl.DataFrame,
    rag: np.ndarray,
    norag: np.ndarray,
    *,
    spot_qids: tuple[int, ...] = (46, 59, 123),
) -> dict:
    """Measure live `lib_readout` OOD shift (`mean`, `q_d_sd`, `std` inflation, `>5`/`>10` spikes, Rank-1 `z_su` margin)."""
    t_map = {int(q): str(k) for q, k in owners.select("qid", "truth_key").iter_rows()}
    qids = slate["qid"].to_numpy()
    mkeys = slate["ik14"].to_list() if "ik14" in slate.columns else [""] * slate.height
    if "metric_key" in slate.columns:
        mkeys = slate["metric_key"].to_list()
    is_t = np.asarray([t_map.get(int(q), "") == str(mk) for q, mk in zip(qids, mkeys, strict=True)], dtype=bool)
    d = rag.astype(np.float64) - norag.astype(np.float64)

    q_d_sds = []
    std_ratios = []
    z_margins_nr = []
    z_margins_rg = []
    spot: dict[str, dict] = {}
    df_tmp = pl.DataFrame(
        {
            "qid": qids,
            "rag": rag.astype(np.float64),
            "norag": norag.astype(np.float64),
            "is_t": is_t,
        }
    )
    for qt, grp in df_tmp.group_by("qid", maintain_order=True):
        qi = int(qt[0])
        r_g = grp["rag"].to_numpy()
        n_g = grp["norag"].to_numpy()
        t_g = grp["is_t"].to_numpy()
        if len(r_g) < 2:
            continue
        sd_d = float(np.std(r_g - n_g))
        sd_n = float(np.std(n_g))
        sd_r = float(np.std(r_g))
        q_d_sds.append(sd_d)
        if sd_n > 1e-6:
            std_ratios.append(sd_r / sd_n)
        if t_g.any() and (~t_g).any():
            zn = (n_g - n_g.mean()) / max(sd_n, 1e-6)
            zr = (r_g - r_g.mean()) / max(sd_r, 1e-6)
            mn = float(zn[t_g].max() - zn[~t_g].max())
            mr = float(zr[t_g].max() - zr[~t_g].max())
            z_margins_nr.append(mn)
            z_margins_rg.append(mr)
            if qi in spot_qids:
                rk_n = int(1 + (n_g[~t_g] > n_g[t_g].max()).sum())
                rk_r = int(1 + (r_g[~t_g] > r_g[t_g].max()).sum())
                spot[str(qi)] = {
                    "rk_norag": rk_n,
                    "rk_rag": rk_r,
                    "z_margin_norag": round(mn, 3),
                    "z_margin_rag": round(mr, 3),
                    "std_ratio": round(sd_r / max(sd_n, 1e-6), 3),
                    "q_d_sd": round(sd_d, 3),
                }

    return {
        "n_rows": int(len(d)),
        "n_nan": int((~np.isfinite(rag)).sum()),
        "min": round(float(np.min(d)), 3),
        "mean": round(float(np.mean(d)), 3),
        "sd": round(float(np.std(d)), 3),
        "max": round(float(np.max(d)), 3),
        "gt3_total": int((d > 3.0).sum()),
        "gt3_true": int(((d > 3.0) & is_t).sum()),
        "gt3_fp": int(((d > 3.0) & ~is_t).sum()),
        "gt5_total": int((d > 5.0).sum()),
        "gt5_true": int(((d > 5.0) & is_t).sum()),
        "gt5_fp": int(((d > 5.0) & ~is_t).sum()),
        "gt10_total": int((d > 10.0).sum()),
        "gt10_true": int(((d > 10.0) & is_t).sum()),
        "gt10_fp": int(((d > 10.0) & ~is_t).sum()),
        "q_d_sd_p50": round(float(np.median(q_d_sds)), 3) if q_d_sds else 0.0,
        "q_d_sd_p90": round(float(np.percentile(q_d_sds, 90)), 3) if q_d_sds else 0.0,
        "std_ratio_mean": round(float(np.mean(std_ratios)), 3) if std_ratios else 1.0,
        "std_ratio_p50": round(float(np.median(std_ratios)), 3) if std_ratios else 1.0,
        "std_ratio_p90": round(float(np.percentile(std_ratios, 90)), 3) if std_ratios else 1.0,
        "z_margin_norag_p50": round(float(np.median(z_margins_nr)), 3) if z_margins_nr else 0.0,
        "z_margin_rag_p50": round(float(np.median(z_margins_rg)), 3) if z_margins_rg else 0.0,
        "spot_qids": spot,
    }


def _score_live_arm(
    slate: pl.DataFrame,
    owners: pl.DataFrame,
    pm: dict[str, dict[str, np.ndarray]],
    model_names: list[str],
    *,
    workers: int = 4,
    rag_delta_cap: float | None = None,
    w_ana_tan: float | None = None,
    use_norag: bool = False,
) -> tuple[dict, np.ndarray]:
    grp_ids = slate["qid"].to_numpy()
    su_rag, su_norag, su_fwd, su_pabs = combine_specuni_ensemble(
        [pm[m]["rag"] for m in model_names],
        [pm[m]["norag"] for m in model_names],
        [pm[m]["fwd"] for m in model_names],
        [pm[m]["p_absent"] for m in model_names],
        grp_ids,
        rag_delta_cap=rag_delta_cap,
    )
    arm_slate = slate.with_columns(
        pl.Series("specuni_rag", su_norag if use_norag else su_rag),
        pl.Series("specuni_norag", su_norag),
        pl.Series("specuni_fwd", su_fwd),
        pl.Series("specuni_p_absent", su_pabs),
    )
    dec_p = V10NativeDecisionParams()
    if w_ana_tan is not None:
        dec_p = replace(dec_p, w_ana_tan=float(w_ana_tan))
    _, top25, _, dec_diag = allocate_v10_native_slots(arm_slate, params=dec_p, top_slots=25, workers=workers)
    rr, ranks, _ = eval_issued_rr(top25, owners, workers=workers)
    return (
        {
            "mrr25": round(float(rr.mean()), 5),
            "top1": round(float((ranks == 1).mean()), 5),
            "top5": round(float(((ranks >= 1) & (ranks <= 5)).mean()), 5),
            "recall25": round(float((ranks >= 1).mean()), 5),
            "dup_metric_key_qids": int(dec_diag["dup_metric_key_qids"]),
        },
        rr,
    )


def _score_sg_arm(
    tbl: pl.DataFrame,
    prm: pl.DataFrame,
    pm_tbl: dict[str, dict[str, np.ndarray]],
    pm_prm: dict[str, dict[str, np.ndarray]],
    model_names: list[str],
) -> dict:
    _, rt_nr, _, _ = combine_specuni_ensemble(
        [pm_tbl[m]["rag"] for m in model_names],
        [pm_tbl[m]["norag"] for m in model_names],
        [pm_tbl[m]["fwd"] for m in model_names],
        [pm_tbl[m]["p_absent"] for m in model_names],
        tbl["qid"].to_numpy(),
    )
    _, pm_nr, _, _ = combine_specuni_ensemble(
        [pm_prm[m]["rag"] for m in model_names],
        [pm_prm[m]["norag"] for m in model_names],
        [pm_prm[m]["fwd"] for m in model_names],
        [pm_prm[m]["p_absent"] for m in model_names],
        prm["qid"].to_numpy(),
    )
    rt = tbl.with_columns(pl.Series("specuni_norag", rt_nr))
    pm = prm.with_columns(pl.Series("specuni_norag", pm_nr))
    rp = rt.select("qid", "ik14", pl.col("specuni_norag").alias("sc_r")).join(
        pm.select("qid", "ik14", pl.col("specuni_norag").alias("sc_p")), on=["qid", "ik14"], how="inner"
    )
    rhos = []
    for _q, g in rp.group_by("qid"):
        if g.height >= 10:
            a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
            if np.std(a) > 1e-8 and np.std(b) > 1e-8:
                rhos.append(float(spearmanr(a, b).statistic))
    med_rho = float(np.median(rhos)) if rhos else 0.0
    mrr_r = mrr25_denom(rt, "qid", "is_true", "specuni_norag", 500)
    mrr_p = mrr25_denom(pm, "qid", "is_true", "specuni_norag", 500)
    return {
        "right": round(mrr_r, 5),
        "perm": round(mrr_p, 5),
        "median_rho": round(med_rho, 5),
        "gate_pass": bool(mrr_p <= 0.100 and med_rho <= 0.250),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=_REPO_ROOT / "data")
    ap.add_argument("--work-root", type=Path, required=True)
    ap.add_argument("--c1-cache-dir", type=Path, default=_REPO_ROOT / "data/tmp/specuni_stage2b_pf3_cache")
    ap.add_argument(
        "--rc2-ref-dir",
        type=Path,
        default=_REPO_ROOT / "data/tmp/v10_rc2_final_sel_20261202/unsealed_eval",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    data_root = args.data_root.resolve()
    work = args.work_root.resolve()
    report: dict = {"offline_5panel": {}, "live_v10_native": {}}

    # 1. Offline 5-panel head-to-head on identical SpecEmbed-v2 406k Union sidecars + PF3 (min_prob=0.70)
    for label, new_sub, ref_sub in (
        ("v21_sev2_pf3_vs_pf3_g8", "v21_zeroce_peakduel_sev2_pf3/eval_full", "ref_v21_pf3_g8/eval_full"),
        ("d10x_v1_sev2_pf3_vs_pf3_g8", "data10x_v1_sev2_pf3/eval_full", "ref_d10x_v1_pf3_g8/eval_full"),
    ):
        nd, rd = work / new_sub, work / ref_sub
        if (nd / "np500_k128.parquet").is_file() and (rd / "np500_k128.parquet").is_file():
            report["offline_5panel"][label] = _offline_h2h(data_root, nd, rd, args.c1_cache_dir)

    # 2. Live v10-Native head-to-head + OOD shift forensics + RC2 ensemble replay
    live_dir = work / "live_v10_h2h"
    if (live_dir / "h1/per_model.npz").is_file() and (live_dir / "np500/per_model.npz").is_file():
        h1_panel = load_h1_panel(data_root, include_archived_plugins=False)
        np_panel = load_np500_panel(data_root, include_archived_plugins=False)
        h1_slate = pl.read_parquet(live_dir / "h1/scored_slate.parquet")
        np_slate = pl.read_parquet(live_dir / "np500/scored_slate.parquet")
        h1_pm = _load_per_model(live_dir / "h1/per_model.npz")
        np_pm = _load_per_model(live_dir / "np500/per_model.npz")
        sg_tbl = pl.read_parquet(live_dir / "swapguard/np500_table_k64.parquet")
        sg_prm = pl.read_parquet(live_dir / "swapguard/np500_table_perm_k64.parquet")
        sg_pm_t = _load_per_model(live_dir / "swapguard/per_model_table.npz")
        sg_pm_p = _load_per_model(live_dir / "swapguard/per_model_table_perm.npz")

        # Splice rc2-final-sel models for ensemble replay if row order matches bit-for-bit
        spliced = False
        rc2_dir = args.rc2_ref_dir
        if (rc2_dir / "h1/per_model.npz").is_file() and (rc2_dir / "np500/per_model.npz").is_file():
            rc2_h1_sl = pl.read_parquet(rc2_dir / "h1/scored_slate.parquet", columns=["qid", "row"])
            rc2_np_sl = pl.read_parquet(rc2_dir / "np500/scored_slate.parquet", columns=["qid", "row"])
            if (
                rc2_h1_sl.equals(h1_slate.select("qid", "row"))
                and rc2_np_sl.equals(np_slate.select("qid", "row"))
            ):
                for m, arrs in _load_per_model(rc2_dir / "h1/per_model.npz").items():
                    h1_pm.setdefault(m, arrs)
                for m, arrs in _load_per_model(rc2_dir / "np500/per_model.npz").items():
                    np_pm.setdefault(m, arrs)
                if (rc2_dir / "swapguard/per_model_table.npz").is_file():
                    for m, arrs in _load_per_model(rc2_dir / "swapguard/per_model_table.npz").items():
                        sg_pm_t.setdefault(m, arrs)
                    for m, arrs in _load_per_model(rc2_dir / "swapguard/per_model_table_perm.npz").items():
                        sg_pm_p.setdefault(m, arrs)
                spliced = True

        # Solo OOD shift forensics
        solo_models = [
            "v21_zeroce_peakduel_sev2_pf3",
            "v21_zeroce_peakduel_pf3_g8",
            "data10x_v1_sev2_pf3",
            "data10x_v1_pf3_g8",
        ]
        ood_f = {"h1": {}, "np500": {}}
        for m in solo_models:
            if m in h1_pm:
                ood_f["h1"][m] = _live_ood_forensics(h1_slate, h1_panel.owners, h1_pm[m]["rag"], h1_pm[m]["norag"])
            if m in np_pm:
                ood_f["np500"][m] = _live_ood_forensics(np_slate, np_panel.owners, np_pm[m]["rag"], np_pm[m]["norag"])

        # Solo & Ensemble evaluation
        arms: list[tuple[str, list[str]]] = [
            ("solo_v21_sev2_pf3", ["v21_zeroce_peakduel_sev2_pf3"]),
            ("solo_v21_pf3_g8", ["v21_zeroce_peakduel_pf3_g8"]),
            ("solo_d10x_v1_sev2_pf3", ["data10x_v1_sev2_pf3"]),
            ("solo_d10x_v1_pf3_g8", ["data10x_v1_pf3_g8"]),
            ("pair_v21_d10x1_sev2", ["v21_zeroce_peakduel_sev2_pf3", "data10x_v1_sev2_pf3"]),
            ("pair_v21_d10x1_pf3_g8", ["v21_zeroce_peakduel_pf3_g8", "data10x_v1_pf3_g8"]),
        ]
        if spliced:
            arms.extend(
                [
                    (
                        "RC1+Calib-orig",
                        ["v19_peakduel_s3_c1rag", "data10x_v3_c1rag", "data10x_v1_c1rag", "v7_arch_c1_unified_v3"],
                    ),
                    (
                        "Alt4-orig",
                        ["data10x_v1_pf3_g8", "v7_arch_pf3_g8", "v23_scale384_zeroce_pf3", "data10x_v3_c1rag"],
                    ),
                    (
                        "Alt4-D10x1Sev2",
                        ["data10x_v1_sev2_pf3", "v7_arch_pf3_g8", "v23_scale384_zeroce_pf3", "data10x_v3_c1rag"],
                    ),
                    (
                        "RC2-Core4-Sev2",
                        ["v21_zeroce_peakduel_sev2_pf3", "data10x_v1_sev2_pf3", "v7_arch_pf3_g8", "v23_scale384_zeroce_pf3"],
                    ),
                    (
                        "RC2-NoV23-Sev2",
                        ["v21_zeroce_peakduel_sev2_pf3", "data10x_v1_sev2_pf3", "v7_arch_pf3_g8", "data10x_v3_c1rag"],
                    ),
                    (
                        "RC2-V19-Sev2",
                        ["v21_zeroce_peakduel_sev2_pf3", "data10x_v1_sev2_pf3", "v7_arch_pf3_g8", "v19_peakduel_s3_c1rag"],
                    ),
                    (
                        "RC2-5m-Sev2",
                        [
                            "v21_zeroce_peakduel_sev2_pf3",
                            "data10x_v1_sev2_pf3",
                            "v7_arch_pf3_g8",
                            "v23_scale384_zeroce_pf3",
                            "data10x_v3_c1rag",
                        ],
                    ),
                    (
                        "RC2-5m-V19-Sev2",
                        [
                            "v21_zeroce_peakduel_sev2_pf3",
                            "data10x_v1_sev2_pf3",
                            "v7_arch_pf3_g8",
                            "v23_scale384_zeroce_pf3",
                            "v19_peakduel_s3_c1rag",
                        ],
                    ),
                ]
            )

        arm_res = {}
        h1_rrs: dict[str, np.ndarray] = {}
        np_rrs: dict[str, np.ndarray] = {}
        for nm, mlist in arms:
            if not all(m in h1_pm and m in np_pm for m in mlist):
                continue
            h1_def, rr_h1 = _score_live_arm(h1_slate, h1_panel.owners, h1_pm, mlist, workers=args.workers)
            h1_nr, _ = _score_live_arm(h1_slate, h1_panel.owners, h1_pm, mlist, workers=args.workers, use_norag=True)
            h1_noana, _ = _score_live_arm(h1_slate, h1_panel.owners, h1_pm, mlist, workers=args.workers, w_ana_tan=0.0)
            h1_cap5, _ = _score_live_arm(h1_slate, h1_panel.owners, h1_pm, mlist, workers=args.workers, rag_delta_cap=5.0)
            np_def, rr_np = _score_live_arm(np_slate, np_panel.owners, np_pm, mlist, workers=args.workers)
            np_nr, _ = _score_live_arm(np_slate, np_panel.owners, np_pm, mlist, workers=args.workers, use_norag=True)
            np_cap5, _ = _score_live_arm(np_slate, np_panel.owners, np_pm, mlist, workers=args.workers, rag_delta_cap=5.0)
            sg = (
                _score_sg_arm(sg_tbl, sg_prm, sg_pm_t, sg_pm_p, mlist)
                if all(m in sg_pm_t and m in sg_pm_p for m in mlist)
                else {}
            )
            h1_rrs[nm] = rr_h1
            np_rrs[nm] = rr_np
            arm_res[nm] = {
                "models": mlist,
                "h1_def": h1_def,
                "h1_norag": h1_nr["mrr25"],
                "h1_rag_lift": round(h1_def["mrr25"] - h1_nr["mrr25"], 5),
                "h1_no_ana": h1_noana["mrr25"],
                "h1_cap5": h1_cap5["mrr25"],
                "np500_def": np_def,
                "np500_norag": np_nr["mrr25"],
                "np500_rag_lift": round(np_def["mrr25"] - np_nr["mrr25"], 5),
                "np500_cap5": np_cap5["mrr25"],
                "swapguard": sg,
            }

        # Paired 5k bootstraps
        boot = {"h1": {}, "np500": {}}
        pairs = [
            ("solo_v21_sev2_pf3", "solo_v21_pf3_g8"),
            ("solo_d10x_v1_sev2_pf3", "solo_d10x_v1_pf3_g8"),
            ("pair_v21_d10x1_sev2", "pair_v21_d10x1_pf3_g8"),
        ]
        if spliced:
            pairs.extend(
                [
                    ("RC2-Core4-Sev2", "RC1+Calib-orig"),
                    ("RC2-NoV23-Sev2", "RC1+Calib-orig"),
                    ("RC2-5m-Sev2", "RC1+Calib-orig"),
                    ("Alt4-D10x1Sev2", "Alt4-orig"),
                    ("RC2-Core4-Sev2", "Alt4-orig"),
                    ("RC2-5m-Sev2", "Alt4-orig"),
                ]
            )
        h1_fams = h1_panel.owners["family"].to_numpy()
        np_fams = np_panel.owners["family"].to_numpy()
        for a, b in pairs:
            if a in h1_rrs and b in h1_rrs:
                boot["h1"][f"{a}_vs_{b}"] = paired_family_bootstrap_v8(h1_rrs[a], h1_rrs[b], h1_fams)
            if a in np_rrs and b in np_rrs:
                boot["np500"][f"{a}_vs_{b}"] = paired_family_bootstrap_v8(np_rrs[a], np_rrs[b], np_fams)

        report["live_v10_native"] = {
            "spliced_rc2_ref": spliced,
            "ood_forensics": ood_f,
            "arms": arm_res,
            "bootstrap": boot,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[analyze] wrote {args.out}", flush=True)
    if report["live_v10_native"]:
        print("\n=== LIVE v10-NATIVE OOD FORENSICS (H1) ===")
        for m, d in report["live_v10_native"]["ood_forensics"]["h1"].items():
            print(
                f"  {m:30s}: mean={d['mean']:+.3f} sd={d['sd']:.3f} [min={d['min']:+.2f}, max={d['max']:+.2f}] "
                f"q_d_sd(p50/p90)={d['q_d_sd_p50']:.3f}/{d['q_d_sd_p90']:.3f} "
                f"std_ratio(p50/p90)={d['std_ratio_p50']:.3f}/{d['std_ratio_p90']:.3f} "
                f">5={d['gt5_total']}({d['gt5_true']}T/{d['gt5_fp']}FP) >10={d['gt10_total']}({d['gt10_true']}T/{d['gt10_fp']}FP)"
            )
        print("\n=== LIVE v10-NATIVE ARMS ===")
        for nm, d in report["live_v10_native"]["arms"].items():
            sg = d["swapguard"]
            sg_s = f"{sg['right']:.5f}/{sg['perm']:.5f}/{sg['median_rho']:.4f} {'PASS' if sg['gate_pass'] else 'FAIL'}" if sg else "-"
            print(
                f"  {nm:24s} | H1={d['h1_def']['mrr25']:.5f} (NR={d['h1_norag']:.5f}, lift={d['h1_rag_lift']:+.5f}, cap5={d['h1_cap5']:.5f}) "
                f"| NP500={d['np500_def']['mrr25']:.5f} (NR={d['np500_norag']:.5f}, lift={d['np500_rag_lift']:+.5f}, cap5={d['np500_cap5']:.5f}) | SG={sg_s}"
            )


if __name__ == "__main__":
    main()
