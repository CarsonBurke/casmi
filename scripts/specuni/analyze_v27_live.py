"""Live `v10-Native` head-to-head, drift forensics, and ensemble replay for `SpecUni v26_sev2` & `v27_physics12k_sev2`.

Merges `live_v10_h2h` (`v26_physics_sev2_pf3`, `v27_physics12k_sev2_pf3`, `v26_physics_pf3_g8`) with
bit-identical-slate reference caches (`data/tmp/specuni_stage2b_sev2_406k_20261202/live_v10_h2h` and
`data/tmp/v10_rc2_final_sel_20261202/unsealed_eval`) to compute:
  1. Solo live `H1`, `NP500`, `SwapGuard` (`def`, `no_ana`, `NoRAG`, `RAG lift`, `cap5`) for each model.
  2. `lib_readout` drift & calibration forensics (`mean(rag-norag)`, `q_mean_sd`, `q_d_sd`, `std_ratio`,
     `p_absent` median/shift, `>5`/`>10` spikes) testing `--analog-mean-weight 0.02`.
  3. 2/3/4/5-model `v10-Native` ensembles (`v26_sev2` / `v27_sev2` + `v21_sev2` + `data10x_v1_sev2` + `v7_pf3_g8`)
     with 5,000-draw paired family-cluster bootstraps.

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

from casmi.specuni.eval import mrr25_denom  # noqa: E402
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


def _load_per_model(npz_path: Path) -> dict[str, dict[str, np.ndarray]]:
    z = np.load(npz_path, allow_pickle=False)
    names = [str(x) for x in z["ckpt_names"].tolist()]
    out: dict[str, dict[str, np.ndarray]] = {}
    for i, nm in enumerate(names):
        out[nm] = {f: z[f"m{i}__{f}"].astype(np.float32) for f in ("rag", "norag", "fwd", "p_absent")}
    return out


def _drift_forensics(
    slate: pl.DataFrame,
    owners: pl.DataFrame,
    rag: np.ndarray,
    norag: np.ndarray,
    p_absent: np.ndarray,
) -> dict:
    t_map = {int(q): str(k) for q, k in owners.select("qid", "truth_key").iter_rows()}
    qids = slate["qid"].to_numpy()
    mkeys = slate["metric_key"].to_list() if "metric_key" in slate.columns else slate["ik14"].to_list()
    is_t = np.asarray([t_map.get(int(q), "") == str(mk) for q, mk in zip(qids, mkeys, strict=True)], dtype=bool)
    d = rag.astype(np.float64) - norag.astype(np.float64)

    df_tmp = pl.DataFrame(
        {
            "qid": qids,
            "rag": rag.astype(np.float64),
            "norag": norag.astype(np.float64),
            "p_abs": p_absent.astype(np.float64),
            "is_t": is_t,
        }
    )
    q_means, q_d_sds, std_ratios, p_abs_q = [], [], [], []
    for _qt, grp in df_tmp.group_by("qid", maintain_order=True):
        if grp.height < 2:
            continue
        r_g = grp["rag"].to_numpy()
        n_g = grp["norag"].to_numpy()
        d_g = r_g - n_g
        q_means.append(float(np.mean(d_g)))
        q_d_sds.append(float(np.std(d_g)))
        sd_n = float(np.std(n_g))
        if sd_n > 1e-6:
            std_ratios.append(float(np.std(r_g) / sd_n))
        p_abs_q.append(float(np.mean(grp["p_abs"].to_numpy())))

    return {
        "n_rows": int(len(d)),
        "n_nan": int((~np.isfinite(rag)).sum()),
        "mean_delta": round(float(np.mean(d)), 4),
        "sd_delta": round(float(np.std(d)), 4),
        "q_mean_sd": round(float(np.std(q_means)), 4) if q_means else 0.0,
        "q_d_sd_p50": round(float(np.median(q_d_sds)), 4) if q_d_sds else 0.0,
        "q_d_sd_p90": round(float(np.percentile(q_d_sds, 90)), 4) if q_d_sds else 0.0,
        "std_ratio_p50": round(float(np.median(std_ratios)), 4) if std_ratios else 1.0,
        "std_ratio_p90": round(float(np.percentile(std_ratios, 90)), 4) if std_ratios else 1.0,
        "p_absent_p50": round(float(np.median(p_abs_q)), 4) if p_abs_q else 0.0,
        "min": round(float(np.min(d)), 3),
        "max": round(float(np.max(d)), 3),
        "gt5_total": int((d > 5.0).sum()),
        "gt5_fp": int(((d > 5.0) & ~is_t).sum()),
        "gt10_total": int((d > 10.0).sum()),
        "gt10_fp": int(((d > 10.0) & ~is_t).sum()),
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


def _splice_if_matching(
    base_h1_sl: pl.DataFrame,
    base_np_sl: pl.DataFrame,
    h1_pm: dict,
    np_pm: dict,
    sg_pm_t: dict,
    sg_pm_p: dict,
    ref_dir: Path,
) -> list[str]:
    added: list[str] = []
    if not ((ref_dir / "h1/per_model.npz").is_file() and (ref_dir / "np500/per_model.npz").is_file()):
        return added
    r_h1 = pl.read_parquet(ref_dir / "h1/scored_slate.parquet", columns=["qid", "row"])
    r_np = pl.read_parquet(ref_dir / "np500/scored_slate.parquet", columns=["qid", "row"])
    if not (r_h1.equals(base_h1_sl.select("qid", "row")) and r_np.equals(base_np_sl.select("qid", "row"))):
        return added
    for m, arrs in _load_per_model(ref_dir / "h1/per_model.npz").items():
        if m not in h1_pm:
            h1_pm[m] = arrs
            added.append(m)
    for m, arrs in _load_per_model(ref_dir / "np500/per_model.npz").items():
        np_pm.setdefault(m, arrs)
    if (ref_dir / "swapguard/per_model_table.npz").is_file():
        for m, arrs in _load_per_model(ref_dir / "swapguard/per_model_table.npz").items():
            sg_pm_t.setdefault(m, arrs)
        for m, arrs in _load_per_model(ref_dir / "swapguard/per_model_table_perm.npz").items():
            sg_pm_p.setdefault(m, arrs)
    return added


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=_REPO_ROOT / "data")
    ap.add_argument("--live-dir", type=Path, required=True)
    ap.add_argument(
        "--ref-live-dirs",
        type=Path,
        action="append",
        default=[
            _REPO_ROOT / "data/tmp/specuni_stage2b_sev2_406k_20261202/live_v10_h2h",
            _REPO_ROOT / "data/tmp/v10_rc2_final_sel_20261202/unsealed_eval",
        ],
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    data_root = args.data_root.resolve()
    live_dir = args.live_dir.resolve()
    h1_panel = load_h1_panel(data_root, include_archived_plugins=False)
    np_panel = load_np500_panel(data_root, include_archived_plugins=False)
    h1_slate = pl.read_parquet(live_dir / "h1/scored_slate.parquet")
    np_slate = pl.read_parquet(live_dir / "np500/scored_slate.parquet")
    h1_pm = _load_per_model(live_dir / "h1/per_model.npz")
    np_pm = _load_per_model(live_dir / "np500/per_model.npz")
    sg_tbl_p = live_dir / "swapguard/np500_table_k64.parquet"
    sg_prm_p = live_dir / "swapguard/np500_table_perm_k64.parquet"
    has_sg = sg_tbl_p.is_file() and sg_prm_p.is_file() and (live_dir / "swapguard/per_model_table.npz").is_file()
    sg_tbl = pl.read_parquet(sg_tbl_p) if has_sg else None
    sg_prm = pl.read_parquet(sg_prm_p) if has_sg else None
    sg_pm_t = _load_per_model(live_dir / "swapguard/per_model_table.npz") if has_sg else {}
    sg_pm_p = _load_per_model(live_dir / "swapguard/per_model_table_perm.npz") if has_sg else {}

    spliced: dict[str, list[str]] = {}
    for rdir in args.ref_live_dirs:
        if rdir.is_dir():
            spliced[str(rdir)] = _splice_if_matching(h1_slate, np_slate, h1_pm, np_pm, sg_pm_t, sg_pm_p, rdir)

    report: dict = {"available_models": sorted(h1_pm.keys()), "spliced_refs": spliced, "drift_forensics": {"h1": {}, "np500": {}}, "arms": {}, "paired_bootstraps": {}}

    for m in sorted(h1_pm.keys()):
        if m in np_pm:
            report["drift_forensics"]["h1"][m] = _drift_forensics(
                h1_slate, h1_panel.owners, h1_pm[m]["rag"], h1_pm[m]["norag"], h1_pm[m]["p_absent"]
            )
            report["drift_forensics"]["np500"][m] = _drift_forensics(
                np_slate, np_panel.owners, np_pm[m]["rag"], np_pm[m]["norag"], np_pm[m]["p_absent"]
            )

    arm_defs: dict[str, list[str]] = {
        "solo_v26_sev2": ["v26_physics_sev2_pf3"],
        "solo_v27_sev2": ["v27_physics12k_sev2_pf3"],
        "solo_v26_pf3_g8": ["v26_physics_pf3_g8"],
        "solo_v21_sev2": ["v21_zeroce_peakduel_sev2_pf3"],
        "solo_d10x1_sev2": ["data10x_v1_sev2_pf3"],
        "pair_v26_v21_sev2": ["v26_physics_sev2_pf3", "v21_zeroce_peakduel_sev2_pf3"],
        "pair_v27_v21_sev2": ["v27_physics12k_sev2_pf3", "v21_zeroce_peakduel_sev2_pf3"],
        "pair_v26_d10x1_sev2": ["v26_physics_sev2_pf3", "data10x_v1_sev2_pf3"],
        "pair_v27_d10x1_sev2": ["v27_physics12k_sev2_pf3", "data10x_v1_sev2_pf3"],
        "pair_v21_d10x1_sev2": ["v21_zeroce_peakduel_sev2_pf3", "data10x_v1_sev2_pf3"],
        "tri_v26_v21_d10x1_sev2": ["v26_physics_sev2_pf3", "v21_zeroce_peakduel_sev2_pf3", "data10x_v1_sev2_pf3"],
        "tri_v27_v21_d10x1_sev2": ["v27_physics12k_sev2_pf3", "v21_zeroce_peakduel_sev2_pf3", "data10x_v1_sev2_pf3"],
        "quad_v26_v21_d10x1_v7": [
            "v26_physics_sev2_pf3",
            "v21_zeroce_peakduel_sev2_pf3",
            "data10x_v1_sev2_pf3",
            "v7_arch_pf3_g8",
        ],
        "tri_v26_v21_v7": [
            "v26_physics_sev2_pf3",
            "v21_zeroce_peakduel_sev2_pf3",
            "v7_arch_pf3_g8",
        ],
        "quad_v27_v26_v21_d10x1_sev2": [
            "v27_physics12k_sev2_pf3",
            "v26_physics_sev2_pf3",
            "v21_zeroce_peakduel_sev2_pf3",
            "data10x_v1_sev2_pf3",
        ],
    }

    rr_h1: dict[str, np.ndarray] = {}
    rr_np: dict[str, np.ndarray] = {}
    for aname, mlist in arm_defs.items():
        if not all(m in h1_pm and m in np_pm for m in mlist):
            continue
        h1_def, r_h1 = _score_live_arm(h1_slate, h1_panel.owners, h1_pm, mlist, workers=args.workers)
        h1_nr, _ = _score_live_arm(h1_slate, h1_panel.owners, h1_pm, mlist, workers=args.workers, use_norag=True)
        h1_cap5, _ = _score_live_arm(h1_slate, h1_panel.owners, h1_pm, mlist, workers=args.workers, rag_delta_cap=5.0)
        np_def, r_np = _score_live_arm(np_slate, np_panel.owners, np_pm, mlist, workers=args.workers)
        np_nr, _ = _score_live_arm(np_slate, np_panel.owners, np_pm, mlist, workers=args.workers, use_norag=True)
        np_cap5, _ = _score_live_arm(np_slate, np_panel.owners, np_pm, mlist, workers=args.workers, rag_delta_cap=5.0)
        sg = (
            _score_sg_arm(sg_tbl, sg_prm, sg_pm_t, sg_pm_p, mlist)
            if (sg_tbl is not None and sg_prm is not None and all(m in sg_pm_t and m in sg_pm_p for m in mlist))
            else {}
        )
        rr_h1[aname] = r_h1
        rr_np[aname] = r_np
        report["arms"][aname] = {
            "models": mlist,
            "h1_def": h1_def,
            "h1_norag": h1_nr,
            "h1_cap5": h1_cap5,
            "h1_rag_lift": round(h1_def["mrr25"] - h1_nr["mrr25"], 5),
            "np500_def": np_def,
            "np500_norag": np_nr,
            "np500_cap5": np_cap5,
            "np500_rag_lift": round(np_def["mrr25"] - np_nr["mrr25"], 5),
            "swapguard": sg,
        }

    h1_fams = h1_panel.owners["truth_key"].to_numpy()
    np_fams = np_panel.owners["truth_key"].to_numpy()
    boot_pairs = [
        ("v26_sev2_vs_v26_pf3_g8", "solo_v26_sev2", "solo_v26_pf3_g8"),
        ("v27_sev2_vs_v26_sev2", "solo_v27_sev2", "solo_v26_sev2"),
        ("v27_sev2_vs_v26_pf3_g8", "solo_v27_sev2", "solo_v26_pf3_g8"),
        ("v27_sev2_vs_v21_sev2", "solo_v27_sev2", "solo_v21_sev2"),
        ("v27_sev2_vs_d10x1_sev2", "solo_v27_sev2", "solo_d10x1_sev2"),
        ("v26_sev2_vs_v21_sev2", "solo_v26_sev2", "solo_v21_sev2"),
        ("pair_v26_v21_vs_v21_d10x1", "pair_v26_v21_sev2", "pair_v21_d10x1_sev2"),
        ("pair_v26_d10x1_vs_v21_d10x1", "pair_v26_d10x1_sev2", "pair_v21_d10x1_sev2"),
        ("tri_v27_vs_pair_v21_d10x1", "tri_v27_v21_d10x1_sev2", "pair_v21_d10x1_sev2"),
        ("tri_v26_vs_pair_v21_d10x1", "tri_v26_v21_d10x1_sev2", "pair_v21_d10x1_sev2"),
        ("quad_v26_v21_d10x1_v7_vs_pair_v21_d10x1", "quad_v26_v21_d10x1_v7", "pair_v21_d10x1_sev2"),
    ]
    for label, a_k, b_k in boot_pairs:
        if a_k in rr_h1 and b_k in rr_h1:
            report["paired_bootstraps"][label] = {
                "h1": paired_family_bootstrap_v8(rr_h1[b_k], rr_h1[a_k], h1_fams),
                "np500": paired_family_bootstrap_v8(rr_np[b_k], rr_np[a_k], np_fams),
            }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[analyze_v27_live] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
