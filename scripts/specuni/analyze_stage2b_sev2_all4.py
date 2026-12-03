"""Comprehensive Live `v10-Native` + `v10.5` Orthogonal Physics Analysis for `stage2b-sev2-all4`.

Evaluates all 6 native `SpecEmbed-ANN v2` (`406k library_open_v2`) Stage-2b checkpoints:
  - `data10x_v1_sev2_pf3`, `v21_zeroce_peakduel_sev2_pf3` (from `stage2b-sev2-406k`)
  - `v7_arch_sev2_pf3`, `v23_scale384_sev2_pf3`, `data10x_v3_sev2_pf3`, `v25_freshtrunk_sev2_pf3` (new, `--analog-zero-mean-weight 0.01`)
across:
  1. Live `v10-Native` (`H1` 154q, `NP500` 500q, `W1` 2,736q on `sidecars/w1`, `SwapGuard` NP500-k64)
     with `w_ana_tan in {0.0, 0.15}`, `rag_delta_cap in {None, 5.0, 4.0}` (query-median-centered!),
     `NoRAG`, and `wc2=0`.
  2. OOD Shift & Zero-Mean Regularizer Forensics (`mean(rag-norag)`, `q_mean_sd`, `q_d_sd`,
     `std_ratio`, `>5`/`>10` spikes).
  3. Blended `v10.5` Orthogonal Physics Super-Consensus (reusing cached 100%-coverage parquets from
     `data/tmp/v105_super_consensus_20261202/{h1,np500,swapguard}`):
       - `tc20_fwd25` (`0.00*E2E + 0.20*TC_norag + 0.25*Fwd4.0b`)
       - `tc15_fwd30` (`0.00*E2E + 0.15*TC_norag + 0.30*Fwd4.0b`)
       - `full3_30_15_30` (`0.30*E2E + 0.15*TC_norag + 0.30*Fwd4.0b`)
       - `bal3_20_15_20` (`0.20*E2E + 0.15*TC_norag + 0.20*Fwd4.0b`)
       - `sg2_e2e30_tc15` (`0.30*E2E + 0.15*TC_norag + 0.00*Fwd4.0b`)
  4. 5,000-draw paired family-cluster bootstraps vs Flash-trained controls & `Alt4-orig`.

Strict compliance: NEVER touches sealed `H2`, ZERO NIST, ZERO `pc_sids`.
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

from casmi import compile_cache  # noqa: E402
from casmi.specuni.eval import mrr25_denom  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v8_unify.replay import (  # noqa: E402
    eval_issued_rr,
    load_h1_panel,
    load_np500_panel,
    paired_family_bootstrap,
)
from casmi.v10_native.serve import (  # noqa: E402
    OrthogonalPhysicsConfig,
    V10NativeDecisionParams,
    allocate_v10_native_slots,
    combine_specuni_ensemble,
    fuse_orthogonal_physics_consensus,
)

ORTHO_PROFILES: tuple[tuple[str, float, float, float], ...] = (
    ("tc20_fwd25", 0.00, 0.20, 0.25),
    ("tc15_fwd30", 0.00, 0.15, 0.30),
    ("full3_30_15_30", 0.30, 0.15, 0.30),
    ("bal3_20_15_20", 0.20, 0.15, 0.20),
    ("sg2_e2e30_tc15", 0.30, 0.15, 0.00),
)

ARMS: list[tuple[str, list[str]]] = [
    # Solos (6 SEv2 + Flash controls)
    ("solo_d10x_v1_sev2", ["data10x_v1_sev2_pf3"]),
    ("solo_v7_sev2", ["v7_arch_sev2_pf3"]),
    ("solo_v23_sev2", ["v23_scale384_sev2_pf3"]),
    ("solo_d10x_v3_sev2", ["data10x_v3_sev2_pf3"]),
    ("solo_v21_sev2", ["v21_zeroce_peakduel_sev2_pf3"]),
    ("solo_v25_sev2", ["v25_freshtrunk_sev2_pf3"]),
    ("solo_v7_pf3_ctrl", ["v7_arch_pf3_g8"]),
    ("solo_v23_pf3_ctrl", ["v23_scale384_zeroce_pf3"]),
    ("solo_d10x_v3_ctrl", ["data10x_v3_c1rag"]),
    ("solo_d10x_v1_ctrl", ["data10x_v1_pf3_g8"]),
    ("solo_v21_ctrl", ["v21_zeroce_peakduel_pf3_g8"]),
    # 4-model SEv2 ensembles
    (
        "Alt4-SEv2",
        ["data10x_v1_sev2_pf3", "v7_arch_sev2_pf3", "v23_scale384_sev2_pf3", "data10x_v3_sev2_pf3"],
    ),
    (
        "Alt4-SEv2-V25forV23",
        ["data10x_v1_sev2_pf3", "v7_arch_sev2_pf3", "v25_freshtrunk_sev2_pf3", "data10x_v3_sev2_pf3"],
    ),
    (
        "Alt4-SEv2-V21forV23",
        ["data10x_v1_sev2_pf3", "v7_arch_sev2_pf3", "v21_zeroce_peakduel_sev2_pf3", "data10x_v3_sev2_pf3"],
    ),
    # 5-model & 6-model SEv2 ensembles
    (
        "SEv2-5m-V21",
        [
            "data10x_v1_sev2_pf3",
            "v7_arch_sev2_pf3",
            "v23_scale384_sev2_pf3",
            "data10x_v3_sev2_pf3",
            "v21_zeroce_peakduel_sev2_pf3",
        ],
    ),
    (
        "SEv2-5m-V25",
        [
            "data10x_v1_sev2_pf3",
            "v7_arch_sev2_pf3",
            "v23_scale384_sev2_pf3",
            "data10x_v3_sev2_pf3",
            "v25_freshtrunk_sev2_pf3",
        ],
    ),
    (
        "SEv2-5m-NoV23",
        [
            "data10x_v1_sev2_pf3",
            "v7_arch_sev2_pf3",
            "data10x_v3_sev2_pf3",
            "v21_zeroce_peakduel_sev2_pf3",
            "v25_freshtrunk_sev2_pf3",
        ],
    ),
    (
        "SEv2-6m-All",
        [
            "data10x_v1_sev2_pf3",
            "v7_arch_sev2_pf3",
            "v23_scale384_sev2_pf3",
            "data10x_v3_sev2_pf3",
            "v21_zeroce_peakduel_sev2_pf3",
            "v25_freshtrunk_sev2_pf3",
        ],
    ),
    # Reference controls (same live Union-RAG slate)
    (
        "Alt4-orig-ctrl",
        ["data10x_v1_pf3_g8", "v7_arch_pf3_g8", "v23_scale384_zeroce_pf3", "data10x_v3_c1rag"],
    ),
    (
        "Alt4-D10x1Sev2-ctrl",
        ["data10x_v1_sev2_pf3", "v7_arch_pf3_g8", "v23_scale384_zeroce_pf3", "data10x_v3_c1rag"],
    ),
        (
        "RC2-5m-orig-ctrl",
        [
            "data10x_v1_pf3_g8",
            "v7_arch_pf3_g8",
            "v23_scale384_zeroce_pf3",
            "data10x_v3_c1rag",
            "v21_zeroce_peakduel_pf3_g8",
        ],
    ),
    (
        "RC1+Calib-orig",
        ["v19_peakduel_s3_c1rag", "data10x_v3_c1rag", "data10x_v1_c1rag", "v7_arch_c1_unified_v3"],
    ),
]


def _load_pm(npz_path: Path) -> dict[str, dict[str, np.ndarray]]:
    z = np.load(check_unsealed(npz_path), allow_pickle=False)
    names = [str(x) for x in z["ckpt_names"].tolist()]
    return {
        nm: {f: np.asarray(z[f"m{i}__{f}"], dtype=np.float64) for f in ("rag", "norag", "fwd", "p_absent")}
        for i, nm in enumerate(names)
    }


def _splice_pm(
    base_slate: pl.DataFrame,
    pm: dict[str, dict[str, np.ndarray]],
    src_dir: Path,
    panel_sub: str,
    key_cols: tuple[str, ...] = ("qid", "row"),
) -> int:
    npz_p = src_dir / panel_sub / "per_model.npz"
    sl_p = src_dir / panel_sub / "scored_slate.parquet"
    if not (npz_p.is_file() and sl_p.is_file()):
        return 0
    src_sl = pl.read_parquet(check_unsealed(sl_p), columns=list(key_cols))
    if not src_sl.equals(base_slate.select(list(key_cols))):
        raise RuntimeError(f"Slate alignment mismatch when splicing {src_dir}/{panel_sub}")
    added = 0
    for m, d in _load_pm(npz_p).items():
        if m not in pm:
            pm[m] = d
            added += 1
    return added


def _ood_forensics(slate: pl.DataFrame, owners: pl.DataFrame, rag: np.ndarray, norag: np.ndarray) -> dict:
    t_map = {int(q): str(k) for q, k in owners.select("qid", "truth_key").iter_rows()}
    qids = slate["qid"].to_numpy()
    mkeys = slate["metric_key"].to_list() if "metric_key" in slate.columns else slate["ik14"].to_list()
    is_t = np.asarray([t_map.get(int(q), "") == str(mk) for q, mk in zip(qids, mkeys, strict=True)], dtype=bool)
    d = rag - norag
    q_means: list[float] = []
    q_d_sds: list[float] = []
    std_ratios: list[float] = []
    cent_gt5_t = 0
    cent_gt5_fp = 0
    df_tmp = pl.DataFrame({"qid": qids, "rag": rag, "norag": norag, "is_t": is_t})
    for _, grp in df_tmp.group_by("qid", maintain_order=True):
        r_g = grp["rag"].to_numpy()
        n_g = grp["norag"].to_numpy()
        t_g = grp["is_t"].to_numpy()
        if len(r_g) < 2:
            continue
        dg = r_g - n_g
        q_means.append(float(np.mean(dg)))
        q_d_sds.append(float(np.std(dg)))
        sn = float(np.std(n_g))
        if sn > 1e-6:
            std_ratios.append(float(np.std(r_g) / sn))
        dc = dg - float(np.median(dg))
        cent_gt5_t += int(((dc > 5.0) & t_g).sum())
        cent_gt5_fp += int(((dc > 5.0) & ~t_g).sum())
    return {
        "n_rows": int(len(d)),
        "n_nan": int((~np.isfinite(rag)).sum()),
        "mean": round(float(np.mean(d)), 3),
        "q_mean_sd": round(float(np.std(q_means)), 3) if q_means else 0.0,
        "min": round(float(np.min(d)), 3),
        "max": round(float(np.max(d)), 3),
        "q_d_sd_p50": round(float(np.median(q_d_sds)), 3) if q_d_sds else 0.0,
        "q_d_sd_p90": round(float(np.percentile(q_d_sds, 90)), 3) if q_d_sds else 0.0,
        "std_ratio_p50": round(float(np.median(std_ratios)), 3) if std_ratios else 1.0,
        "std_ratio_p90": round(float(np.percentile(std_ratios, 90)), 3) if std_ratios else 1.0,
        "raw_gt5_fp": int(((d > 5.0) & ~is_t).sum()),
        "raw_gt10_fp": int(((d > 10.0) & ~is_t).sum()),
        "centered_gt5_true": cent_gt5_t,
        "centered_gt5_fp": cent_gt5_fp,
    }


def _attach_ortho(slate: pl.DataFrame, ortho_pq: Path, panel: str) -> pl.DataFrame:
    odf = pl.read_parquet(check_unsealed(ortho_pq))
    if odf.height != slate.height:
        raise RuntimeError(f"{panel}: ortho row count {odf.height} != slate {slate.height}")
    for k in ("qid", "ik14"):
        if k in odf.columns and k in slate.columns and not odf[k].equals(slate[k]):
            raise RuntimeError(f"{panel}: ortho alignment mismatch on {k}")
    phys_cols = [c for c in odf.columns if c.startswith("phys_")]
    return slate.with_columns([odf[c] for c in phys_cols])


def _compute_sg(rt: pl.DataFrame, pm: pl.DataFrame, col: str) -> dict:
    rp = rt.select("qid", "ik14", pl.col(col).alias("sc_r")).join(
        pm.select("qid", "ik14", pl.col(col).alias("sc_p")), on=["qid", "ik14"], how="inner"
    )
    rhos = []
    for _, g in rp.group_by("qid"):
        if g.height >= 10:
            a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
            if np.std(a) > 1e-8 and np.std(b) > 1e-8:
                rhos.append(float(spearmanr(a, b).statistic))
    med_rho = float(np.median(rhos)) if rhos else 0.0
    mrr_r = mrr25_denom(rt, "qid", "is_true", col, 500)
    mrr_p = mrr25_denom(pm, "qid", "is_true", col, 500)
    return {
        "right": round(mrr_r, 5),
        "perm": round(mrr_p, 5),
        "median_rho": round(med_rho, 5),
        "gate_pass": bool(mrr_p <= 0.100 and med_rho <= 0.250),
    }


def _eval_w1_arms(
    data_root: Path,
    w1_dir: Path,
    c1_scores_path: Path,
) -> dict:
    from scripts.w1_autopsy.inputs import load as load_w1
    from scripts.w1_autopsy.report import rank as rank_w1

    keys = pl.read_parquet(check_unsealed(w1_dir / "cands_keys.parquet"))
    pm = _load_pm(w1_dir / "per_model.npz")
    pack = load_w1(data_root, include_v3=True)
    strict_q = pack.queries.filter("guarded")
    w1_c1_df = pl.read_parquet(check_unsealed(c1_scores_path))
    truth_in_ca_bags = set(
        w1_c1_df.join(strict_q.select("bag_id", key=pl.col("truth_key")), on=["bag_id", "key"], how="inner")
        .select("bag_id")
        .unique()["bag_id"]
        .to_list()
    )
    grp_ids = keys["bag_id"].to_numpy()

    def _slices(arr: np.ndarray) -> dict:
        agg = keys.with_columns(pl.Series("_v", arr)).group_by(["bag_id", "ik14"]).agg(pl.col("_v").max().alias("_sc"))
        df = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
        per = rank_w1(pack.queries, df, ("_sc",)).filter("guarded").sort("bag_id")
        disj = per.filter(~pl.col("any_candidate_identity_donor"))
        c1 = per.filter(pl.col("cls") == "C1")
        c2 = per.filter(pl.col("cls") == "C2")
        c3 = per.filter(pl.col("cls") == "C3")
        np_s = per.filter(pl.col("pool") == "np")
        e180 = per.filter(pl.col("pool") == "e180")
        tca = per.filter(pl.col("bag_id").is_in(list(truth_in_ca_bags)))
        return {
            "strict_2736": round(float(per["_sc"].mean()), 5),
            "strict_top1": round(float((per["_sc"] == 1.0).mean()), 5),
            "disj_1713": round(float(disj["_sc"].mean()), 5),
            "envnp_250": round(float(np_s["_sc"].mean()), 5),
            "envnp_top1": round(float((np_s["_sc"] == 1.0).mean()), 5),
            "C1_175": round(float(c1["_sc"].mean()), 5),
            "C2_1420": round(float(c2["_sc"].mean()), 5),
            "C3_1141": round(float(c3["_sc"].mean()), 5),
            "truth_IN_ca": round(float(tca["_sc"].mean()), 5) if tca.height else 0.0,
            "e180_1000": round(float(e180["_sc"].mean()), 5),
        }

    out: dict = {"models_present": sorted(pm.keys()), "arms": {}}
    for arm_name, mlist in ARMS:
        if not all(m in pm for m in mlist):
            continue
        rag, norag, _, _ = combine_specuni_ensemble(
            [pm[m]["rag"] for m in mlist],
            [pm[m]["norag"] for m in mlist],
            [pm[m]["fwd"] for m in mlist],
            [pm[m]["p_absent"] for m in mlist],
            grp_ids,
        )
        rag_c5, _, _, _ = combine_specuni_ensemble(
            [pm[m]["rag"] for m in mlist],
            [pm[m]["norag"] for m in mlist],
            [pm[m]["fwd"] for m in mlist],
            [pm[m]["p_absent"] for m in mlist],
            grp_ids,
            rag_delta_cap=5.0,
        )
        out["arms"][arm_name] = {
            "rag": _slices(rag),
            "rag_cap5": _slices(rag_c5),
            "norag": _slices(norag),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=_REPO_ROOT / "data")
    ap.add_argument("--live-dir", type=Path, default=None, help="Base live eval dir containing h1/np500/swapguard")
    ap.add_argument("--h1-dir", type=Path, default=None, help="Override H1 live eval dir (contains per_model.npz)")
    ap.add_argument("--np500-dir", type=Path, default=None, help="Override NP500 live eval dir (contains per_model.npz)")
    ap.add_argument("--sg-dir", type=Path, default=None, help="Override SwapGuard live eval dir")
    ap.add_argument("--w1-dir", type=Path, default=None, help="W1 live eval dir for all 6 sev2_pf3 models")
    ap.add_argument(
        "--prev-sev2-dir",
        type=Path,
        default=_REPO_ROOT / "data/tmp/specuni_stage2b_sev2_406k_20261202/live_v10_h2h",
    )
    ap.add_argument(
        "--rc2-ref-dir",
        type=Path,
        default=_REPO_ROOT / "data/tmp/v10_rc2_final_sel_20261202/unsealed_eval",
    )
    ap.add_argument(
        "--ortho-dir",
        type=Path,
        default=_REPO_ROOT / "data/tmp/v105_super_consensus_20261202",
    )
    ap.add_argument(
        "--w1-c1-scores",
        type=Path,
        default=_REPO_ROOT / "data/tmp/c1_peakformer_v3_20261202/w1_gnps_xpol_c1_scores.parquet",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--draws", type=int, default=5000)
    args = ap.parse_args()

    workers = compile_cache.pool_size(args.workers)
    data_root = args.data_root.resolve()
    h1_dir = (args.h1_dir if args.h1_dir is not None else args.live_dir / "h1").resolve()
    np500_dir = (args.np500_dir if args.np500_dir is not None else args.live_dir / "np500").resolve()
    sg_dir = (args.sg_dir if args.sg_dir is not None else args.live_dir / "swapguard").resolve()

    h1_panel = load_h1_panel(data_root, include_archived_plugins=False)
    np_panel = load_np500_panel(data_root, include_archived_plugins=False)

    h1_slate = pl.read_parquet(check_unsealed(h1_dir / "scored_slate.parquet"))
    np_slate = pl.read_parquet(check_unsealed(np500_dir / "scored_slate.parquet"))
    h1_pm = _load_pm(h1_dir / "per_model.npz")
    np_pm = _load_pm(np500_dir / "per_model.npz")

    # Splice v21_sev2_pf3 & data10x_v1_sev2_pf3 + rc2-final-sel controls (exact (qid, row) parity check!)
    n_h1_prev = _splice_pm(h1_slate, h1_pm, args.prev_sev2_dir, "h1")
    n_np_prev = _splice_pm(np_slate, np_pm, args.prev_sev2_dir, "np500")
    n_h1_rc2 = _splice_pm(h1_slate, h1_pm, args.rc2_ref_dir, "h1")
    n_np_rc2 = _splice_pm(np_slate, np_pm, args.rc2_ref_dir, "np500")

    # Attach cached 100%-coverage v10.5 orthogonal physics columns
    h1_full = _attach_ortho(h1_slate, args.ortho_dir / "h1/h1_cap16_ortho_scores.parquet", "h1")
    np_full = _attach_ortho(np_slate, args.ortho_dir / "np500/np500_ortho_scores.parquet", "np500")

    # SwapGuard
    sg_tbl = pl.read_parquet(check_unsealed(sg_dir / "np500_table_k64.parquet"))
    sg_prm = pl.read_parquet(check_unsealed(sg_dir / "np500_table_perm_k64.parquet"))
    sg_pm_t = _load_pm(sg_dir / "per_model_table.npz")
    sg_pm_p = _load_pm(sg_dir / "per_model_table_perm.npz")
    for src in (args.prev_sev2_dir, args.rc2_ref_dir):
        if (src / "swapguard/per_model_table.npz").is_file():
            for m, d in _load_pm(src / "swapguard/per_model_table.npz").items():
                sg_pm_t.setdefault(m, d)
            for m, d in _load_pm(src / "swapguard/per_model_table_perm.npz").items():
                sg_pm_p.setdefault(m, d)
    sg_tbl_full = _attach_ortho(sg_tbl, args.ortho_dir / "swapguard/sg_table_ortho_scores.parquet", "sg_table")
    sg_prm_full = _attach_ortho(sg_prm, args.ortho_dir / "swapguard/sg_table_perm_ortho_scores.parquet", "sg_perm")

    # 1. OOD shift & zero-mean regularizer forensics
    forensics = {"h1": {}, "np500": {}}
    audit_models = [
        "data10x_v1_sev2_pf3",
        "v21_zeroce_peakduel_sev2_pf3",
        "v7_arch_sev2_pf3",
        "v23_scale384_sev2_pf3",
        "data10x_v3_sev2_pf3",
        "v25_freshtrunk_sev2_pf3",
        "v7_arch_pf3_g8",
        "v23_scale384_zeroce_pf3",
        "data10x_v3_c1rag",
    ]
    for m in audit_models:
        if m in h1_pm:
            forensics["h1"][m] = _ood_forensics(h1_slate, h1_panel.owners, h1_pm[m]["rag"], h1_pm[m]["norag"])
        if m in np_pm:
            forensics["np500"][m] = _ood_forensics(np_slate, np_panel.owners, np_pm[m]["rag"], np_pm[m]["norag"])

    # 2. Panel evaluation helper
    dec_def = V10NativeDecisionParams()  # w_ana_tan=0.0 on main!
    dec_ana15 = replace(dec_def, w_ana_tan=0.15)
    dec_wc2_0 = replace(dec_def, w_c2_lo=0.0, w_c2_hi=0.0)

    def _eval_panel(
        slate_full: pl.DataFrame,
        owners: pl.DataFrame,
        pm: dict[str, dict[str, np.ndarray]],
    ) -> tuple[dict, dict[str, np.ndarray]]:
        grp_ids = slate_full["qid"].to_numpy()
        km: dict[str, str] | None = None
        arms_out: dict = {}
        rr_store: dict[str, np.ndarray] = {}

        def _run(df_in: pl.DataFrame, params: V10NativeDecisionParams) -> tuple[np.ndarray, dict]:
            nonlocal km
            _, top25, km, diag = allocate_v10_native_slots(
                df_in, params=params, top_slots=25, key_map=km, workers=workers, preserve_specuni_cross_channel=True
            )
            rr, ranks, _ = eval_issued_rr(top25, owners, workers=workers)
            return rr, {
                "mrr25": round(float(rr.mean()), 5),
                "top1": round(float((ranks == 1).mean()), 5),
                "top5": round(float(((ranks >= 1) & (ranks <= 5)).mean()), 5),
                "recall25": round(float((ranks >= 1).mean()), 5),
                "dup_metric_key_qids": int(diag["dup_metric_key_qids"]),
                "pi_p50": diag["pi_p50"],
            }

        for arm_name, mlist in ARMS:
            if not all(m in pm for m in mlist):
                continue
            su_rag, su_nr, su_fwd, su_pabs = combine_specuni_ensemble(
                [pm[m]["rag"] for m in mlist],
                [pm[m]["norag"] for m in mlist],
                [pm[m]["fwd"] for m in mlist],
                [pm[m]["p_absent"] for m in mlist],
                grp_ids,
            )
            su_c5, _, _, _ = combine_specuni_ensemble(
                [pm[m]["rag"] for m in mlist],
                [pm[m]["norag"] for m in mlist],
                [pm[m]["fwd"] for m in mlist],
                [pm[m]["p_absent"] for m in mlist],
                grp_ids,
                rag_delta_cap=5.0,
            )
            su_c4, _, _, _ = combine_specuni_ensemble(
                [pm[m]["rag"] for m in mlist],
                [pm[m]["norag"] for m in mlist],
                [pm[m]["fwd"] for m in mlist],
                [pm[m]["p_absent"] for m in mlist],
                grp_ids,
                rag_delta_cap=4.0,
            )
            df_rag = slate_full.with_columns(
                pl.Series("specuni_rag", su_rag),
                pl.Series("specuni_norag", su_nr),
                pl.Series("specuni_fwd", su_fwd),
                pl.Series("specuni_p_absent", su_pabs),
            )
            df_nr = df_rag.with_columns(pl.Series("specuni_rag", su_nr))
            df_c5 = df_rag.with_columns(pl.Series("specuni_rag", su_c5))
            df_c4 = df_rag.with_columns(pl.Series("specuni_rag", su_c4))

            rr_def, m_def = _run(df_rag, dec_def)
            rr_nr, m_nr = _run(df_nr, dec_def)
            _, m_ana15 = _run(df_rag, dec_ana15)
            rr_c5, m_c5 = _run(df_c5, dec_def)
            _, m_c4 = _run(df_c4, dec_def)
            _, m_wc2_0 = _run(df_rag, dec_wc2_0)

            rr_store[f"{arm_name}__solo"] = rr_def
            rr_store[f"{arm_name}__norag"] = rr_nr
            rr_store[f"{arm_name}__cap5"] = rr_c5

            # v10.5 orthogonal physics blends on multi-model ensembles + key solos
            ortho_res: dict[str, dict] = {}
            ortho_c5_res: dict[str, dict] = {}
            if not arm_name.startswith("solo_") or arm_name in ("solo_d10x_v1_sev2", "solo_v25_sev2"):
                for pname, we, wt, wf in ORTHO_PROFILES:
                    ocfg = OrthogonalPhysicsConfig(enabled=True, w_e2e=we, w_tc=wt, w_fwd40=wf)
                    cdf, _ = fuse_orthogonal_physics_consensus(df_rag, ocfg)
                    rr_o, m_o = _run(cdf, dec_def)
                    ortho_res[pname] = {**m_o, "delta_vs_solo": round(float((rr_o - rr_def).mean()), 5)}
                    rr_store[f"{arm_name}__{pname}"] = rr_o
                    cdf_c5, _ = fuse_orthogonal_physics_consensus(df_c5, ocfg)
                    rr_oc5, m_oc5 = _run(cdf_c5, dec_def)
                    ortho_c5_res[pname] = {**m_oc5, "delta_vs_cap5": round(float((rr_oc5 - rr_c5).mean()), 5)}
                    rr_store[f"{arm_name}__cap5_{pname}"] = rr_oc5

            arms_out[arm_name] = {
                "models": mlist,
                "def_a0": m_def,
                "norag_a0": m_nr,
                "rag_lift_a0": round(m_def["mrr25"] - m_nr["mrr25"], 5),
                "ana15": m_ana15["mrr25"],
                "cap5_a0": m_c5,
                "cap4_a0": m_c4["mrr25"],
                "wc2_0": m_wc2_0["mrr25"],
                "ortho": ortho_res,
                "ortho_cap5": ortho_c5_res,
            }
        return arms_out, rr_store

    h1_arms, h1_rrs = _eval_panel(h1_full, h1_panel.owners, h1_pm)
    np_arms, np_rrs = _eval_panel(np_full, np_panel.owners, np_pm)

    # 3. SwapGuard (solo + ortho blends)
    sg_out: dict = {}
    rt_q = sg_tbl_full["qid"].to_numpy()
    pm_q = sg_prm_full["qid"].to_numpy()
    for arm_name, mlist in ARMS:
        if not all(m in sg_pm_t and m in sg_pm_p for m in mlist):
            continue
        _, rt_nr, _, _ = combine_specuni_ensemble(
            [sg_pm_t[m]["rag"] for m in mlist],
            [sg_pm_t[m]["norag"] for m in mlist],
            [sg_pm_t[m]["fwd"] for m in mlist],
            [sg_pm_t[m]["p_absent"] for m in mlist],
            rt_q,
        )
        _, pm_nr, _, _ = combine_specuni_ensemble(
            [sg_pm_p[m]["rag"] for m in mlist],
            [sg_pm_p[m]["norag"] for m in mlist],
            [sg_pm_p[m]["fwd"] for m in mlist],
            [sg_pm_p[m]["p_absent"] for m in mlist],
            pm_q,
        )
        rt_a = sg_tbl_full.with_columns(pl.Series("specuni_norag", rt_nr))
        pm_a = sg_prm_full.with_columns(pl.Series("specuni_norag", pm_nr))
        sg_entry: dict = {"solo": _compute_sg(rt_a, pm_a, "specuni_norag"), "ortho": {}}
        if not arm_name.startswith("solo_"):
            for pname, we, wt, wf in ORTHO_PROFILES:
                ocfg = OrthogonalPhysicsConfig(enabled=True, w_e2e=we, w_tc=wt, w_fwd40=wf)
                rt_c, _ = fuse_orthogonal_physics_consensus(rt_a, ocfg, specuni_col="specuni_norag", group=("qid",))
                pm_c, _ = fuse_orthogonal_physics_consensus(pm_a, ocfg, specuni_col="specuni_norag", group=("qid",))
                sg_entry["ortho"][pname] = _compute_sg(rt_c, pm_c, "phys_consensus")
        sg_out[arm_name] = sg_entry

    # 4. Paired 5,000-draw family-cluster bootstraps (note: paired_family_bootstrap(base, arm) -> delta = arm - base)
    boot_pairs: list[tuple[str, str, str]] = [
        ("solo_v7_sev2_vs_ctrl", "solo_v7_pf3_ctrl__solo", "solo_v7_sev2__solo"),
        ("solo_v23_sev2_vs_ctrl", "solo_v23_pf3_ctrl__solo", "solo_v23_sev2__solo"),
        ("solo_d10x_v3_sev2_vs_ctrl", "solo_d10x_v3_ctrl__solo", "solo_d10x_v3_sev2__solo"),
        ("solo_d10x_v1_sev2_vs_ctrl", "solo_d10x_v1_ctrl__solo", "solo_d10x_v1_sev2__solo"),
        ("solo_v21_sev2_vs_ctrl", "solo_v21_ctrl__solo", "solo_v21_sev2__solo"),
        ("Alt4-SEv2_vs_Alt4-orig", "Alt4-orig-ctrl__solo", "Alt4-SEv2__solo"),
        ("Alt4-SEv2-V25forV23_vs_Alt4-orig", "Alt4-orig-ctrl__solo", "Alt4-SEv2-V25forV23__solo"),
        ("SEv2-5m-V25_vs_Alt4-orig", "Alt4-orig-ctrl__solo", "SEv2-5m-V25__solo"),
        ("SEv2-5m-V25_cap5_vs_Alt4-orig", "Alt4-orig-ctrl__solo", "SEv2-5m-V25__cap5"),
        ("SEv2-5m-V21_vs_RC2-5m-orig", "RC2-5m-orig-ctrl__solo", "SEv2-5m-V21__solo"),
        ("SEv2-6m-All_vs_Alt4-orig", "Alt4-orig-ctrl__solo", "SEv2-6m-All__solo"),
        ("Alt4-SEv2_vs_Alt4-D10x1Sev2", "Alt4-D10x1Sev2-ctrl__solo", "Alt4-SEv2__solo"),
        ("Alt4-SEv2-V25forV23_vs_Alt4-SEv2", "Alt4-SEv2__solo", "Alt4-SEv2-V25forV23__solo"),
        ("SEv2-5m-V21_vs_Alt4-SEv2", "Alt4-SEv2__solo", "SEv2-5m-V21__solo"),
        ("SEv2-5m-V25_vs_Alt4-SEv2", "Alt4-SEv2__solo", "SEv2-5m-V25__solo"),
        ("SEv2-5m-NoV23_vs_Alt4-SEv2", "Alt4-SEv2__solo", "SEv2-5m-NoV23__solo"),
        ("SEv2-6m-All_vs_Alt4-SEv2", "Alt4-SEv2__solo", "SEv2-6m-All__solo"),
        ("Alt4-SEv2_cap5_vs_uncap", "Alt4-SEv2__solo", "Alt4-SEv2__cap5"),
        ("SEv2-5m-V25_cap5_vs_uncap", "SEv2-5m-V25__solo", "SEv2-5m-V25__cap5"),
        ("solo_v21_sev2_cap5_vs_uncap", "solo_v21_sev2__solo", "solo_v21_sev2__cap5"),
        ("Alt4-SEv2+tc20_fwd25_vs_solo", "Alt4-SEv2__solo", "Alt4-SEv2__tc20_fwd25"),
        ("SEv2-5m-V25+tc20_fwd25_vs_solo", "SEv2-5m-V25__solo", "SEv2-5m-V25__tc20_fwd25"),
        ("SEv2-5m-V25+bal3_vs_solo", "SEv2-5m-V25__solo", "SEv2-5m-V25__bal3_20_15_20"),
        ("Alt4-SEv2+tc20_fwd25_vs_orig+tc20_fwd25", "Alt4-orig-ctrl__tc20_fwd25", "Alt4-SEv2__tc20_fwd25"),
        ("Alt4-SEv2-V25forV23+tc20_fwd25_vs_orig+tc20_fwd25", "Alt4-orig-ctrl__tc20_fwd25", "Alt4-SEv2-V25forV23__tc20_fwd25"),
        ("SEv2-5m-NoV23+tc20_fwd25_vs_orig+tc20_fwd25", "Alt4-orig-ctrl__tc20_fwd25", "SEv2-5m-NoV23__tc20_fwd25"),
        ("SEv2-6m-All+tc20_fwd25_vs_orig+tc20_fwd25", "Alt4-orig-ctrl__tc20_fwd25", "SEv2-6m-All__tc20_fwd25"),
        ("SEv2-5m-V25+tc20_fwd25_vs_orig+tc20_fwd25", "Alt4-orig-ctrl__tc20_fwd25", "SEv2-5m-V25__tc20_fwd25"),
        ("SEv2-5m-V25+bal3_vs_orig+bal3", "Alt4-orig-ctrl__bal3_20_15_20", "SEv2-5m-V25__bal3_20_15_20"),
        ("SEv2-5m-V21+tc20_fwd25_vs_orig+tc20_fwd25", "Alt4-orig-ctrl__tc20_fwd25", "SEv2-5m-V21__tc20_fwd25"),
        ("Alt4-SEv2+full3_vs_orig+full3", "Alt4-orig-ctrl__full3_30_15_30", "Alt4-SEv2__full3_30_15_30"),
    ]
    h1_fams = h1_panel.owners["family"].to_numpy()
    np_fams = np_panel.owners["family"].to_numpy()
    boot: dict = {"h1": {}, "np500": {}}
    for label, base_k, arm_k in boot_pairs:
        if base_k in h1_rrs and arm_k in h1_rrs:
            boot["h1"][label] = paired_family_bootstrap(h1_rrs[base_k], h1_rrs[arm_k], h1_fams, draws=args.draws)
        if base_k in np_rrs and arm_k in np_rrs:
            boot["np500"][label] = paired_family_bootstrap(np_rrs[base_k], np_rrs[arm_k], np_fams, draws=args.draws)

    # 5. W1 (if provided)
    w1_res = {}
    if args.w1_dir is not None and (args.w1_dir / "per_model.npz").is_file():
        w1_res = _eval_w1_arms(data_root, args.w1_dir, args.w1_c1_scores)

    report = {
        "format": "casmi-stage2b-sev2-all4-analysis-v1",
        "spliced_counts": {"h1_prev": n_h1_prev, "np_prev": n_np_prev, "h1_rc2": n_h1_rc2, "np_rc2": n_np_rc2},
        "models_loaded": {"h1": sorted(h1_pm.keys()), "np500": sorted(np_pm.keys())},
        "ood_forensics": forensics,
        "h1": h1_arms,
        "np500": np_arms,
        "swapguard": sg_out,
        "w1": w1_res,
        "bootstrap": boot,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[analyze] wrote {args.out}", flush=True)

    # Compact console summary
    print("\n=== OOD & ZERO-MEAN FORENSICS (H1 / NP500) ===")
    for m in audit_models:
        if m in forensics["h1"] and m in forensics["np500"]:
            fh, fn = forensics["h1"][m], forensics["np500"][m]
            print(
                f"  {m:30s} | H1 mean={fh['mean']:+6.3f} qmSD={fh['q_mean_sd']:5.3f} qdSD={fh['q_d_sd_p50']:.3f} sr={fh['std_ratio_p50']:.3f} c>5={fh['centered_gt5_true']}T/{fh['centered_gt5_fp']}FP"
                f" | NP mean={fn['mean']:+6.3f} qmSD={fn['q_mean_sd']:5.3f} qdSD={fn['q_d_sd_p50']:.3f} sr={fn['std_ratio_p50']:.3f}"
            )

    print("\n=== LIVE v10-NATIVE ARMS (w_ana_tan=0.0) ===")
    for nm, _ in ARMS:
        if nm not in h1_arms:
            continue
        h, n = h1_arms[nm], np_arms[nm]
        sg = sg_out.get(nm, {}).get("solo", {})
        sg_s = f"{sg['right']:.5f}/{sg['perm']:.5f}/r{sg['median_rho']:.3f}" if sg else "-"
        tcf_h = h["ortho"].get("tc20_fwd25", {}).get("mrr25")
        tcf_n = n["ortho"].get("tc20_fwd25", {}).get("mrr25")
        f3_h = h["ortho"].get("full3_30_15_30", {}).get("mrr25")
        f3_n = n["ortho"].get("full3_30_15_30", {}).get("mrr25")
        e2_sg = sg_out.get(nm, {}).get("ortho", {}).get("sg2_e2e30_tc15", {}).get("right")
        extra = ""
        if tcf_h is not None:
            e2_s = f"{e2_sg:.5f}" if e2_sg is not None else "-"
            extra = f" | +tc20f25 H1={tcf_h:.5f} NP={tcf_n:.5f} | +3eng H1={f3_h:.5f} NP={f3_n:.5f} | E2E+TC SG={e2_s}"
        print(
            f"  {nm:21s} | H1={h['def_a0']['mrr25']:.5f} (NR={h['norag_a0']['mrr25']:.5f}, c5={h['cap5_a0']['mrr25']:.5f})"
            f" | NP={n['def_a0']['mrr25']:.5f} (NR={n['norag_a0']['mrr25']:.5f}, c5={n['cap5_a0']['mrr25']:.5f})"
            f" | SG={sg_s}{extra}"
        )


if __name__ == "__main__":
    main()
