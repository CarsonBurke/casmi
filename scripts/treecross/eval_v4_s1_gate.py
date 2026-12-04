"""Stage-1 NoRAG Gate Evaluator: TreeCross-v4 trunk vs TreeCross-v2 trunk (ZERO sealed H2).

100% apples-to-apples with `eval_v3_sev2_rag.py` across:
  1. `SwapGuard NP500-k64` (`table` right, `table_perm` perm, `med_rho`, `med_sd_p`),
  2. `NP500-ZeroCE` (`100% CE=NaN` + bit-exact `CE=0.0 == CE=NaN` parity check),
  3. `H1-k128` (`154q` `variant=='primary'`, 0% CE, overall + within-formula + XF miss rate),
  4. `NP500-k128` (`500q` `variant=='primary'`, overall + within-formula + XF miss rate),
  5. `W1` (`strict_2736`, `disj_1713`, `EnvNP_250`, `C1_175`, `C2_1420`, `C3_1141`, `e180`),
with 5,000-draw paired family-cluster bootstraps.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from casmi.specuni.eval import mrr25_per_query, paired_family_bootstrap  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.treecross.data import ROOT  # noqa: E402
from casmi.treecross.eval import _mrr25_denom, score_panel, score_panel_with_cache  # noqa: E402
from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from scripts.w1_autopsy.inputs import load as load_w1_pack  # noqa: E402
from scripts.w1_autopsy.report import rank as rank_w1  # noqa: E402

DATA = check_unsealed(ROOT / "data")
FP_ROOT = DATA / "tmp/gemini_20261125/fp_sidecars"


def _load_tc(ckpt_path: Path, device: torch.device) -> TreeCrossFormer:
    ck = torch.load(check_unsealed(ckpt_path), map_location="cpu", weights_only=False)
    cfg = TreeCrossConfig.from_checkpoint(ck["model_config"])
    model = TreeCrossFormer(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model


def _xf_sf_metrics(df: pl.DataFrame, id_col: str, denom: int, col: str = "tc_score") -> dict:
    g = df.sort([id_col, col], descending=[False, True]).with_columns(
        pl.cum_count("is_true").over(id_col).alias("rk"),
        pl.cum_count("is_true").over([id_col, "formula"]).alias("rk_wf"),
    )
    top1 = g.filter(pl.col("rk") == 1).select([id_col, pl.col("formula").alias("top1_f")])
    tr = (
        g.filter(pl.col("is_true"))
        .group_by(id_col)
        .agg(
            pl.col("rk").min().alias("best_rk"),
            pl.col("rk_wf").min().alias("best_rk_wf"),
            pl.col("formula").first().alias("tf"),
        )
        .join(top1, on=id_col, how="left")
    )
    r = tr["best_rk"].to_numpy()
    rwf = tr["best_rk_wf"].to_numpy()
    mrr = float(_mrr25_denom(df, id_col, "is_true", col, denom))
    mrr_wf = float(np.where(rwf <= 25, 1.0 / rwf, 0.0).sum() / max(1, denom))
    t1 = float((r == 1).sum() / max(1, denom))
    t1_wf = float((rwf == 1).sum() / max(1, denom))
    xf_err = float(((r > 1) & (tr["top1_f"] != tr["tf"]).to_numpy()).sum() / max(1, denom))
    sf_err = float(((r > 1) & (tr["top1_f"] == tr["tf"]).to_numpy()).sum() / max(1, denom))
    return {
        "mrr25": round(mrr, 5),
        "t1": round(t1, 4),
        "mrr25_wf": round(mrr_wf, 5),
        "t1_wf": round(t1_wf, 4),
        "xf_gap": round(mrr_wf - mrr, 5),
        "miss_xf": round(xf_err, 4),
        "miss_sf": round(sf_err, 4),
    }


def _eval_k64_sg_and_zeroce(model: TreeCrossFormer, tmp_dir: Path, device: torch.device) -> dict:
    arch = check_unsealed(DATA / "tmp/verifier_20261122/np500")
    fp_np = FP_ROOT / "np500"
    add_np = DATA / "bench/np-series/input-v1/input/spectra_store/adducts.txt"

    def _load_k64(split: str):
        tdir = arch / split
        qdf = pl.read_parquet(tdir / "queries.parquet").with_columns(pl.col("qid").cast(pl.Int64))
        tdf = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db").with_columns(
            pl.col("qid").cast(pl.Int64)
        )
        prop = pl.read_parquet(tdir / "scores/kin2.parquet").with_columns(pl.col("qid").cast(pl.Int64))
        sc_col = "score" if "score" in prop.columns else [c for c in prop.columns if c not in ("qid", "ik14", "row", "key")][0]
        jcols = [c for c in ("qid", "row", "ik14") if c in tdf.columns and c in prop.columns]
        sub = (
            tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
            .with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
            .filter(pl.col("_prk") <= 64)
        )
        return tdir, qdf, sub

    tdir_r, qdf_r, sub_r = _load_k64("table")
    sc_r = score_panel(
        model, qdf_r, sub_r, tdir_r / "spectra", tdir_r / "packed", fp_np, device,
        id_col="qid", row_col="row", chunk_cands=64, batch_queries=16, eval_s_max=12, eval_p_max=160,
        sort_scans=True, adducts_path=add_np,
    )
    tdir_p, qdf_p, sub_p = _load_k64("table_perm")
    sc_p = score_panel(
        model, qdf_p, sub_p, tdir_p / "spectra", tdir_p / "packed", fp_np, device,
        id_col="qid", row_col="row", chunk_cands=64, batch_queries=16, eval_s_max=12, eval_p_max=160,
        sort_scans=True, adducts_path=add_np,
    )

    mrr_r = float(_mrr25_denom(sc_r, "qid", "is_true", "tc_score", 500))
    mrr_p = float(_mrr25_denom(sc_p, "qid", "is_true", "tc_score", 500))

    # Exact tie-aware expected MRR@25 (random tie breaking) + tie-collapse diagnostics so exact ties cannot spoof PASS!
    rr_tie_sum = 0.0
    n_tied_q = 0
    for _, grp_p in sc_p.group_by("qid"):
        sp_v = np.nan_to_num(grp_p["tc_score"].to_numpy().astype(np.float64), nan=-1e9)
        tr_v = grp_p["is_true"].to_numpy().astype(bool)
        if np.std(sp_v) <= 1e-8:
            n_tied_q += 1
        if tr_v.any():
            best_t = float(sp_v[tr_v].max())
            n_gt = int((sp_v > best_t).sum())
            n_eq = int((sp_v == best_t).sum())
            lo_r = n_gt + 1
            hi_r = n_gt + n_eq
            if lo_r <= 25:
                ranks = np.arange(lo_r, min(hi_r, 25) + 1, dtype=np.float64)
                rr_tie_sum += float((1.0 / ranks).sum()) / float(max(n_eq, 1))
    mrr_p_tie = rr_tie_sum / 500.0
    frac_tied_q = float(n_tied_q) / 500.0

    j_rp = sc_r.select("qid", "row", pl.col("tc_score").alias("sr")).join(
        sc_p.select("qid", "row", pl.col("tc_score").alias("sp")), on=["qid", "row"], how="inner"
    )
    rhos, sds = [], []
    for _, grp in j_rp.group_by("qid"):
        sr = grp["sr"].to_numpy()
        sp = grp["sp"].to_numpy()
        if len(sr) >= 3:
            sds.append(float(np.std(sp)))
            if np.std(sr) > 1e-12 and np.std(sp) > 1e-12:
                rv = float(spearmanr(sr, sp).statistic)
                if np.isfinite(rv):
                    rhos.append(rv)
    med_rho = float(np.median(rhos)) if rhos else 0.0
    med_sd_p = float(np.median(sds)) if sds else 0.0

    # Zero-CE stress (100% CE=NaN & CE=0.0 parity on NP500-k64)
    z_dir = tmp_dir / "zeroce_spec_nan"
    z_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("off.npy", "mz.npy", "w.npy", "precursor_mz.npy", "adduct_id.npy", "charge.npy"):
        src = tdir_r / "spectra" / fn
        dst = z_dir / fn
        if src.is_file() and not dst.exists():
            dst.symlink_to(src.resolve())
    ce_orig = np.load(tdir_r / "spectra/ce.npy")
    np.save(z_dir / "ce.npy", np.full_like(ce_orig, np.nan, dtype=np.float32))
    sc_znan = score_panel(
        model, qdf_r, sub_r, z_dir, tdir_r / "packed", fp_np, device,
        id_col="qid", row_col="row", chunk_cands=64, batch_queries=16, eval_s_max=12, eval_p_max=160,
        sort_scans=True, adducts_path=add_np,
    )
    mrr_z = float(_mrr25_denom(sc_znan, "qid", "is_true", "tc_score", 500))

    z0_dir = tmp_dir / "zeroce_spec_zero"
    z0_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("off.npy", "mz.npy", "w.npy", "precursor_mz.npy", "adduct_id.npy", "charge.npy"):
        src = tdir_r / "spectra" / fn
        dst = z0_dir / fn
        if src.is_file() and not dst.exists():
            dst.symlink_to(src.resolve())
    np.save(z0_dir / "ce.npy", np.zeros_like(ce_orig, dtype=np.float32))
    sc_z0 = score_panel(
        model, qdf_r, sub_r, z0_dir, tdir_r / "packed", fp_np, device,
        id_col="qid", row_col="row", chunk_cands=64, batch_queries=16, eval_s_max=12, eval_p_max=160,
        sort_scans=True, adducts_path=add_np,
    )
    max_ce0_diff = float(np.max(np.abs(sc_znan["tc_score"].to_numpy() - sc_z0["tc_score"].to_numpy())))

    return {
        "right_mrr25": round(mrr_r, 5),
        "perm_mrr25": round(mrr_p, 5),
        "perm_mrr25_tie_aware": round(mrr_p_tie, 5),
        "frac_tied_queries": round(frac_tied_q, 4),
        "med_rho": round(med_rho, 5),
        "med_sd_p": float(f"{med_sd_p:.3e}"),
        "pass": bool(mrr_p <= 0.100 and mrr_p_tie <= 0.100 and med_rho <= 0.250 and med_sd_p > 1e-6 and frac_tied_q < 0.05),
        "zeroce_mrr25": round(mrr_z, 5),
        "zeroce_diff": round(mrr_z - mrr_r, 5),
        "ce0_vs_nan_max_abs_diff": float(f"{max_ce0_diff:.3e}"),
        "nan_right": int((~np.isfinite(sc_r["tc_score"].to_numpy())).sum()),
        "nan_perm": int((~np.isfinite(sc_p["tc_score"].to_numpy())).sum()),
    }


def _w1_slices(w1_sc: pl.DataFrame, pack) -> tuple[dict, pl.DataFrame, np.ndarray]:
    agg = w1_sc.group_by(["bag_id", "ik14"]).agg(pl.col("tc_score").max().alias("_sc"))
    df_j = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
    per = rank_w1(pack.queries, df_j, ("_sc",)).filter("guarded").sort("bag_id")
    a = per["_sc"].to_numpy()
    masks = {
        "strict_2736": np.ones(per.height, dtype=bool),
        "disj_1713": (~per["any_candidate_identity_donor"]).to_numpy(),
        "EnvNP_250": (per["pool"] == "np").to_numpy(),
        "C1_175": (per["cls"] == "C1").to_numpy(),
        "C2_1420": (per["cls"] == "C2").to_numpy(),
        "C3_1141": (per["cls"] == "C3").to_numpy(),
        "e180": (per["pool"] == "e180").to_numpy(),
    }
    res = {k: round(float(a[m].mean()), 5) for k, m in masks.items() if m.sum() > 0}
    return res, per, a


def _eval_arm(label: str, ckpt: Path, out_dir: Path, device: torch.device, w1_pack) -> tuple[dict, dict[str, pl.DataFrame]]:
    t0 = time.monotonic()
    model = _load_tc(ckpt, device)
    arm_dir = out_dir / label
    arm_dir.mkdir(parents=True, exist_ok=True)
    res: dict = {"ckpt": str(ckpt)}
    dfs: dict[str, pl.DataFrame] = {}

    # 1. SwapGuard NP500-k64 + ZeroCE
    res["swapguard_k64"] = _eval_k64_sg_and_zeroce(model, arm_dir, device)
    print(f"[{label} SG+ZeroCE] {json.dumps(res['swapguard_k64'])}", flush=True)

    # 2. H1-k128 (154q primary, 0% CE) — exact same inputs as eval_v3_sev2_rag.py
    h1_in = check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/h1-k128-input")
    h1_ev = check_unsealed(DATA / "tmp/iso_unified_20261124/eval/h1-k128")
    h1_lbl_b = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    h1_lbl_c = pl.read_parquet(h1_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    prim_h1 = h1_lbl_b["bag_id"].implode()
    h1_b = pl.read_parquet(h1_in / "bags.parquet").filter(pl.col("bag_id").is_in(prim_h1))
    h1_c = pl.read_parquet(h1_in / "lists_s3.parquet").filter(pl.col("bag_id").is_in(prim_h1))
    if "formula" not in h1_c.columns:
        h1_f = pl.read_parquet(h1_in / "read-table/table.parquet", columns=["qid", "row", "formula"]).unique(["qid", "row"])
        h1_c = h1_c.join(h1_f.cast({"qid": h1_c.schema["qid"], "row": h1_c.schema["row"]}), on=["qid", "row"], how="left")
    h1_c = h1_c.join(h1_lbl_c, on=["bag_id", "qid", "ik14"], how="left").with_columns(pl.col("is_true").fill_null(False))
    h1_sc, _, _ = score_panel_with_cache(
        model, h1_b, h1_c, h1_in / "read-table/spectra", h1_in / "read-table/packed", FP_ROOT / "h1-k128", device,
        id_col="bag_id", row_col="row", chunk_cands=64, batch_queries=8, eval_s_max=12, eval_p_max=160,
        sort_scans=True,
    )
    res["h1_k128"] = _xf_sf_metrics(h1_sc, "bag_id", h1_lbl_b.height)
    dfs["h1_k128"] = h1_sc
    print(f"[{label} H1-k128] {json.dumps(res['h1_k128'])}", flush=True)

    # 3. NP500-k128 (500q primary) — exact same inputs as eval_v3_sev2_rag.py
    np_in = check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input")
    np_ev = check_unsealed(DATA / "tmp/iso_unified_20261124/eval/np500-k128")
    np_lbl_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    np_lbl_c = pl.read_parquet(np_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    prim_np = np_lbl_b["bag_id"].implode()
    np_b = pl.read_parquet(np_in / "bags.parquet").filter(pl.col("bag_id").is_in(prim_np))
    np_c = (
        pl.read_parquet(np_in / "lists_s3.parquet")
        .filter(pl.col("bag_id").is_in(prim_np))
        .join(np_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
        .with_columns(pl.col("is_true").fill_null(False))
    )
    if "formula" not in np_c.columns:
        np_f = pl.read_parquet(np_in / "read-table/table.parquet", columns=["qid", "row", "formula"]).unique(["qid", "row"])
        np_c = np_c.join(np_f.cast({"qid": np_c.schema["qid"], "row": np_c.schema["row"]}), on=["qid", "row"], how="left")
    np_sc, _, _ = score_panel_with_cache(
        model, np_b, np_c, np_in / "read-table/spectra", np_in / "read-table/packed", FP_ROOT / "np500", device,
        id_col="bag_id", row_col="row", chunk_cands=64, batch_queries=8, eval_s_max=12, eval_p_max=160,
        sort_scans=True,
    )
    res["np500_k128"] = _xf_sf_metrics(np_sc, "bag_id", np_lbl_b.height)
    dfs["np500_k128"] = np_sc
    print(f"[{label} NP500-k128] {json.dumps(res['np500_k128'])}", flush=True)

    # 4. W1 full — exact same inputs as eval_v3_sev2_rag.py
    w1_in = check_unsealed(DATA / "tmp/iso_rag_20261125/wide-donors/w1-input")
    w1_pk = check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed")
    w1_b = pl.read_parquet(w1_in / "bags.parquet")
    w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
    if "formula" not in w1_c.columns:
        rt_f = pl.read_parquet(w1_pk / "table.parquet", columns=["qid", "row", "formula"]).unique(["qid", "row"])
        w1_c = w1_c.join(rt_f.cast({"qid": w1_c.schema["qid"], "row": w1_c.schema["row"]}), on=["qid", "row"], how="left")
    w1_sc, _, _ = score_panel_with_cache(
        model, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed", FP_ROOT / "w1", device,
        id_col="bag_id", row_col="row", chunk_cands=64, batch_queries=8, eval_s_max=12, eval_p_max=160,
        sort_scans=True,
    )
    w1_res, _, _ = _w1_slices(w1_sc, w1_pack)
    res["w1"] = w1_res
    dfs["w1"] = w1_sc
    print(f"[{label} W1] {json.dumps(res['w1'])}", flush=True)

    res["wall_s"] = round(time.monotonic() - t0, 1)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res, dfs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v4-ckpt", type=Path, required=True)
    ap.add_argument("--v2-ckpt", type=Path, default=ROOT / "runs/treecross/v2-10x-zeroce/ema_fixed.pt")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with Scope() as scope:
        t0 = time.monotonic()
        w1_pack = load_w1_pack(DATA)
        r_v4, d_v4 = _eval_arm("v4_trunk", args.v4_ckpt, args.out_dir, device, w1_pack)
        r_v2, d_v2 = _eval_arm("v2_trunk", args.v2_ckpt, args.out_dir, device, w1_pack)

        # 5,000-draw paired family-cluster bootstraps (v4 - v2)
        def _align_mrr(df: pl.DataFrame, q_order: pl.DataFrame) -> np.ndarray:
            pq = mrr25_per_query(df, "bag_id", "is_true", "tc_score")
            return q_order.join(pq, on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()

        h1_q = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet").filter(
            pl.col("variant") == "primary"
        ).select("bag_id", pl.col("truth_key").alias("_fam"))
        np_q = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet").filter(
            pl.col("variant") == "primary"
        ).select("bag_id", pl.col("truth_key").alias("_fam"))

        _, per4, v4_w = _w1_slices(d_v4["w1"], w1_pack)
        _, _, v2_w = _w1_slices(d_v2["w1"], w1_pack)
        fams_w = per4["truth_key"].to_numpy()
        masks_w = {
            "w1_strict": np.ones(per4.height, dtype=bool),
            "w1_disj": (~per4["any_candidate_identity_donor"]).to_numpy(),
            "w1_envnp": (per4["pool"] == "np").to_numpy(),
            "w1_c1": (per4["cls"] == "C1").to_numpy(),
            "w1_c2": (per4["cls"] == "C2").to_numpy(),
            "w1_c3": (per4["cls"] == "C3").to_numpy(),
            "w1_e180": (per4["pool"] == "e180").to_numpy(),
        }
        boots = {
            "h1_k128": paired_family_bootstrap(
                _align_mrr(d_v4["h1_k128"], h1_q), _align_mrr(d_v2["h1_k128"], h1_q), h1_q["_fam"].to_numpy()
            ),
            "np500_k128": paired_family_bootstrap(
                _align_mrr(d_v4["np500_k128"], np_q), _align_mrr(d_v2["np500_k128"], np_q), np_q["_fam"].to_numpy()
            ),
            **{k: paired_family_bootstrap(v4_w[m], v2_w[m], fams_w[m]) for k, m in masks_w.items() if m.sum() > 0},
        }

        report = {
            "v4_trunk": r_v4,
            "v2_trunk": r_v2,
            "bootstraps_v4_minus_v2": boots,
            "total_wall_s": round(time.monotonic() - t0, 1),
            "usage": scope.report(),
        }
        (args.out_dir / "s1_gate_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print("S1 GATE SUMMARY:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
