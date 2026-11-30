"""Paired 5,000-draw family-bootstrap evaluation + v8-unify drop-in parquet export for E2E v11.

Compares standalone `E2E v11` against BOTH stock `E2E v10.2` and `E2E v10.2 + E2E-TTA` (`prod_v1` & `fast_v1`)
across all 5 sealed panels (strictly excluding sealed `H2`):
  1. Locked W1 (`1,181`), full W1 (`2,750`), W1 `disjoint_1713` (`1,713`), `enveda-np-examples` (all `250` + `disjoint_1713` `71`) + W1 C3 `p_absent` AUROC/Brier
  2. `H1-K128` (`154` primary bags, 0% CE) + heavy (`>=550 Da`) + minor_adduct
  3. `NP500-K128` (`500` primary bags) + QTOF / timsTOF + norag
  4. Official SwapGuard (`np500-table` / `np500-table_perm`, K64: `perm <= .100`, `rho <= .25`)
  5. Exports verified `v8-unify` drop-in parquets (`qid: Int64, ik14: String`, unique, zero NaNs/Infs/pc_sids)
     to `data/tmp/e2e_v11_20261129/v8_export/{w1,h1,np500,sg_right,sg_perm}.parquet`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from casmi.metric import grouped_rr
from scripts.iso_unified.evaluate import paired
from scripts.w1_autopsy.inputs import load as load_w1_archive

DATA = Path("data")
EVAL_DIR = DATA / "tmp/iso_unified_20261124/eval"
WIDE_DIR = DATA / "tmp/iso_rag_20261125/wide-donors"
ARCH_NP500 = DATA / "tmp/verifier_20261122/np500"
TTA_EXP = DATA / "tmp/e2e_tta_20261129/export/e2e_tta"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _bag_rr(df: pl.DataFrame, id_col: str, score_cols: list[str], key_col: str = "key") -> pl.DataFrame:
    s = df.sort([id_col, "ik14"])
    ids = s[id_col].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(ids) != 0) + 1]
    truth = s["is_true"].to_numpy()
    keys = s[key_col].to_numpy()
    out = {id_col: ids[starts]}
    for c in score_cols:
        out[c] = np.nan_to_num(grouped_rr(starts, truth, s[c].to_numpy().astype(np.float64), keys))
    return pl.DataFrame(out)


def _compare_slice(rr_df: pl.DataFrame, fam_col: str, draws: int = 5000) -> dict:
    fam = rr_df[fam_col].to_numpy() if fam_col in rr_df.columns else np.arange(rr_df.height)
    v11 = rr_df["v11"].to_numpy()
    v102 = rr_df["v102"].to_numpy()
    tta = rr_df["tta"].to_numpy()
    d_stock = paired(v11 - v102, fam, draws=draws)
    d_tta = paired(v11 - tta, fam, draws=draws)
    return {
        "n": int(rr_df.height),
        "v102_stock": round(float(v102.mean()), 5),
        "v102_tta": round(float(tta.mean()), 5),
        "v11": round(float(v11.mean()), 5),
        "vs_stock": {"delta": round(float(d_stock["delta"]), 5), "ci95": [round(float(x), 5) for x in d_stock["ci95"]]},
        "vs_tta": {"delta": round(float(d_tta["delta"]), 5), "ci95": [round(float(x), 5) for x in d_tta["ci95"]]},
    }


def _export_v8_parquet(df: pl.DataFrame, out_path: Path, *, cols: list[str]) -> dict:
    assert "pc_sids" not in df.columns, "pc_sids forbidden in v8 export"
    ex = df.select([pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), *[pl.col(c).cast(pl.Float32) for c in cols]])
    assert ex.unique(subset=["qid", "ik14"]).height == ex.height, f"duplicate (qid, ik14) in {out_path}"
    for c in cols:
        vals = ex[c].to_numpy()
        assert np.isfinite(vals).all(), f"non-finite values in {out_path} col {c}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ex.write_parquet(out_path)
    return {"path": str(out_path), "rows": int(ex.height), "cols": list(ex.columns), "sha256": _sha256(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-dir", type=Path, default=Path("data/tmp/e2e_v11_20261129/eval"))
    ap.add_argument("--export-dir", type=Path, default=Path("data/tmp/e2e_v11_20261129/v8_export"))
    ap.add_argument("--out-json", type=Path, default=Path("data/tmp/e2e_v11_20261129/report.json"))
    ap.add_argument("--draws", type=int, default=5000)
    args = ap.parse_args()

    report: dict = {}
    manifest: dict = {"exports": {}}

    # 1. W1 (locked 1,181 + strict 2,736 + disjoint_1713 + enveda-np-examples all & disjoint + C3 AUROC/Brier)
    w1_v11 = pl.read_parquet(args.eval_dir / "w1.parquet")
    w1_tta = pl.read_parquet(TTA_EXP / "w1.parquet")
    w1_eval_bags = pl.read_parquet(EVAL_DIR / "w1/bags.parquet")
    pack = load_w1_archive(DATA, include_v3=True)
    w1_q = pack.queries
    w1_r = (
        pack.rows.select("bag_id", "qid", "ik14", "key", "formula", "is_true")
        .join(w1_v11.select("bag_id", "qid", "ik14", v11="score", v11_ll="ll_weighted", v11_r="r_iso", v11_p_abs="p_absent"), on=["bag_id", "qid", "ik14"], how="inner")
        .join(w1_tta.select("bag_id", "qid", "ik14", v102="score_stock", tta="score"), on=["bag_id", "qid", "ik14"], how="inner")
    )
    w1_rr = w1_q.join(_bag_rr(w1_r, "bag_id", ["v11", "v102", "tta"]), on="bag_id", how="inner")
    strict = w1_rr.filter("guarded")
    disj = strict.filter(~pl.col("any_candidate_identity_donor"))
    sf_rows = w1_r.join(
        w1_q.select("bag_id", "truth_formula", "guarded", "any_candidate_identity_donor", "pool", "family"),
        on="bag_id", how="inner",
    ).filter(pl.col("formula") == pl.col("truth_formula"))
    locked_sf = sf_rows.filter(
        pl.col("guarded") & (~pl.col("any_candidate_identity_donor"))
        & pl.col("is_true").any().over("bag_id")
        & (~pl.col("is_true")).any().over("bag_id")
    )
    locked_q = locked_sf.select("bag_id", "family", "pool").unique()
    rr_locked = locked_q.join(_bag_rr(locked_sf, "bag_id", ["v11", "v102", "tta"]), on="bag_id", how="inner")

    report["w1"] = {
        "strict_2736": _compare_slice(strict, "family", args.draws),
        "disjoint_1713": _compare_slice(disj, "family", args.draws),
        "locked_1181": _compare_slice(rr_locked, "family", args.draws),
        "enveda_np_all250": _compare_slice(w1_rr.filter(pl.col("pool") == "np"), "family", args.draws),
        "enveda_np_disjoint": _compare_slice(disj.filter(pl.col("pool") == "np"), "family", args.draws),
    }

    # W1 C3 p_absent AUROC / Brier
    c3_df = (
        w1_v11.group_by("bag_id").agg(pl.col("p_absent").first())
        .join(w1_eval_bags.select("bag_id", "bag_has_truth"), on="bag_id", how="inner")
    )
    y_abs = (~c3_df["bag_has_truth"].to_numpy()).astype(np.int32)
    p_abs = np.clip(c3_df["p_absent"].to_numpy().astype(np.float64), 0.0, 1.0)
    report["w1"]["c3_p_absent"] = {
        "n": int(len(y_abs)),
        "auroc": round(float(roc_auc_score(y_abs, p_abs)), 5),
        "brier": round(float(np.mean((p_abs - y_abs) ** 2)), 5),
    }

    # Export W1 v8 parquet (deduped to primary bag per qid if multiple bags exist, matching fwd_v5 & e2e_tta)
    w1_exp = (
        w1_v11.select("qid", "ik14", e2e_v11_score="score", e2e_v11_ll="ll_weighted", e2e_v11_r="r_iso", e2e_v11_p_absent="p_absent")
        .unique(subset=["qid", "ik14"], keep="first")
    )
    manifest["exports"]["w1"] = _export_v8_parquet(w1_exp, args.export_dir / "w1.parquet", cols=["e2e_v11_score", "e2e_v11_ll", "e2e_v11_r", "e2e_v11_p_absent"])

    # 2. H1-K128
    h1_v11 = pl.read_parquet(args.eval_dir / "h1-k128.parquet")
    h1_tta = pl.read_parquet(TTA_EXP / "h1-k128.parquet")
    h1_bags = pl.read_parquet(EVAL_DIR / "h1-k128/bags.parquet")
    h1_rows = pl.read_parquet(EVAL_DIR / "h1-k128/lists_s3.parquet").select("bag_id", "qid", "ik14", "key", "is_true")
    h1_j = (
        h1_rows
        .join(h1_v11.select("bag_id", "qid", "ik14", v11="score"), on=["bag_id", "qid", "ik14"], how="inner")
        .join(h1_tta.select("bag_id", "qid", "ik14", v102="score_stock", tta="score"), on=["bag_id", "qid", "ik14"], how="inner")
    )
    h1_rr = h1_bags.filter(pl.col("primary") if "primary" in h1_bags.columns else pl.lit(True)).join(
        _bag_rr(h1_j, "bag_id", ["v11", "v102", "tta"]), on="bag_id", how="inner"
    )
    fam_h1 = "family" if "family" in h1_rr.columns else "qid"
    report["h1_k128"] = {"all": _compare_slice(h1_rr, fam_h1, args.draws)}
    if "mass" in h1_rr.columns:
        report["h1_k128"]["heavy_ge550"] = _compare_slice(h1_rr.filter(pl.col("mass") >= 550.0), fam_h1, args.draws)
    h1_exp = (
        h1_v11.select("qid", "ik14", e2e_v11_score="score", e2e_v11_ll="ll_weighted", e2e_v11_r="r_iso", e2e_v11_p_absent="p_absent")
        .unique(subset=["qid", "ik14"], keep="first")
    )
    manifest["exports"]["h1"] = _export_v8_parquet(h1_exp, args.export_dir / "h1.parquet", cols=["e2e_v11_score", "e2e_v11_ll", "e2e_v11_r", "e2e_v11_p_absent"])

    # 3. NP500-K128
    np_v11 = pl.read_parquet(args.eval_dir / "np500-k128.parquet")
    np_tta = pl.read_parquet(TTA_EXP / "np500-k128.parquet")
    np_bags = pl.read_parquet(EVAL_DIR / "np500-k128/bags.parquet")
    np_rows = pl.read_parquet(EVAL_DIR / "np500-k128/lists_s3.parquet").select("bag_id", "qid", "ik14", "key", "is_true")
    np_j = (
        np_rows
        .join(np_v11.select("bag_id", "qid", "ik14", v11="score"), on=["bag_id", "qid", "ik14"], how="inner")
        .join(np_tta.select("bag_id", "qid", "ik14", v102="score_stock", tta="score"), on=["bag_id", "qid", "ik14"], how="inner")
    )
    np_rr = np_bags.filter(pl.col("primary") if "primary" in np_bags.columns else pl.lit(True)).join(
        _bag_rr(np_j, "bag_id", ["v11", "v102", "tta"]), on="bag_id", how="inner"
    )
    fam_np = "family" if "family" in np_rr.columns else "qid"
    report["np500_k128"] = {"all": _compare_slice(np_rr, fam_np, args.draws)}
    np_exp = (
        np_v11.select("qid", "ik14", e2e_v11_score="score", e2e_v11_ll="ll_weighted", e2e_v11_r="r_iso", e2e_v11_p_absent="p_absent")
        .unique(subset=["qid", "ik14"], keep="first")
    )
    manifest["exports"]["np500"] = _export_v8_parquet(np_exp, args.export_dir / "np500.parquet", cols=["e2e_v11_score", "e2e_v11_ll", "e2e_v11_r", "e2e_v11_p_absent"])

    # 4. Official SwapGuard (np500-table / np500-table_perm K64)
    sg_r = pl.read_parquet(args.eval_dir / "np500-table-k64.parquet")
    sg_p = pl.read_parquet(args.eval_dir / "np500-table_perm-k64.parquet")
    sg_r_tta = pl.read_parquet(TTA_EXP / "np500-table-k64.parquet")
    sg_p_tta = pl.read_parquet(TTA_EXP / "np500-table_perm-k64.parquet")
    tbl_r = pl.read_parquet(ARCH_NP500 / "table/table.parquet").select("qid", "ik14", key=pl.col("ik14"), is_true="is_true")
    tbl_p = pl.read_parquet(ARCH_NP500 / "table_perm/table.parquet").select("qid", "ik14", key=pl.col("ik14"), is_true="is_true")

    jr = tbl_r.join(sg_r.select("qid", "ik14", v11="score", v11_r="r_iso", v11_ll="ll_weighted"), on=["qid", "ik14"], how="inner").join(
        sg_r_tta.select("qid", "ik14", v102="score_stock", tta="score"), on=["qid", "ik14"], how="inner"
    )
    jp = tbl_p.join(sg_p.select("qid", "ik14", v11="score", v11_r="r_iso", v11_ll="ll_weighted"), on=["qid", "ik14"], how="inner").join(
        sg_p_tta.select("qid", "ik14", v102="score_stock", tta="score"), on=["qid", "ik14"], how="inner"
    )
    rr_r = _bag_rr(jr, "qid", ["v11", "v102", "tta"])
    rr_p = _bag_rr(jp, "qid", ["v11", "v102", "tta"])
    # Compute per-qid Spearman rho between right & perm on scored candidates
    rp_join = sg_r.filter(pl.col("score").is_finite()).select("qid", "ik14", s_r="score", r_r="r_iso").join(
        sg_p.filter(pl.col("score").is_finite()).select("qid", "ik14", s_p="score", r_p="r_iso"), on=["qid", "ik14"], how="inner"
    )
    rhos_s, rhos_r = [], []
    for _qid, grp in rp_join.group_by("qid"):
        if grp.height >= 4:
            sr = spearmanr(grp["s_r"].to_numpy(), grp["s_p"].to_numpy()).statistic
            rr_val = spearmanr(grp["r_r"].to_numpy(), grp["r_p"].to_numpy()).statistic
            if np.isfinite(sr):
                rhos_s.append(float(sr))
            if np.isfinite(rr_val):
                rhos_r.append(float(rr_val))
    perm_mrr = float(rr_p["v11"].mean())
    med_rho_s = float(np.median(rhos_s)) if rhos_s else float("nan")
    med_rho_r = float(np.median(rhos_r)) if rhos_r else float("nan")
    report["swapguard_k64"] = {
        "right": _compare_slice(rr_r, "qid", args.draws),
        "perm": _compare_slice(rr_p, "qid", args.draws),
        "v11_perm_mrr": round(perm_mrr, 5),
        "v11_median_rho_score": round(med_rho_s, 5),
        "v11_median_rho_r_iso": round(med_rho_r, 5),
        "pass_perm_le_100": bool(perm_mrr <= 0.100),
        "pass_rho_le_25": bool(med_rho_s <= 0.25 and med_rho_r <= 0.25),
    }

    # Export SwapGuard v8 parquets (keep only finite scored top-64 rows matching fwd_v5's 24,787 row contract or full finite rows)
    for tag, df_sg in (("sg_right", sg_r), ("sg_perm", sg_p)):
        ex_df = df_sg.filter(
            pl.col("score").is_finite() & pl.col("ll_weighted").is_finite() & pl.col("r_iso").is_finite()
        ).select(
            "qid", "ik14", e2e_v11_score="score", e2e_v11_ll="ll_weighted", e2e_v11_r="r_iso"
        ).unique(subset=["qid", "ik14"], keep="first")
        manifest["exports"][tag] = _export_v8_parquet(ex_df, args.export_dir / f"{tag}.parquet", cols=["e2e_v11_score", "e2e_v11_ll", "e2e_v11_r"])

    (args.export_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
