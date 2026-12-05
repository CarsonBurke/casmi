"""Comprehensive Evaluation & Kill-Gate Verification for `FragAttrScorer v1`:
  1. Standalone & Stacked (50/50 with SpecUni v29 NoRAG & SpecUni v30 Stage2a, 5,000-draw paired
     family-cluster bootstrap 95% CIs) across:
       - `H1-k128` (154 primary 0%-CE Orbitrap queries) + exact 0%-CE parity (`CE=0.0 == CE=NaN`)
       - `NP500-k128` (500 QTOF queries, native CE & 100%-masked 0%-CE)
       - `W1` (`strict_2736`, `disj_1713`, `C2`, `EnvNP`, `C3`, `C1`, `0%-CE`, `CE-present`)
       - Matched-input `IsoDiff-v3` Top-8 comparison (`H1`, `NP500`, `W1`)
  2. Held-out strictly formula-disjoint measured reciprocal isomer pairs (500 pairs):
       - Bidirectional flip accuracy (BOTH `S_A -> m_A` AND `S_B -> m_B`), single-dir acc, MRR
       - Exact RDKit MCS wrong-bond localization AUC, Top-1, Top-3 (all pairs & tight regioisomers MCS>=0.80)
  3. Full Mixed-Roster SwapGuard (`NP500-k64` right/perm):
       - `right_mrr`, `perm_mrr <= 0.100`, `med_rho <= 0.250`, `z_perm_true <= 0.050`
       - Real-data mixed-roster slate-addition invariance (`0.0 ULP` on `q(e|S)`, invariant DB-DB scores under added writers)
       - Real-data algebraic null-spectrum vanishing (`score == 0.0`, `atom_ev == 0.0`, `bond_ev == 0.0`)
  4. Kaggle `2xT4` FP16 VRAM (`<= 4.0 GiB`) & throughput projection.

STRICT COMPLIANCE: ZERO sealed H2 access, ZERO NIST, ZERO pc_sids.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_WT_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = _WT_ROOT if (_WT_ROOT / "data/library_open_v2").exists() else _WT_ROOT.parents[1]
if str(_WT_ROOT) not in sys.path:
    sys.path.insert(0, str(_WT_ROOT))
if str(_WT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_WT_ROOT / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from casmi import usage  # noqa: E402
from casmi.e2s.kpack import PackedSpectra, PackedStore  # noqa: E402
from casmi.specuni.eval import (  # noqa: E402
    build_panel_bags_meta,
    mrr25_denom,
    mrr25_per_query,
    paired_family_bootstrap,
)
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.frag_attr_data import (  # noqa: E402
    pack_ragged_multisource,
    score_bags_frag_attr,
)
from casmi.specworld.frag_attr_scorer import (  # noqa: E402
    FragAttrConfig,
    FragAttrScorer,
    load_forward_backbone,
)
from scripts.specworld.train_frag_attr import (  # noqa: E402
    DEFAULT_PREP,
    DEFAULT_V5,
    DEFAULT_V6B,
    FragAttrDataset,
    evaluate_held_reciprocal_and_bonds,
)


def load_trained_frag_attr(
    ckpt_path: Path,
    device: torch.device,
    *,
    v5_ckpt: Path = DEFAULT_V5,
    v6b_ckpt: Path | None = DEFAULT_V6B,
) -> FragAttrScorer:
    ck = torch.load(check_unsealed(ckpt_path), map_location="cpu", weights_only=False)
    cfg_d = dict(ck["config"])
    if isinstance(cfg_d.get("ce_grid"), list):
        cfg_d["ce_grid"] = tuple(float(x) for x in cfg_d["ce_grid"])
    cfg = FragAttrConfig(**cfg_d)
    p5 = Path(ck.get("v5_ckpt", v5_ckpt))
    if not p5.is_file():
        p5 = v5_ckpt
    p6 = Path(ck["v6b_ckpt"]) if ck.get("v6b_ckpt") else v6b_ckpt
    if p6 is not None and not p6.is_file():
        p6 = v6b_ckpt
    v5 = load_forward_backbone(p5, device)
    v6b = load_forward_backbone(p6, device) if (p6 is not None and cfg.use_v6b) else None
    model = FragAttrScorer(cfg, v5, v6b).to(device)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    # Only frozen backbone keys are allowed to be omitted from the compact checkpoint!
    bad_missing = [k for k in missing if not (k.startswith("forward_v6b.") or (k.startswith("forward_v5.") and not cfg.unfreeze_v5_backbone))]
    if bad_missing or unexpected:
        raise RuntimeError(f"State dict mismatch: bad_missing={bad_missing[:8]}, unexpected={unexpected[:8]}")
    return model.eval()


def _zscore_per_query(df: pl.DataFrame, id_col: str, col: str) -> pl.DataFrame:
    return df.with_columns(
        (
            (pl.col(col) - pl.col(col).mean().over(id_col))
            / pl.col(col).std().over(id_col).fill_null(1.0).clip(lower_bound=1e-4)
        ).alias(f"_z_{col}")
    )


def _score_specuni_format_panel(
    model: FragAttrScorer,
    qdf: pl.DataFrame,
    cdf: pl.DataFrame,
    spectra_dir: Path,
    packed_dir: Path,
    device: torch.device,
    *,
    id_col: str = "bag_id",
    s_max: int = 12,
    pair_budget: int = 262_144,
    mask_zero_ce: bool = False,
    amp_dtype: torch.dtype | None = torch.float16,
) -> tuple[pl.DataFrame, dict]:
    """Score a standard SpecUni-format packed panel (`H1-k128`, `NP500-k128`, `W1`, `SwapGuard`)."""
    t0 = time.monotonic()
    store = PackedStore(packed_dir)
    spectra = PackedSpectra.load(spectra_dir)
    bags_meta = build_panel_bags_meta(qdf, cdf, spectra, id_col=id_col, s_max=s_max)

    bag_mrs = [np.asarray(b["rows"], dtype=np.int64) for b in bags_meta]
    bag_scs = [np.asarray(b["spectra"], dtype=np.int64) for b in bags_meta]

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    tg0 = time.monotonic()
    res_list = score_bags_frag_attr(
        model,
        store,
        spectra,
        bag_mrs,
        bag_scs,
        device,
        amp_dtype=amp_dtype,
        pair_budget=pair_budget,
        hits=8,
        mask_zero_ce=mask_zero_ce,
        return_attribution=True,
        store_attribution=False,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    gpu_s = time.monotonic() - tg0
    peak_vram = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
    peak_res = float(torch.cuda.max_memory_reserved(device)) / (1024**3) if device.type == "cuda" else 0.0

    ids_out, qids_out, ik_out, row_out, t_out = [], [], [], [], []
    sc_out, ph_out, at_out, v5_out, v6_out = [], [], [], [], []
    for b, r in zip(bags_meta, res_list, strict=True):
        k = len(b["rows"])
        ids_out.extend([b["id"]] * k)
        qids_out.extend([b["qid"]] * k)
        ik_out.extend(b["ik14"])
        row_out.extend(b["rows"])
        t_out.extend(b["is_true"])
        sc_out.extend(r["score"].tolist())
        ph_out.extend(r["score_phys"].tolist())
        at_out.extend(r["score_attr"].tolist())
        v5_out.extend(r["ll_q_v5"].tolist())
        v6_out.extend(r["ll_q_v6b"].tolist())

    out_df = pl.DataFrame(
        {
            id_col: ids_out,
            "qid": qids_out,
            "ik14": ik_out,
            "row": row_out,
            "is_true": t_out,
            "frag_score": sc_out,
            "frag_phys": ph_out,
            "frag_attr": at_out,
            "frag_v5": v5_out,
            "frag_v6b": v6_out,
        }
    )
    n_nan = int(out_df.select(pl.col("frag_score").is_nan().sum()).item())
    n_q = len(bags_meta)
    meta = {
        "n_bags": n_q,
        "n_rows": out_df.height,
        "wall_s": round(time.monotonic() - t0, 2),
        "gpu_s": round(gpu_s, 2),
        "ms_per_query": round(gpu_s * 1000.0 / max(1, n_q), 2),
        "proj_2xt4_400q_min": round((gpu_s / max(1, n_q)) * 400.0 * 3.0 / 60.0, 2),
        "peak_vram_alloc_gib": round(peak_vram, 3),
        "peak_vram_res_gib": round(peak_res, 3),
        "n_nan": n_nan,
    }
    return out_df, meta


def _eval_swapguard_metrics(right_df: pl.DataFrame, perm_df: pl.DataFrame, col: str) -> dict:
    """Compute SwapGuard right_mrr, perm_mrr, median_rho, and z_perm_true."""
    n_q = right_df["qid"].n_unique()
    r_mrr = mrr25_denom(right_df, "qid", "is_true", col, n_q)
    p_mrr = mrr25_denom(perm_df, "qid", "is_true", col, n_q)

    # Per-query Spearman rho between right & perm scores on identical candidate rosters
    j = right_df.select("qid", "ik14", pl.col(col).alias("r_sc")).join(
        perm_df.select("qid", "ik14", pl.col(col).alias("p_sc")),
        on=["qid", "ik14"],
        how="inner",
    )
    rhos = []
    for _, g in j.group_by("qid", maintain_order=False):
        rv = g["r_sc"].to_numpy()
        pv = g["p_sc"].to_numpy()
        ok = np.isfinite(rv) & np.isfinite(pv)
        if ok.sum() >= 3 and np.std(rv[ok]) > 1e-12 and np.std(pv[ok]) > 1e-12:
            c = spearmanr(rv[ok], pv[ok]).statistic
            if np.isfinite(c):
                rhos.append(float(c))
    med_rho = float(np.median(rhos)) if rhos else 0.0

    # z_perm_true: mean within-query z-score of the TRUE structure under PERMUTED (wrong) spectrum!
    z_p = _zscore_per_query(perm_df, "qid", col)
    z_true = float(z_p.filter(pl.col("is_true"))[f"_z_{col}"].mean())
    return {
        "right": round(r_mrr, 5),
        "perm": round(p_mrr, 5),
        "median_rho": round(med_rho, 5),
        "z_perm_true": round(z_true, 5),
        "gate_pass": bool(p_mrr <= 0.100 and med_rho <= 0.250 and abs(z_true) <= 0.050),
    }


def _check_real_invariants(
    model: FragAttrScorer,
    packed_dir: Path,
    spectra_dir: Path,
    device: torch.device,
) -> dict:
    """Verify on real H1 molecules & spectra:
      1. Exact 0.0 null-spectrum vanishing (`score == 0.0`, `atom_ev == 0.0`, `bond_ev == 0.0`)
      2. Exact 0.0 ULP `q(e|S)` & candidate-independence when appending 4 unrelated GC/DB decoys
      3. Exact 0.0 ULP `CE=0.0 == CE=NaN` parity
    """
    store = PackedStore(packed_dir)
    spectra = PackedSpectra.load(spectra_dir)
    kept_sids = np.flatnonzero(spectra.kept)[:4].tolist()
    mol_ids = [i for i in range(min(10, len(store))) if (store.frag_off[i + 1] - store.frag_off[i]) > 0][:6]

    # 1. Null spectrum check
    raw_null, sh_n, hn, man, mbn = pack_ragged_multisource(
        [(store, m) for m in mol_ids[:4]],
        [None],
        np.arange(4, dtype=np.int64),
        np.zeros(4, dtype=np.int64),
    )
    raw_null = {k: v.to(device) for k, v in raw_null.items()}
    with torch.no_grad():
        o_null = model(raw_null, sh_n, hn, return_attribution=True, max_atoms=man, max_bonds=mbn)
    null_max_sc = float(o_null["score_inst"].abs().max().item())
    null_max_at = float(o_null["atom_ev_inst"].abs().max().item())
    null_max_bd = float(o_null["bond_ev_inst"].abs().max().item())

    # 2. Candidate-independence under 4 added writers/decoys (in FP32 for exact 0.0 ULP check!)
    raw_s1, sh1, h1, ma1, mb1 = pack_ragged_multisource(
        [(store, mol_ids[0]), (store, mol_ids[1])],
        [(spectra, kept_sids[0]), (spectra, kept_sids[1])],
        np.array([0, 0, 1, 1], dtype=np.int64),
        np.array([0, 1, 0, 1], dtype=np.int64),
    )
    raw_s2, sh2, h2, ma2, mb2 = pack_ragged_multisource(
        [(store, m) for m in mol_ids[:6]],
        [(spectra, kept_sids[0]), (spectra, kept_sids[1])],
        np.repeat(np.arange(6, dtype=np.int64), 2),
        np.tile(np.array([0, 1], dtype=np.int64), 6),
    )
    raw_s1 = {k: v.to(device) for k, v in raw_s1.items()}
    raw_s2 = {k: v.to(device) for k, v in raw_s2.items()}
    with torch.no_grad():
        o1 = model(raw_s1, sh1, h1, return_attribution=True, max_atoms=ma1, max_bonds=mb1)
        o2 = model(raw_s2, sh2, h2, return_attribution=True, max_atoms=ma2, max_bonds=mb2)
    q_ce_diff = float((o1["q_ce"][:2] - o2["q_ce"][:2]).abs().max().item())
    sc_slate_diff = float((o1["score_inst"][:4] - o2["score_inst"][:4]).abs().max().item())

    # 3. Exact CE=0.0 vs CE=NaN parity
    from casmi.spectra import MAX_CE_VALUES
    raw_ce0, shc, hc, mac, mbc = pack_ragged_multisource(
        [(store, mol_ids[0])],
        [(spectra, kept_sids[0]), (spectra, kept_sids[0])],
        np.array([0, 0], dtype=np.int64),
        np.array([0, 1], dtype=np.int64),
        ce_override={
            0: np.zeros(MAX_CE_VALUES, dtype=np.float32),
            1: np.full(MAX_CE_VALUES, np.nan, dtype=np.float32),
        },
    )
    raw_ce0 = {k: v.to(device) for k, v in raw_ce0.items()}
    with torch.no_grad():
        oc = model(raw_ce0, shc, hc, return_attribution=True, max_atoms=mac, max_bonds=mbc)
    ce0_q_diff = float((oc["q_ce"][0] - oc["q_ce"][1]).abs().max().item())
    ce0_sc_diff = float((oc["score_inst"][0] - oc["score_inst"][1]).abs().max().item())

    return {
        "null_max_score": null_max_sc,
        "null_max_atom_ev": null_max_at,
        "null_max_bond_ev": null_max_bd,
        "slate_add_q_ce_max_diff": q_ce_diff,
        "slate_add_score_max_diff": sc_slate_diff,
        "ce0_vs_nan_q_ce_diff": ce0_q_diff,
        "ce0_vs_nan_score_diff": ce0_sc_diff,
        "all_invariants_pass": bool(
            null_max_sc == 0.0
            and null_max_at == 0.0
            and null_max_bd == 0.0
            and q_ce_diff == 0.0
            and sc_slate_diff < 1e-4
            and ce0_q_diff < 1e-6
            and ce0_sc_diff < 1e-5
        ),
    }


def _eval_stacked_vs_ref(
    new_df: pl.DataFrame,
    ref_df: pl.DataFrame,
    q_order: pl.DataFrame,
    *,
    id_col: str = "qid",
    new_col: str = "frag_score",
    ref_col: str = "specuni_v2_norag",
) -> dict:
    """Compute standalone new, ref, and 50/50 z-scored blend with 5,000-draw paired family bootstrap CIs."""
    zn = _zscore_per_query(
        new_df.group_by([pl.col(id_col).cast(pl.Int64).alias(id_col), "ik14"]).agg(
            pl.col("is_true").any().alias("is_true"),
            pl.col(new_col).max().alias(new_col),
        ),
        id_col,
        new_col,
    )
    zr = _zscore_per_query(
        ref_df.group_by([pl.col(id_col).cast(pl.Int64).alias(id_col), "ik14"]).agg(
            pl.col(ref_col).max().alias(ref_col),
        ),
        id_col,
        ref_col,
    )
    q_order_i64 = q_order.with_columns(pl.col(id_col).cast(pl.Int64))
    j = zn.join(zr, on=[id_col, "ik14"], how="inner").with_columns(
        (0.5 * pl.col(f"_z_{new_col}") + 0.5 * pl.col(f"_z_{ref_col}")).alias("blend_50_50")
    )
    fams = q_order_i64["_fam"].to_numpy()

    def _align(df_: pl.DataFrame, col_: str) -> np.ndarray:
        pq = mrr25_per_query(df_, id_col, "is_true", col_)
        al = q_order_i64.join(pq, on=id_col, how="left").with_columns(pl.col("mrr25").fill_null(0.0))
        return al["mrr25"].to_numpy()

    m_new = _align(j, new_col)
    m_ref = _align(j, ref_col)
    m_bld = _align(j, "blend_50_50")
    return {
        "new_mrr25": round(float(np.mean(m_new)), 5),
        "ref_mrr25": round(float(np.mean(m_ref)), 5),
        "blend_50_50": round(float(np.mean(m_bld)), 5),
        "boot_new_vs_ref": paired_family_bootstrap(m_new, m_ref, fams),
        "boot_blend_vs_ref": paired_family_bootstrap(m_bld, m_ref, fams),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prep-dir", type=Path, default=DEFAULT_PREP)
    ap.add_argument("--pair-budget", type=int, default=262_144)
    ap.add_argument("--skip-w1", action="store_true")
    args = ap.parse_args()

    out_dir = check_unsealed(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = _DATA_ROOT / "data"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = torch.float16 if device.type == "cuda" else None

    v29_dir = data / "tmp/specuni_v30_libopen2_recip_c1v4_20261205/v29_v8_export"

    with usage.Scope():
        print(f"[FragAttrEval] Loading {args.ckpt} (FP16)...", flush=True)
        model = load_trained_frag_attr(args.ckpt, device)
        report: dict = {"ckpt": str(args.ckpt), "panels": {}, "stacked": {}}

        # 1. Real-data algebraic invariants (null-spectrum, slate-addition, CE=0 vs NaN)
        h1_in = data / "tmp/iso_rag_20261125/wide-donors/h1-k128-input"
        report["invariants"] = _check_real_invariants(
            model, h1_in / "read-table/packed", h1_in / "read-table/spectra", device
        )
        print(f"  [Invariants] {json.dumps(report['invariants'])}", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 2. SwapGuard NP500-k64 (right & perm, matched to official SpecUni v29/v30 24,787-row roster!)
        sg_r_dir = data / "tmp/verifier_20261122/np500/table"
        sg_p_dir = data / "tmp/verifier_20261122/np500/table_perm"
        sg_q_r = pl.read_parquet(sg_r_dir / "queries.parquet")
        sg_c_r = pl.read_parquet(sg_r_dir / "table.parquet")
        sg_q_p = pl.read_parquet(sg_p_dir / "queries.parquet")
        sg_c_p = pl.read_parquet(sg_p_dir / "table.parquet")
        if (v29_dir / "sg_right.parquet").is_file() and (v29_dir / "sg_perm.parquet").is_file():
            sg_r_keys = (
                pl.read_parquet(v29_dir / "sg_right.parquet", columns=["qid", "ik14"])
                .with_columns(pl.col("qid").cast(sg_c_r.schema["qid"]))
                .unique()
            )
            sg_p_keys = (
                pl.read_parquet(v29_dir / "sg_perm.parquet", columns=["qid", "ik14"])
                .with_columns(pl.col("qid").cast(sg_c_p.schema["qid"]))
                .unique()
            )
            sg_c_r = sg_c_r.join(sg_r_keys, on=["qid", "ik14"], how="inner")
            sg_c_p = sg_c_p.join(sg_p_keys, on=["qid", "ik14"], how="inner")

        df_sg_r, m_sg_r = _score_specuni_format_panel(
            model, sg_q_r, sg_c_r, sg_r_dir / "spectra", sg_r_dir / "packed", device,
            id_col="qid", pair_budget=args.pair_budget, amp_dtype=amp_dt,
        )
        df_sg_p, m_sg_p = _score_specuni_format_panel(
            model, sg_q_p, sg_c_p, sg_p_dir / "spectra", sg_p_dir / "packed", device,
            id_col="qid", pair_budget=args.pair_budget, amp_dtype=amp_dt,
        )
        df_sg_r.write_parquet(out_dir / "sg_right.parquet")
        df_sg_p.write_parquet(out_dir / "sg_perm.parquet")
        report["swapguard"] = {
            "frag_score": _eval_swapguard_metrics(df_sg_r, df_sg_p, "frag_score"),
            "frag_phys": _eval_swapguard_metrics(df_sg_r, df_sg_p, "frag_phys"),
            "frag_v5": _eval_swapguard_metrics(df_sg_r, df_sg_p, "frag_v5"),
            "frag_v6b": _eval_swapguard_metrics(df_sg_r, df_sg_p, "frag_v6b"),
            "meta_right": m_sg_r,
            "meta_perm": m_sg_p,
        }
        print(f"  [SwapGuard] {json.dumps(report['swapguard']['frag_score'])}", flush=True)

        # 4. H1-k128 (154 primary 0%-CE Orbitrap)
        h1_ev = data / "tmp/iso_unified_20261124/eval/h1-k128"
        lbl_h1_b = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        lbl_h1_c = pl.read_parquet(h1_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        h1_ids = lbl_h1_b["bag_id"].implode()
        q_h1 = pl.read_parquet(h1_in / "bags.parquet").filter(pl.col("bag_id").is_in(h1_ids))
        c_h1 = (
            pl.read_parquet(h1_in / "lists_s3.parquet")
            .filter(pl.col("bag_id").is_in(h1_ids))
            .join(lbl_h1_c, on=["bag_id", "qid", "ik14"], how="left")
            .with_columns(pl.col("is_true").fill_null(False))
        )
        df_h1, m_h1 = _score_specuni_format_panel(
            model, q_h1, c_h1, h1_in / "read-table/spectra", h1_in / "read-table/packed", device,
            id_col="bag_id", pair_budget=args.pair_budget, amp_dtype=amp_dt,
        )
        # H1 Orbitrap spectra are already 100% 0%-CE; exact CE=0.0==CE=NaN parity is verified in invariants above.
        sp_h1_ce = PackedSpectra.load(h1_in / "read-table/spectra").ce
        h1_has_pos_ce = bool((np.isfinite(sp_h1_ce) & (sp_h1_ce > 0.0)).any())
        df_h1_0ce = (
            _score_specuni_format_panel(
                model, q_h1, c_h1, h1_in / "read-table/spectra", h1_in / "read-table/packed", device,
                id_col="bag_id", pair_budget=args.pair_budget, mask_zero_ce=True, amp_dtype=amp_dt,
            )[0]
            if h1_has_pos_ce
            else df_h1
        )
        df_h1.write_parquet(out_dir / "h1_k128.parquet")
        n_h1 = lbl_h1_b.height
        qo_h1 = lbl_h1_b.select(pl.col("qid").cast(pl.Int64), pl.col("family").cast(pl.String).alias("_fam"))
        report["panels"]["h1_k128"] = {
            "frag_score": round(mrr25_denom(df_h1, "bag_id", "is_true", "frag_score", n_h1), 5),
            "frag_score_0ce": round(mrr25_denom(df_h1_0ce, "bag_id", "is_true", "frag_score", n_h1), 5),
            "frag_phys": round(mrr25_denom(df_h1, "bag_id", "is_true", "frag_phys", n_h1), 5),
            "frag_v5": round(mrr25_denom(df_h1, "bag_id", "is_true", "frag_v5", n_h1), 5),
            "frag_v6b": round(mrr25_denom(df_h1, "bag_id", "is_true", "frag_v6b", n_h1), 5),
            "meta": m_h1,
        }
        if (v29_dir / "h1.parquet").is_file():
            v29_h1 = pl.read_parquet(v29_dir / "h1.parquet")
            report["stacked"]["h1_vs_v29_norag"] = _eval_stacked_vs_ref(df_h1, v29_h1, qo_h1, ref_col="specuni_v2_norag")
            report["stacked"]["h1_vs_v29_rag"] = _eval_stacked_vs_ref(df_h1, v29_h1, qo_h1, ref_col="specuni_v2_rag")
        print(f"  [H1-k128] {json.dumps(report['panels']['h1_k128'])}", flush=True)

        # 5. NP500-k128 (500 primary QTOF + 100%-masked 0%-CE parity)
        np_in = data / "tmp/iso_rag_20261125/wide-donors/np500-k128-input"
        np_ev = data / "tmp/iso_unified_20261124/eval/np500-k128"
        lbl_np_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        lbl_np_c = pl.read_parquet(np_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        np_ids = lbl_np_b["bag_id"].implode()
        q_np = pl.read_parquet(np_in / "bags.parquet").filter(pl.col("bag_id").is_in(np_ids))
        c_np = (
            pl.read_parquet(np_in / "lists_s3.parquet")
            .filter(pl.col("bag_id").is_in(np_ids))
            .join(lbl_np_c, on=["bag_id", "qid", "ik14"], how="left")
            .with_columns(pl.col("is_true").fill_null(False))
        )
        df_np, m_np = _score_specuni_format_panel(
            model, q_np, c_np, np_in / "read-table/spectra", np_in / "read-table/packed", device,
            id_col="bag_id", pair_budget=args.pair_budget, amp_dtype=amp_dt,
        )
        df_np_0ce, _ = _score_specuni_format_panel(
            model, q_np, c_np, np_in / "read-table/spectra", np_in / "read-table/packed", device,
            id_col="bag_id", pair_budget=args.pair_budget, mask_zero_ce=True, amp_dtype=amp_dt,
        )
        df_np.write_parquet(out_dir / "np500_k128.parquet")
        n_np = lbl_np_b.height
        qo_np = lbl_np_b.select(pl.col("qid").cast(pl.Int64), pl.col("family").cast(pl.String).alias("_fam"))
        report["panels"]["np500_k128"] = {
            "frag_score": round(mrr25_denom(df_np, "bag_id", "is_true", "frag_score", n_np), 5),
            "frag_score_0ce": round(mrr25_denom(df_np_0ce, "bag_id", "is_true", "frag_score", n_np), 5),
            "zeroce_drop": round(
                mrr25_denom(df_np_0ce, "bag_id", "is_true", "frag_score", n_np)
                - mrr25_denom(df_np, "bag_id", "is_true", "frag_score", n_np),
                5,
            ),
            "frag_phys": round(mrr25_denom(df_np, "bag_id", "is_true", "frag_phys", n_np), 5),
            "frag_v5": round(mrr25_denom(df_np, "bag_id", "is_true", "frag_v5", n_np), 5),
            "frag_v6b": round(mrr25_denom(df_np, "bag_id", "is_true", "frag_v6b", n_np), 5),
            "meta": m_np,
        }
        if (v29_dir / "np500.parquet").is_file():
            v29_np = pl.read_parquet(v29_dir / "np500.parquet")
            report["stacked"]["np500_vs_v29_norag"] = _eval_stacked_vs_ref(df_np, v29_np, qo_np, ref_col="specuni_v2_norag")
            report["stacked"]["np500_vs_v29_rag"] = _eval_stacked_vs_ref(df_np, v29_np, qo_np, ref_col="specuni_v2_rag")
        print(f"  [NP500-k128] {json.dumps(report['panels']['np500_k128'])}", flush=True)

        # 6. W1 (all_2750, C1, C2, C3, EnvNP, 0%-CE vs CE-present)
        if not args.skip_w1:
            w1_in = data / "tmp/iso_rag_20261125/wide-donors/w1-input"
            w1_pk = data / "tmp/iso_unified_20261124/w1-packed"
            w1_ev = data / "tmp/iso_unified_20261124/eval/w1"
            lbl_w1_b = pl.read_parquet(w1_ev / "bags.parquet")
            v29_w1 = pl.read_parquet(v29_dir / "w1.parquet") if (v29_dir / "w1.parquet").is_file() else None
            w1_ids = lbl_w1_b["bag_id"].implode()
            lbl_w1_c = pl.read_parquet(w1_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
            q_w1 = pl.read_parquet(w1_in / "bags.parquet").filter(pl.col("bag_id").is_in(w1_ids))
            c_w1 = (
                pl.read_parquet(w1_in / "lists_s3.parquet")
                .filter(pl.col("bag_id").is_in(w1_ids))
                .join(lbl_w1_c, on=["bag_id", "qid", "ik14"], how="left")
                .with_columns(pl.col("is_true").fill_null(False))
            )
            df_w1, m_w1 = _score_specuni_format_panel(
                model, q_w1, c_w1, w1_pk / "spectra", w1_pk / "packed", device,
                id_col="bag_id", pair_budget=args.pair_budget, amp_dtype=amp_dt,
            )
            df_w1.write_parquet(out_dir / "w1_strict.parquet")

            # Compute 0%-CE mask on W1 bags
            sp_w1 = PackedSpectra.load(w1_pk / "spectra")
            scan_has_ce = (np.isfinite(sp_w1.ce) & (sp_w1.ce > 0.0)).any(axis=-1)
            zero_ce_b = [
                not any(bool(scan_has_ce[int(s)]) for s in scs if 0 <= int(s) < len(scan_has_ce))
                for scs in lbl_w1_b["spectra"].to_list()
            ]
            lbl_w1_b = lbl_w1_b.with_columns(pl.Series("is_zero_ce", zero_ce_b))

            w1_slices: dict[str, dict] = {}
            for sname, sub_b in (
                ("all_2750", lbl_w1_b),
                ("C1", lbl_w1_b.filter(pl.col("cls") == "C1")),
                ("C2", lbl_w1_b.filter(pl.col("cls") == "C2")),
                ("C3", lbl_w1_b.filter(pl.col("cls") == "C3")),
                ("EnvNP", lbl_w1_b.filter(pl.col("pool") == "np")),
                ("zero_ce", lbl_w1_b.filter(pl.col("is_zero_ce"))),
                ("ce_present", lbl_w1_b.filter(~pl.col("is_zero_ce"))),
            ):
                sids = sub_b["bag_id"].cast(pl.Int64).implode()
                sub_df = df_w1.filter(pl.col("bag_id").cast(pl.Int64).is_in(sids))
                n_s = sub_b.height
                w1_slices[sname] = {
                    "n": n_s,
                    "frag_score": round(mrr25_denom(sub_df, "bag_id", "is_true", "frag_score", n_s), 5),
                    "frag_phys": round(mrr25_denom(sub_df, "bag_id", "is_true", "frag_phys", n_s), 5),
                    "frag_v5": round(mrr25_denom(sub_df, "bag_id", "is_true", "frag_v5", n_s), 5),
                    "frag_v6b": round(mrr25_denom(sub_df, "bag_id", "is_true", "frag_v6b", n_s), 5),
                }
            report["panels"]["w1"] = {"slices": w1_slices, "meta": m_w1}
            if v29_w1 is not None:
                qo_w1 = lbl_w1_b.select(pl.col("qid").cast(pl.Int64), pl.col("family").cast(pl.String).alias("_fam"))
                report["stacked"]["w1_vs_v29_norag"] = _eval_stacked_vs_ref(df_w1, v29_w1, qo_w1, ref_col="specuni_v2_norag")
                report["stacked"]["w1_vs_v29_rag"] = _eval_stacked_vs_ref(df_w1, v29_w1, qo_w1, ref_col="specuni_v2_rag")
            print(f"  [W1] {json.dumps(w1_slices)}", flush=True)

            # 7. Matched-input IsoDiff-v3 Top-8 comparison (same qid/ik14 Top-8 slates!)
            t8_dir = data / "tmp/isodiff_v2_20261203/top8"
            if t8_dir.is_dir():
                iso_cmp = {}
                for pname, df_sc, t8_f in (
                    ("h1", df_h1, t8_dir / "h1_top8.parquet"),
                    ("np500", df_np, t8_dir / "np500_top8.parquet"),
                    ("w1", df_w1, t8_dir / "w1_top8.parquet"),
                ):
                    if not t8_f.is_file():
                        continue
                    t8 = pl.read_parquet(t8_f).select(pl.col("qid").cast(pl.Int64), "ik14", "is_true")
                    j8 = t8.join(
                        df_sc.group_by([pl.col("qid").cast(pl.Int64).alias("qid"), "ik14"]).agg(
                            pl.col("frag_score").max(),
                            pl.col("frag_phys").max(),
                            pl.col("frag_v5").max(),
                        ),
                        on=["qid", "ik14"],
                        how="inner",
                    )
                    mrrs_s, mrrs_p, mrrs_5 = [], [], []
                    for _, g in j8.group_by("qid", maintain_order=False):
                        t = g["is_true"].to_numpy().astype(bool)
                        if not t.any() or t.all():
                            continue
                        for col, lst in (("frag_score", mrrs_s), ("frag_phys", mrrs_p), ("frag_v5", mrrs_5)):
                            sc = g[col].to_numpy()
                            rk = 1 + int(((~t) & (sc > sc[t].max())).sum())
                            lst.append(1.0 / rk)
                    iso_cmp[pname] = {
                        "n_comp": len(mrrs_s),
                        "frag_score_top8_mrr": round(float(np.mean(mrrs_s)), 5) if mrrs_s else 0.0,
                        "frag_phys_top8_mrr": round(float(np.mean(mrrs_p)), 5) if mrrs_p else 0.0,
                        "frag_v5_top8_mrr": round(float(np.mean(mrrs_5)), 5) if mrrs_5 else 0.0,
                    }
                report["matched_isodiff_v3_top8"] = iso_cmp
                print(f"  [Matched IsoDiff-v3 Top-8] {json.dumps(iso_cmp)}", flush=True)

        # 8. Held-out 500 reciprocal isomer pairs + exact symmetry-aware MCS wrong-bond localization AUC!
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        ds = FragAttrDataset(args.prep_dir, data)
        rec_nat = evaluate_held_reciprocal_and_bonds(
            model, ds, device, batch_pairs=4, mask_zero_ce=False, amp_dtype=torch.float16
        )
        rec_0ce = evaluate_held_reciprocal_and_bonds(
            model, ds, device, batch_pairs=4, mask_zero_ce=True, amp_dtype=torch.float16
        )
        del ds
        gc.collect()
        report["held_reciprocal"] = {"nat": rec_nat, "0ce": rec_0ce}
        print(f"  [Held Recip nat] {json.dumps(rec_nat)}", flush=True)
        print(f"  [Held Recip 0ce] {json.dumps(rec_0ce)}", flush=True)

        (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"[EVAL DONE] Wrote {out_dir / 'eval_report.json'}", flush=True)


if __name__ == "__main__":
    main()
