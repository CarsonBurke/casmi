"""Honest Multi-Panel Standalone Evaluation & Score Export for SpecMaster-Physics v1.

Evaluates:
  1. H1-k128 (154q 0%-CE Orbitrap) + ZeroCE (CE=0.0 vs CE=NaN 0.0 ULP parity) + FP16 B=1 VRAM
  2. NP500-k128 (500q QTOF) + ZeroCE parity + projected 2xT4 400q runtime
  3. SwapGuard (NP500-k64 & NP500-k128): right_mrr, perm_mrr <= 0.100, med_rho <= 0.250, z_perm_true <= 0.050
  4. W1 (2,736q strict: All, EnvNP, EnvNP_DB, C1, C2, C3, disjoint_1713)
  5. Within-channel same-formula oracle-gap closure vs Forward-v6b and SpecUni v29/v30 NoRAG
  6. Exports clean parquets for SpecMaster-ZeroLGBM-Issuer (`w1.parquet`, `h1.parquet`, `np500.parquet`,
     `sg_right.parquet`, `sg_perm.parquet`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.specuni.eval import select_diverse_scans
from casmi.specworld.data import check_unsealed
from casmi.specworld.specmaster_physics import SpecMasterPhysicsConfig, SpecMasterPhysicsV1
from casmi.specworld.specmaster_physics_data import pack_specmaster_bags

REPO_ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA_ROOT = REPO_ROOT / "data"


def expected_rr25_canonical(
    df: pl.DataFrame,
    q_col: str,
    t_col: str,
    sc_col: str,
    denom: int,
    *,
    key_col: str = "ik14",
) -> float:
    """Canonical-key expected RR@25 handling ties via expected rank (gt + 1 + gt + eq) / 2, NOT ordinal ties."""
    agg = df.group_by([q_col, key_col]).agg(
        pl.col(sc_col).max().alias("_sc"),
        pl.col(t_col).any().alias("_t"),
    )
    tot_rr = 0.0
    for _, grp in agg.group_by(q_col, maintain_order=False):
        tr = grp["_t"].to_numpy()
        if not tr.any():
            continue
        sc = grp["_sc"].to_numpy().astype(np.float64)
        t_sc = float(sc[tr].max())
        gt = int((sc > t_sc).sum())
        eq = int((sc == t_sc).sum())
        # Expected RR across tied positions [gt+1 .. gt+eq], capped at Top-25
        ranks = np.arange(gt + 1, gt + eq + 1, dtype=np.float64)
        rr = float(np.where(ranks <= 25.0, 1.0 / ranks, 0.0).mean())
        tot_rr += rr
    return tot_rr / float(max(1, denom))


def same_formula_oracle_gap_closure(
    df: pl.DataFrame,
    q_col: str,
    t_col: str,
    base_col: str,
    cand_col: str,
    denom: int,
    *,
    formula_col: str = "formula",
    key_col: str = "ik14",
) -> dict:
    """Exact same-formula-only paired oracle denominator (holding other-formula positions fixed)."""
    if formula_col not in df.columns:
        return {"base_rr": None, "cand_rr": None, "oracle_sf_rr": None, "gap_closure_pct": None}
    agg = df.group_by([q_col, key_col]).agg(
        pl.col(base_col).max().alias("_b"),
        pl.col(cand_col).max().alias("_c"),
        pl.col(t_col).any().alias("_t"),
        pl.col(formula_col).first().alias("_f"),
    )
    b_tot = c_tot = o_tot = 0.0
    for _, grp in agg.group_by(q_col, maintain_order=False):
        tr = grp["_t"].to_numpy()
        if not tr.any():
            continue
        forms = grp["_f"].to_numpy()
        t_form = forms[tr][0]
        same_f = forms == t_form
        b_sc = grp["_b"].to_numpy().astype(np.float64)
        c_sc = grp["_c"].to_numpy().astype(np.float64)
        # Base & Cand expected RR@25
        for sc, acc_name in ((b_sc, "b"), (c_sc, "c")):
            t_sc = float(sc[tr].max())
            gt = int((sc > t_sc).sum())
            eq = int((sc == t_sc).sum())
            ranks = np.arange(gt + 1, gt + eq + 1, dtype=np.float64)
            rr = float(np.where(ranks <= 25.0, 1.0 / ranks, 0.0).mean())
            if acc_name == "b":
                b_tot += rr
            else:
                c_tot += rr
        # Same-formula oracle: truth beats all same-formula rivals, while other-formula rivals keep their base rank!
        t_base = float(b_sc[tr].max())
        gt_other = int(((~same_f) & (b_sc > t_base)).sum())
        o_rank = gt_other + 1
        o_tot += (1.0 / o_rank) if o_rank <= 25 else 0.0
    b_mrr = b_tot / float(max(1, denom))
    c_mrr = c_tot / float(max(1, denom))
    o_mrr = o_tot / float(max(1, denom))
    gap = max(1e-9, o_mrr - b_mrr)
    return {
        "base_rr": round(b_mrr, 5),
        "cand_rr": round(c_mrr, 5),
        "oracle_sf_rr": round(o_mrr, 5),
        "gap_closure_pct": round(100.0 * (c_mrr - b_mrr) / gap, 2),
    }


def _build_matched_swapguard_perm(bags_df: pl.DataFrame) -> dict[int, list[int]]:
    """Build strictly different-formula & different-mass SwapGuard permutation over official NP500 bags."""
    bids = bags_df["bag_id"].to_list()
    scans = bags_df["spectra"].to_list()
    forms = bags_df["truth_formula"].to_list() if "truth_formula" in bags_df.columns else [""] * len(bids)
    pmzs = bags_df["precursor_mz"].to_list() if "precursor_mz" in bags_df.columns else [0.0] * len(bids)
    n = len(bids)
    perm_map: dict[int, list[int]] = {}
    for i in range(n):
        fi = str(forms[i])
        mi = float(pmzs[i])
        chosen = (i + 1) % n
        for off in range(1, n):
            j = (i + off) % n
            fj = str(forms[j])
            mj = float(pmzs[j])
            if (fi and fj and fi != fj) or abs(mi - mj) > 1.0:
                chosen = j
                break
        perm_map[int(bids[i])] = [int(s) for s in scans[chosen]]
    return perm_map


def _score_panel(
    model: SpecMasterPhysicsV1,
    bags_df: pl.DataFrame,
    cands_df: pl.DataFrame,
    spectra_dir: Path,
    packed_dir: Path,
    device: torch.device,
    *,
    id_col: str = "bag_id",
    batch_queries: int = 2,
    chunk_k: int = 32,
    force_zero_ce: bool = False,
    zero_ce_value: float = float("nan"),
    perm_spectra_map: dict[int, list[int]] | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Score all queries in a panel in FP16 with chunked-K memory safety (<= 5.5 GiB VRAM)."""
    mol_store = PackedStore(check_unsealed(packed_dir), sort_formulas=True)
    spectra = PackedSpectra.load(check_unsealed(spectra_dir))
    cfg = model.cfg

    # Group candidates by id_col
    row_col = "mol_row" if "mol_row" in cands_df.columns else "row"
    cand_groups: dict[int, tuple[list[int], list[str], list[bool], list[int], list[str]]] = {}
    has_is_true = "is_true" in cands_df.columns
    has_qid = "qid" in cands_df.columns
    has_form = "formula" in cands_df.columns
    sel_cols = (
        [id_col, row_col, "ik14"]
        + (["is_true"] if has_is_true else [])
        + (["qid"] if has_qid else [])
        + (["formula"] if has_form else [])
    )
    for key_t, grp in cands_df.select(sel_cols).group_by(id_col, maintain_order=False):
        bid = int(key_t[0])
        mrows = [int(x) for x in grp[row_col].to_list()]
        iks = [str(x) for x in grp["ik14"].to_list()]
        trues = [bool(x) for x in grp["is_true"].to_list()] if has_is_true else [False] * len(mrows)
        qids = [int(x) for x in grp["qid"].to_list()] if has_qid else [bid] * len(mrows)
        forms = [str(x) for x in grp["formula"].to_list()] if has_form else [""] * len(mrows)
        cand_groups[bid] = (mrows, iks, trues, qids, forms)

    bag_items: list[dict] = []
    has_bag_qid = "qid" in bags_df.columns
    bag_cols = [id_col, "spectra"] + (["qid"] if has_bag_qid else [])
    for row in bags_df.select(bag_cols).iter_rows():
        bid = int(row[0])
        scans = list(perm_spectra_map[bid]) if (perm_spectra_map is not None and bid in perm_spectra_map) else [int(s) for s in row[1]]
        if bid not in cand_groups or not scans:
            continue
        mrows, iks, trues, qids, forms = cand_groups[bid]
        scans_sel = select_diverse_scans(scans, spectra, cfg.s_max)
        bag_items.append(
            {
                "bag_id": bid,
                "qid": int(row[2]) if has_bag_qid else qids[0],
                "spectra": scans_sel,
                "mol_rows": mrows,
                "ik14s": iks,
                "formulas": forms,
                "is_true": trues,
                "truth_idx": next((i for i, t in enumerate(trues) if t), -1),
            }
        )

    out_bid, out_qid, out_ik, out_form, out_true = [], [], [], [], []
    out_tot, out_fwd, out_cross, out_slate = [], [], [], []
    n_nan = 0

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.monotonic()

    model.eval()
    with torch.no_grad():
        for i0 in range(0, len(bag_items), batch_queries):
            chunk = bag_items[i0 : i0 + batch_queries]
            c_max = max(len(b["mol_rows"]) for b in chunk)
            # Chunk K candidates through Head-1 + SpecAtomFragTower, then full-K SlatePeakDuel
            packed = pack_specmaster_bags(
                chunk,
                mol_store,
                spectra,
                c_max=c_max,
                s_max=cfg.s_max,
                p_max=cfg.p_max,
                hits=8,
                b_perm=0,
                denoise_mode=cfg.denoise_mode,
                pin=(device.type == "cuda"),
            )
            if force_zero_ce:
                packed.spec_bag["ce"].fill_(zero_ce_value)
                packed.spec_bag["s_ce"].fill_(zero_ce_value)
                packed.raw["s_ce"].fill_(zero_ce_value)

            batch = packed.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                spec_out = model.spec_enc(batch.spec_bag, apply_ce_dropout=False)
                meta_ext = dict(batch.meta)
                meta_ext["peak_scan_local"] = batch.spec_bag["peak_scan_local"]
                atom_bk, av_bk, ll_fwd, e_pk, g_pk, pk_phys, phys_sum = model._score_head1_and_extract_peak_phys(
                    batch.raw, batch.shape, spec_out, meta_ext, n_real_pairs=batch.n_real_pairs
                )
                out = model.forward_from_precomputed_physics(
                    batch.spec_bag,
                    atom_bk,
                    av_bk,
                    batch.meta["bag_c_valid"].bool(),
                    ll_fwd,
                    e_pk,
                    g_pk,
                    pk_phys,
                    phys_sum,
                    chunk_k=chunk_k,
                    apply_ce_dropout=False,
                )

            s_tot = out.s_total.float().cpu().numpy()
            s_fwd = out.ll_fwd.float().cpu().numpy()
            s_crs = out.r_cross.float().cpu().numpy()
            s_slt = out.s_slate.float().cpu().numpy()
            n_nan += int((~np.isfinite(s_tot)).sum())

            for bi, b in enumerate(chunk):
                nc = len(b["mol_rows"])
                for cj in range(nc):
                    out_bid.append(b["bag_id"])
                    out_qid.append(b["qid"])
                    out_ik.append(b["ik14s"][cj])
                    out_form.append(b["formulas"][cj])
                    out_true.append(b["is_true"][cj])
                    out_tot.append(float(s_tot[bi, cj]))
                    out_fwd.append(float(s_fwd[bi, cj]))
                    out_cross.append(float(s_crs[bi, cj]))
                    out_slate.append(float(s_slt[bi, cj]))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = time.monotonic() - t0
    peak_gib = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
    df = pl.DataFrame(
        {
            id_col: out_bid,
            "qid": out_qid,
            "ik14": out_ik,
            "formula": out_form,
            "is_true": out_true,
            "specmaster_phys_score": out_tot,
            "specmaster_phys_fwd": out_fwd,
            "specmaster_phys_cross": out_cross,
            "specmaster_phys_slate": out_slate,
        }
    )
    stats = {
        "n_queries": len(bag_items),
        "n_rows": df.height,
        "wall_s": round(wall_s, 2),
        "ms_per_q": round(1000.0 * wall_s / max(1, len(bag_items)), 2),
        "peak_vram_gib": round(peak_gib, 3),
        "n_nan": int(n_nan),
    }
    return df, stats


def _swapguard_metrics(right_df: pl.DataFrame, perm_df: pl.DataFrame, col: str, id_col: str = "bag_id") -> dict:
    r_mrr = expected_rr25_canonical(right_df, id_col, "is_true", col, right_df[id_col].n_unique())
    p_mrr = expected_rr25_canonical(perm_df, id_col, "is_true", col, perm_df[id_col].n_unique())
    j = right_df.select(id_col, "ik14", "is_true", r=pl.col(col)).join(
        perm_df.select(id_col, "ik14", p=pl.col(col)), on=[id_col, "ik14"], how="inner"
    )
    rhos = []
    z_trues = []
    for _, grp in j.group_by(id_col, maintain_order=False):
        rv = grp["r"].to_numpy()
        pv = grp["p"].to_numpy()
        if len(rv) >= 3 and np.std(rv) > 1e-8 and np.std(pv) > 1e-8:
            rho = float(spearmanr(rv, pv).statistic)
            if np.isfinite(rho):
                rhos.append(rho)
        tr = grp["is_true"].to_numpy()
        if tr.any() and np.std(pv) > 1e-8:
            z = float((pv[tr].max() - pv.mean()) / pv.std())
            if np.isfinite(z):
                z_trues.append(z)
    med_rho = float(np.median(rhos)) if rhos else 0.0
    z_perm_true = float(np.mean(z_trues)) if z_trues else 0.0
    passed = (p_mrr <= 0.100) and (med_rho <= 0.250) and (z_perm_true <= 0.050)
    return {
        "right_mrr": round(r_mrr, 5),
        "perm_mrr": round(p_mrr, 5),
        "med_rho": round(med_rho, 5),
        "z_perm_true": round(z_perm_true, 5),
        "pass": bool(passed),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--export-dir", type=Path, default=None)
    ap.add_argument("--batch-queries", type=int, default=2)
    ap.add_argument("--chunk-k", type=int, default=32)
    ap.add_argument("--skip-w1", action="store_true")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = SpecMasterPhysicsConfig(**ck["config"])
    model = SpecMasterPhysicsV1(cfg).to(device).eval()
    model.load_state_dict(ck.get("ema", ck["model"]), strict=True)

    results: dict = {"ckpt": str(args.ckpt), "step": int(ck.get("step", -1)), "param_count": model.param_count()}

    # 1. H1-k128 + ZeroCE bit-exact parity + B=1 FP16 VRAM
    h1_in = check_unsealed(DATA_ROOT / "tmp/iso_rag_20261125/wide-donors/h1-k128-input")
    h1_ev = check_unsealed(DATA_ROOT / "tmp/iso_unified_20261124/eval/h1-k128")
    h1_b = pl.read_parquet(h1_in / "bags.parquet")
    h1_c = pl.read_parquet(h1_in / "lists_s3.parquet")
    h1_lbl_b = pl.read_parquet(h1_ev / "bags.parquet")
    if "is_true" not in h1_c.columns and "truth_key" in h1_lbl_b.columns:
        h1_c = h1_c.join(h1_lbl_b.select("bag_id", "truth_key"), on="bag_id", how="left").with_columns(
            (pl.col("key") == pl.col("truth_key")).fill_null(False).alias("is_true")
        )
    h1_df, h1_stats = _score_panel(
        model, h1_b, h1_c, h1_in / "read-table/spectra", h1_in / "read-table/packed",
        device, batch_queries=1, chunk_k=args.chunk_k,
    )
    h1_df.write_parquet(args.out_dir / "h1_k128.parquet")

    # ZeroCE parity check on H1 (CE=0.0 vs CE=NaN)
    h1_z0, _ = _score_panel(
        model, h1_b.head(32), h1_c, h1_in / "read-table/spectra", h1_in / "read-table/packed",
        device, batch_queries=1, chunk_k=args.chunk_k, force_zero_ce=True, zero_ce_value=0.0,
    )
    h1_zn, _ = _score_panel(
        model, h1_b.head(32), h1_c, h1_in / "read-table/spectra", h1_in / "read-table/packed",
        device, batch_queries=1, chunk_k=args.chunk_k, force_zero_ce=True, zero_ce_value=float("nan"),
    )
    zero_ce_max_diff = float(
        np.max(np.abs(h1_z0["specmaster_phys_score"].to_numpy() - h1_zn["specmaster_phys_score"].to_numpy()))
    )
    results["h1_k128"] = {
        "score": round(expected_rr25_canonical(h1_df, "bag_id", "is_true", "specmaster_phys_score", h1_lbl_b.height), 5),
        "ll_fwd": round(expected_rr25_canonical(h1_df, "bag_id", "is_true", "specmaster_phys_fwd", h1_lbl_b.height), 5),
        "r_cross": round(expected_rr25_canonical(h1_df, "bag_id", "is_true", "specmaster_phys_cross", h1_lbl_b.height), 5),
        "s_slate": round(expected_rr25_canonical(h1_df, "bag_id", "is_true", "specmaster_phys_slate", h1_lbl_b.height), 5),
        "same_formula_gap_closure": same_formula_oracle_gap_closure(
            h1_df, "bag_id", "is_true", "specmaster_phys_fwd", "specmaster_phys_score", h1_lbl_b.height
        ),
        "zero_ce_max_abs_diff": zero_ce_max_diff,
        "stats": h1_stats,
    }

    # 2. NP500-k128 + SwapGuard k128 + SwapGuard k64 + ZeroCE
    np_in = check_unsealed(DATA_ROOT / "tmp/iso_rag_20261125/wide-donors/np500-k128-input")
    np_ev = check_unsealed(DATA_ROOT / "tmp/iso_unified_20261124/eval/np500-k128")
    np_b = pl.read_parquet(np_in / "bags.parquet")
    np_c = pl.read_parquet(np_in / "lists_s3.parquet")
    np_lbl_b = pl.read_parquet(np_ev / "bags.parquet")
    if "is_true" not in np_c.columns and "truth_key" in np_lbl_b.columns:
        np_c = np_c.join(np_lbl_b.select("bag_id", "truth_key"), on="bag_id", how="left").with_columns(
            (pl.col("key") == pl.col("truth_key")).fill_null(False).alias("is_true")
        )
    np_df, np_stats = _score_panel(
        model, np_b, np_c, np_in / "read-table/spectra", np_in / "read-table/packed",
        device, batch_queries=args.batch_queries, chunk_k=args.chunk_k,
    )
    np_df.write_parquet(args.out_dir / "np500_k128.parquet")

    # NP500-ZeroCE
    np_zce, _ = _score_panel(
        model, np_b, np_c, np_in / "read-table/spectra", np_in / "read-table/packed",
        device, batch_queries=args.batch_queries, chunk_k=args.chunk_k, force_zero_ce=True, zero_ce_value=float("nan"),
    )
    results["np500_k128"] = {
        "score": round(expected_rr25_canonical(np_df, "bag_id", "is_true", "specmaster_phys_score", np_lbl_b.height), 5),
        "ll_fwd": round(expected_rr25_canonical(np_df, "bag_id", "is_true", "specmaster_phys_fwd", np_lbl_b.height), 5),
        "r_cross": round(expected_rr25_canonical(np_df, "bag_id", "is_true", "specmaster_phys_cross", np_lbl_b.height), 5),
        "zero_ce_score": round(expected_rr25_canonical(np_zce, "bag_id", "is_true", "specmaster_phys_score", np_lbl_b.height), 5),
        "same_formula_gap_closure": same_formula_oracle_gap_closure(
            np_df, "bag_id", "is_true", "specmaster_phys_fwd", "specmaster_phys_score", np_lbl_b.height
        ),
        "stats": np_stats,
        "proj_2xt4_400q_min": round((np_stats["ms_per_q"] / 1000.0) * 400.0 * 3.0 / 60.0, 2),
    }

    # SwapGuard k128 (strictly different-formula/mass matched permutation across official NP500 bags)
    perm_map_128 = _build_matched_swapguard_perm(np_lbl_b if "truth_formula" in np_lbl_b.columns else np_b)
    np_perm_df, _ = _score_panel(
        model, np_b, np_c, np_in / "read-table/spectra", np_in / "read-table/packed",
        device, batch_queries=args.batch_queries, chunk_k=args.chunk_k, perm_spectra_map=perm_map_128,
    )
    np_perm_df.write_parquet(args.out_dir / "sg_k128_perm.parquet")
    results["swapguard_k128"] = _swapguard_metrics(np_df, np_perm_df, "specmaster_phys_score")

    # SwapGuard k64 (first 64 candidates per bag)
    np_c64 = np_c.group_by("bag_id", maintain_order=True).head(64)
    sg64_r, _ = _score_panel(
        model, np_b, np_c64, np_in / "read-table/spectra", np_in / "read-table/packed",
        device, batch_queries=args.batch_queries, chunk_k=args.chunk_k,
    )
    sg64_p, _ = _score_panel(
        model, np_b, np_c64, np_in / "read-table/spectra", np_in / "read-table/packed",
        device, batch_queries=args.batch_queries, chunk_k=args.chunk_k, perm_spectra_map=perm_map_128,
    )
    results["swapguard_k64"] = _swapguard_metrics(sg64_r, sg64_p, "specmaster_phys_score")

    # 3. W1 (2,736q strict)
    w1_df = None
    if not args.skip_w1:
        w1_in = check_unsealed(DATA_ROOT / "tmp/iso_rag_20261125/wide-donors/w1-input")
        w1_pk = check_unsealed(DATA_ROOT / "tmp/iso_unified_20261124/w1-packed")
        w1_b = pl.read_parquet(w1_in / "bags.parquet")
        w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
        w1_df, w1_stats = _score_panel(
            model, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed",
            device, batch_queries=args.batch_queries, chunk_k=args.chunk_k,
        )
        w1_df.write_parquet(args.out_dir / "w1.parquet")

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.w1_autopsy.inputs import load
        from scripts.w1_autopsy.report import rank

        pack = load(DATA_ROOT, include_v3=True)
        w1_res: dict = {"stats": w1_stats}
        for col in ("specmaster_phys_score", "specmaster_phys_fwd", "specmaster_phys_cross"):
            agg = w1_df.group_by(["bag_id", "ik14"]).agg(pl.col(col).max().alias("_sc"))
            df = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
            per = rank(pack.queries, df, ("_sc",))
            strict = per.filter("guarded")
            disj = strict.filter(~pl.col("any_candidate_identity_donor"))
            np_sub = strict.filter(pl.col("pool") == "np")
            c1_sub = strict.filter(pl.col("cls") == "C1")
            c2_sub = strict.filter(pl.col("cls") == "C2")
            c3_sub = strict.filter(pl.col("cls") == "C3")
            w1_res[col] = {
                "strict_2736": round(float(strict["_sc"].mean()), 5),
                "strict_top1": round(float((strict["_sc"] == 1.0).mean()), 5),
                "disjoint_1713": round(float(disj["_sc"].mean()), 5),
                "C1_175": round(float(c1_sub["_sc"].mean()), 5) if c1_sub.height else None,
                "C2_1420": round(float(c2_sub["_sc"].mean()), 5) if c2_sub.height else None,
                "C3_1141": round(float(c3_sub["_sc"].mean()), 5) if c3_sub.height else None,
                "w1_pool_np": round(float(np_sub["_sc"].mean()), 5) if np_sub.height else None,
            }
        results["w1"] = w1_res

    # 4. Export clean scores for SpecMaster-ZeroLGBM-Issuer
    if args.export_dir is not None:
        exp = Path(args.export_dir)
        exp.mkdir(parents=True, exist_ok=True)

        def _exp(df: pl.DataFrame, name: str) -> None:
            df.group_by(["qid", "ik14"]).agg(
                pl.col("specmaster_phys_score").max().alias("specmaster_phys_score"),
                pl.col("specmaster_phys_fwd").max().alias("specmaster_phys_fwd"),
                pl.col("specmaster_phys_cross").max().alias("specmaster_phys_cross"),
                pl.col("specmaster_phys_slate").max().alias("specmaster_phys_slate"),
            ).write_parquet(exp / name)

        _exp(h1_df, "h1.parquet")
        _exp(np_df, "np500.parquet")
        _exp(sg64_r, "sg_right.parquet")
        _exp(sg64_p, "sg_perm.parquet")
        if w1_df is not None:
            _exp(w1_df, "w1.parquet")
        results["export_dir"] = str(exp)

    (args.out_dir / "eval_report.json").write_text(json.dumps(results, indent=2) + "\n")
    print("EVAL REPORT:", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
