"""End-to-end pipeline for SpecUni v23-Scale384-ZeroCE-PF3 (`6L/4L d_cross=384`, `46.04M` params).

Stages (each idempotent — reuses existing artifacts when present):
  1. Stage-1 (`stage1`): `10xData` V4-clean pretraining (`min_same_formula=0`, 80% V4Expanded / 20% S3,
     `d_cross=384`, `cross_layers=4`, `duel_axial_layers=3`, `v7-arch`, `AtomPeak(0.05)`, `PeakDuel`,
     `LatentCEEstimator` + `ce_drop_prob=0.45` + `ce_aux_weight=0.10` + `use_mass_self_cal`,
     `SpecDenoise ABC`) -> `runs/specuni/v23_scale384_stage1/ema_stage2a.pt`.
  2. Stage-2a (`stage2a`): Frozen Head-1 (`--init-head1-only --freeze-head1`, bit-identical `forward_v5`)
     + 100% model-mined S3 Head-2/3 polish with `ce_drop_prob=0.45` (avoids v20's uncalibrated `r_cross`
     trap) -> `runs/specuni/v23_scale384_stage2a/ema_stage2a.pt`.
  3. Stage-2b (`stage2b`): Build V4-clean `C1PeakFormer v3` (`runs/c1_matcher/peakformer_v3/best.pt`)
     score cache (`s3_fit`, `w1`, `np500_k128`, `h1_k128`), train 6-epoch RAG+C1 readout ->
     `runs/specuni/v23_scale384_zeroce_pf3/ema_stage2b.pt`.
  4. Eval (`eval`): Full 5-panel eager eval (`--no-compile`, `--batch-queries 1`), RAG+C1 SwapGuard,
     Zero-CE diagnostic (`H1-ZeroCE`, `NP500-ZeroCE` vs `v21_zeroce_peakduel_pf2`), paired 5,000-draw
     family-cluster bootstrap vs `v21_zeroce_peakduel_pf2` & `data10x_v1_pf2`, and 2/3-model ensembles.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numba
import numpy as np
import polars as pl
import torch

from casmi.compile_cache import grant
from casmi.isoformer.c1_sidecar import (
    C1CandidateStore,
    build_external_panel_c1_pairs,
    build_s3_fit_c1_pairs,
    load_c1_matcher,
    load_v4_library_guard,
    score_and_cache_c1_pairs,
)
from casmi.spectra import SpectrumStore
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import ROOT
from casmi.specuni.eval import (
    _eval_rag_swapguard,
    mrr25_denom,
    mrr25_per_query,
    paired_family_bootstrap,
    score_specuni_panel,
)
from casmi.specuni.eval import main as eval_main
from casmi.specuni.model import SpecUni
from casmi.specuni.train import S3_STRICT_DIR
from casmi.specuni.train import main as train_main
from casmi.treecross.rag import LibrarySidecar

DATA = ROOT / "data"
RUNS = ROOT / "runs"


def _build_pf3_c1_caches(c1_ckpt: Path, cache_dir: Path, device: torch.device) -> dict:
    """Build/cache V4-clean C1PeakFormer v3 scores for S3 fit, W1, NP500-k128, and H1-k128."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    needed = [
        cache_dir / "s3_fit_c1_scores.parquet",
        cache_dir / "w1_c1_scores.parquet",
        cache_dir / "np500_c1_scores.parquet",
        cache_dir / "h1_c1_scores.parquet",
    ]
    if all(p.is_file() for p in needed):
        stats = {p.stem: {"cached": True, "cand_bags": int(pl.read_parquet(p, columns=["bag_id"]).height)} for p in needed}
        print(f"[pf3_cache] all 4 caches already present in {cache_dir}: {stats}", flush=True)
        return stats

    t0 = time.monotonic()
    n_threads = max(1, grant())
    numba.set_num_threads(n_threads)
    print(f"[pf3_cache] loading V4 guard & C1PeakFormer v3 ({c1_ckpt}) on {device} (threads={n_threads})", flush=True)

    guard = load_v4_library_guard(DATA)
    matcher = load_c1_matcher(c1_ckpt, device)
    stats: dict = {}

    # 1. S3 fit (20,652 V4-clean bags, top-24 cands)
    s3_out = cache_dir / "s3_fit_c1_scores.parquet"
    if not s3_out.is_file():
        t1 = time.monotonic()
        blk_path = DATA / "tmp/iso_rag_20261125/v4-flash-sidecars/blocked-fit-bags.parquet"
        s3_pairs = build_s3_fit_c1_pairs(guard, S3_STRICT_DIR, blk_path, max_cands=24, max_scans=12)
        s3_df = score_and_cache_c1_pairs(s3_pairs, guard.store, guard.store, matcher, device, s3_out)
        stats["s3_fit"] = {
            "pairs": int(s3_pairs.height),
            "cand_bags": int(s3_df.height),
            "bags": int(s3_df["bag_id"].n_unique()) if s3_df.height else 0,
            "elapsed_s": round(time.monotonic() - t1, 2),
        }
        print(f"[pf3_cache] s3_fit: {stats['s3_fit']}", flush=True)
    else:
        stats["s3_fit"] = {"cached": True, "cand_bags": int(pl.read_parquet(s3_out, columns=["bag_id"]).height)}

    # 2. W1 (remap V4-clean C1PeakFormer v3 w1_c1_scores.parquet onto w1-input/lists_s3.parquet)
    w1_out = cache_dir / "w1_c1_scores.parquet"
    w1_existing = DATA / "tmp/c1_peakformer_v3_20261202/w1_c1_scores.parquet"
    if not w1_out.is_file():
        w1_in_lists = pl.read_parquet(
            DATA / "tmp/iso_rag_20261125/wide-donors/w1-input/lists_s3.parquet",
            columns=["bag_id", "row", "key"],
        ).cast({"bag_id": pl.Int64, "row": pl.Int64})
        if w1_existing.is_file():
            w1_raw = pl.read_parquet(w1_existing).drop("row")
            w1_df = w1_in_lists.join(w1_raw, on=["bag_id", "key"], how="inner")
            w1_df.write_parquet(w1_out)
            stats["w1"] = {"reused_from": str(w1_existing), "cand_bags": int(w1_df.height)}
            print(f"[pf3_cache] w1 remapped from {w1_existing}: {w1_df.height:,} cand-bags", flush=True)
        else:
            t1 = time.monotonic()
            w1_pairs = pl.read_parquet(DATA / "tmp/iso_rag_20261124/c1-w1-cross-adduct/pairs.parquet")
            cont_path = DATA / "tmp/iso_rag_20261124/c1-w1-cross-adduct/contained-copy-witnesses.parquet"
            if cont_path.is_file():
                cw = pl.read_parquet(cont_path, columns=["query_row", "reference_row"])
                if cw.height:
                    w1_pairs = w1_pairs.join(
                        cw.rename({"reference_row": "lib_row"}), on=["query_row", "lib_row"], how="anti"
                    )
            w1_raw = score_and_cache_c1_pairs(w1_pairs, guard.store, guard.store, matcher, device, None).drop("row")
            w1_df = w1_in_lists.join(w1_raw, on=["bag_id", "key"], how="inner")
            w1_df.write_parquet(w1_out)
            stats["w1"] = {"pairs": int(w1_pairs.height), "cand_bags": int(w1_df.height), "elapsed_s": round(time.monotonic() - t1, 2)}
            print(f"[pf3_cache] w1 scored & remapped: {stats['w1']}", flush=True)
    else:
        stats["w1"] = {"cached": True, "cand_bags": int(pl.read_parquet(w1_out, columns=["bag_id"]).height)}

    # 3. NP500-k128
    np_out = cache_dir / "np500_c1_scores.parquet"
    if not np_out.is_file():
        t1 = time.monotonic()
        np_qstore = SpectrumStore(DATA / "bench/np-series/input-v1/input/spectra_store")
        np_in = DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input"
        np_ev = DATA / "tmp/iso_unified_20261124/eval/np500-k128"
        p_ids = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")["bag_id"].implode()
        np_b = pl.read_parquet(np_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
        np_c = pl.read_parquet(np_in / "lists_s3.parquet").filter(pl.col("bag_id").is_in(p_ids))
        np_pairs = build_external_panel_c1_pairs(guard, np_qstore, np_b, np_c, id_col="bag_id", key_col="key", max_scans=12)
        np_df = score_and_cache_c1_pairs(np_pairs, np_qstore, guard.store, matcher, device, np_out)
        stats["np500_k128"] = {
            "pairs": int(np_pairs.height),
            "cand_bags": int(np_df.height),
            "bags": int(np_df["bag_id"].n_unique()) if np_df.height else 0,
            "elapsed_s": round(time.monotonic() - t1, 2),
        }
        print(f"[pf3_cache] np500_k128: {stats['np500_k128']}", flush=True)
    else:
        stats["np500_k128"] = {"cached": True, "cand_bags": int(pl.read_parquet(np_out, columns=["bag_id"]).height)}

    # 4. H1-k128
    h1_out = cache_dir / "h1_c1_scores.parquet"
    if not h1_out.is_file():
        t1 = time.monotonic()
        h1_qstore = SpectrumStore(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store")
        h1_in = DATA / "tmp/iso_rag_20261125/wide-donors/h1-k128-input"
        h1_ev = DATA / "tmp/iso_unified_20261124/eval/h1-k128"
        h1_ids = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")["bag_id"].implode()
        h1_b = pl.read_parquet(h1_in / "bags.parquet").filter(pl.col("bag_id").is_in(h1_ids))
        h1_c = pl.read_parquet(h1_in / "lists_s3.parquet").filter(pl.col("bag_id").is_in(h1_ids))
        h1_pairs = build_external_panel_c1_pairs(guard, h1_qstore, h1_b, h1_c, id_col="bag_id", key_col="key", max_scans=12)
        h1_df = score_and_cache_c1_pairs(h1_pairs, h1_qstore, guard.store, matcher, device, h1_out)
        stats["h1_k128"] = {
            "pairs": int(h1_pairs.height),
            "cand_bags": int(h1_df.height),
            "bags": int(h1_df["bag_id"].n_unique()) if h1_df.height else 0,
            "elapsed_s": round(time.monotonic() - t1, 2),
        }
        print(f"[pf3_cache] h1_k128: {stats['h1_k128']}", flush=True)
    else:
        stats["h1_k128"] = {"cached": True, "cand_bags": int(pl.read_parquet(h1_out, columns=["bag_id"]).height)}

    del guard, matcher
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    stats["total_s"] = round(time.monotonic() - t0, 2)
    return stats


def _paired_comparison(eval_dir: Path, ref_eval_dir: Path, c1_cache_dir: Path, label: str) -> dict:
    """5,000-draw paired family-cluster bootstrap across NP500, H1, and W1 slices."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.w1_autopsy.inputs import load as load_w1
    from scripts.w1_autopsy.report import rank as rank_w1

    out: dict = {"vs": label, "ref_eval_dir": str(ref_eval_dir)}

    def _align_mrr(df: pl.DataFrame, col: str, q_order: pl.DataFrame) -> np.ndarray:
        pq = mrr25_per_query(df, "bag_id", "is_true", col)
        return q_order.join(pq, on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()

    # 1. NP500-k128
    np_new = pl.read_parquet(eval_dir / "np500_k128.parquet")
    np_ref = pl.read_parquet(ref_eval_dir / "np500_k128.parquet")
    np_ev_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet").filter(
        pl.col("variant") == "primary"
    )
    fam_col = "truth_key" if "truth_key" in np_ev_b.columns else "bag_id"
    np_q_order = np_ev_b.select("bag_id", pl.col(fam_col).alias("_fam"))
    for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd"):
        if col in np_new.columns and col in np_ref.columns:
            out[f"np500_{col}"] = paired_family_bootstrap(
                _align_mrr(np_new, col, np_q_order),
                _align_mrr(np_ref, col, np_q_order),
                np_q_order["_fam"].to_numpy(),
            )

    # 2. H1-k128
    h1_new = pl.read_parquet(eval_dir / "h1_k128.parquet")
    h1_ref = pl.read_parquet(ref_eval_dir / "h1_k128.parquet")
    h1_ev_b = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet").filter(
        pl.col("variant") == "primary"
    )
    h1_fam = "truth_key" if "truth_key" in h1_ev_b.columns else "bag_id"
    h1_q_order = h1_ev_b.select("bag_id", pl.col(h1_fam).alias("_fam"))
    for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd"):
        if col in h1_new.columns and col in h1_ref.columns:
            out[f"h1_{col}"] = paired_family_bootstrap(
                _align_mrr(h1_new, col, h1_q_order),
                _align_mrr(h1_ref, col, h1_q_order),
                h1_q_order["_fam"].to_numpy(),
            )

    # 3. W1 slices
    pack = load_w1(DATA, include_v3=True)
    w1_new = pl.read_parquet(eval_dir / "w1.parquet")
    w1_ref = pl.read_parquet(ref_eval_dir / "w1.parquet")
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
    fams = per_new["truth_key"].to_numpy()
    masks = {
        "strict_2736": np.ones(per_new.height, dtype=bool),
        "disj_1713": (~per_new["any_candidate_identity_donor"]).to_numpy(),
        "envnp": (per_new["pool"] == "np").to_numpy(),
        "C1_175": (per_new["cls"] == "C1").to_numpy(),
        "C2_1420": (per_new["cls"] == "C2").to_numpy(),
        "C3_1141": (per_new["cls"] == "C3").to_numpy(),
        "truth_in_ca": np.array([int(b) in truth_in_ca_bags for b in per_new["bag_id"].to_list()], dtype=bool),
        "e180": (per_new["pool"] == "e180").to_numpy(),
    }
    w1_out: dict = {}
    for sname, m in masks.items():
        if not m.any():
            continue
        an = per_new["_sc"].to_numpy()[m]
        ar = per_ref["_sc"].to_numpy()[m]
        res = paired_family_bootstrap(an, ar, fams[m])
        res["t1_new"] = round(float((an == 1.0).mean()), 5)
        res["t1_ref"] = round(float((ar == 1.0).mean()), 5)
        res["n"] = int(m.sum())
        w1_out[sname] = res
    out["w1_rag"] = w1_out
    return out


def _per_head_breakdown(eval_dir: Path, fname: str) -> dict:
    p = eval_dir / fname
    if not p.is_file():
        return {}
    df = pl.read_parquet(p)
    out: dict = {}
    for col in ("specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel", "specuni_score", "specuni_rag"):
        if col in df.columns:
            mrr = float(mrr25_per_query(df, "bag_id", "is_true", col)["mrr25"].mean())
            std = float(df[col].std() or 0.0)
            out[col] = {"mrr25": round(mrr, 5), "std": round(std, 4)}
    return out


def _ensemble_check(eval_dir: Path, refs: dict[str, Path]) -> dict:
    out: dict = {}

    def _blend_panel(fname: str, dirs: list[Path], col: str = "specuni_rag") -> float | None:
        dfs = []
        for d in dirs:
            fp = d / fname
            if not fp.is_file():
                return None
            df = pl.read_parquet(fp)
            if col not in df.columns:
                return None
            dfs.append(df)
        base = dfs[0].select("bag_id", "row", "is_true", pl.col(col).alias("_s0"))
        for i, df in enumerate(dfs[1:], start=1):
            base = base.join(df.select("bag_id", "row", pl.col(col).alias(f"_s{i}")), on=["bag_id", "row"], how="inner")
        expr = sum(pl.col(f"_s{i}") for i in range(len(dfs))) / float(len(dfs))
        base = base.with_columns(expr.alias("_ens"))
        return round(float(mrr25_per_query(base, "bag_id", "is_true", "_ens")["mrr25"].mean()), 5)

    combos = [
        ("v23+v21_pf2", [eval_dir, refs["v21_pf2"]]),
        ("v23+data10x_v1_pf2", [eval_dir, refs["data10x_v1_pf2"]]),
        ("v23+v21_pf2+data10x_v1_pf2", [eval_dir, refs["v21_pf2"], refs["data10x_v1_pf2"]]),
        ("v23+v7_base", [eval_dir, refs["v7_base"]]),
        ("v23+v21_pf2+v7_base+data10x_v1_pf2", [eval_dir, refs["v21_pf2"], refs["v7_base"], refs["data10x_v1_pf2"]]),
    ]
    for name, dirs in combos:
        if not all(d.is_dir() for d in dirs):
            continue
        rec: dict = {}
        for pname, fname in (("h1_rag", "h1_k128.parquet"), ("np500_rag", "np500_k128.parquet")):
            v = _blend_panel(fname, dirs, "specuni_rag")
            if v is not None:
                rec[pname] = v
        if rec:
            out[name] = rec
    return out


def _run_zeroce_diagnostic(
    new_ckpt: Path,
    new_eval_dir: Path,
    ref_ckpt: Path,
    ref_eval_dir: Path,
    c1_cache_dir: Path,
    ref_c1_cache_dir: Path,
    out_dir: Path,
) -> dict:
    """Evaluate H1-ZeroCE and NP500-ZeroCE (query CE=NaN) for v23 vs v21_pf2."""
    t_z0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flash_root = DATA / "tmp/iso_rag_20261125/v4-flash-sidecars"

    panels: dict[str, dict] = {}
    for pname, in_sub, ev_sub, sc_name, c1_name in (
        ("h1_zeroce", "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input", "data/tmp/iso_unified_20261124/eval/h1-k128", "h1-k128-r25", "h1_c1_scores.parquet"),
        ("np500_zeroce", "data/tmp/iso_rag_20261125/wide-donors/np500-k128-input", "data/tmp/iso_unified_20261124/eval/np500-k128", "np500-k128-r25", "np500_c1_scores.parquet"),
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
            flash_root / sc_name, p_in, p_in / "read-table/spectra", p_in / "read-table/packed",
            donor_readout=True, flash_analog=True,
        )
        fams = lbl_b["truth_key"].to_list() if "truth_key" in lbl_b.columns else [str(x) for x in lbl_b["bag_id"].to_list()]
        panels[pname] = {
            "in_dir": p_in,
            "qdf": qdf,
            "cdf": cdf,
            "lbl_b": lbl_b,
            "ids": lbl_b["bag_id"].to_list(),
            "fams": fams,
            "lib": lib,
            "c1_new": C1CandidateStore.load(c1_cache_dir / c1_name) if (c1_cache_dir / c1_name).is_file() else None,
            "c1_ref": C1CandidateStore.load(ref_c1_cache_dir / c1_name) if (ref_c1_cache_dir / c1_name).is_file() else None,
            "norm_fname": "h1_k128.parquet" if pname == "h1_zeroce" else "np500_k128.parquet",
        }

    def _align_mrr(df: pl.DataFrame, ids: list[int], col: str) -> list[float]:
        mp = dict(mrr25_per_query(df, "bag_id", "is_true", col).iter_rows())
        return [float(mp.get(i, 0.0)) for i in ids]

    scored: dict[str, dict[str, pl.DataFrame]] = {"new": {}, "ref": {}}
    report: dict = {"models": {}}
    for tag, ck_p, norm_dir, c1_key in (
        ("new", new_ckpt, new_eval_dir, "c1_new"),
        ("ref", ref_ckpt, ref_eval_dir, "c1_ref"),
    ):
        if not ck_p.is_file():
            continue
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        cfg = SpecUniConfig(**ck["config"])
        m = SpecUni(cfg)
        m.load_state_dict(ck["model"], strict=True)
        m.to(device).eval()
        dmode = str(getattr(cfg, "denoise_mode", "raw"))
        m_rep: dict = {"ckpt": str(ck_p), "d_cross": int(cfg.d_cross), "denoise_mode": dmode, "use_latent_ce": bool(cfg.use_latent_ce)}
        for pname, pinfo in panels.items():
            df_z = score_specuni_panel(
                m,
                pinfo["qdf"],
                pinfo["cdf"],
                pinfo["in_dir"] / "read-table/spectra",
                pinfo["in_dir"] / "read-table/packed",
                device,
                id_col="bag_id",
                batch_queries=1,
                library_sidecar=pinfo["lib"],
                c1_store=pinfo[c1_key],
                use_tta=False,
                denoise_mode=dmode,
                mask_zero_ce=True,
            )
            df_z.write_parquet(out_dir / f"{tag}_{pname}.parquet")
            scored[tag][pname] = df_z
            n_nan = sum(
                int(df_z[c].is_nan().sum() + df_z[c].is_null().sum())
                for c in ("specuni_score", "specuni_rag", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel")
                if c in df_z.columns
            )
            n_q = pinfo["lbl_b"].height
            p_rep: dict = {"n_nan": n_nan}
            for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel"):
                if col in df_z.columns:
                    p_rep[col] = round(mrr25_denom(df_z, "bag_id", "is_true", col, n_q), 5)
            norm_fp = norm_dir / pinfo["norm_fname"]
            if norm_fp.is_file():
                df_norm = pl.read_parquet(norm_fp)
                p_rep["delta_vs_normal_ce"] = {}
                for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd"):
                    if col in df_z.columns and col in df_norm.columns:
                        p_rep["delta_vs_normal_ce"][col] = paired_family_bootstrap(
                            _align_mrr(df_z, pinfo["ids"], col),
                            _align_mrr(df_norm, pinfo["ids"], col),
                            pinfo["fams"],
                        )
            m_rep[pname] = p_rep
        report["models"][tag] = m_rep
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "new" in scored and "ref" in scored:
        report["new_vs_ref_zeroce"] = {}
        for pname, pinfo in panels.items():
            if pname in scored["new"] and pname in scored["ref"]:
                dn = scored["new"][pname]
                dr = scored["ref"][pname]
                comp_p: dict = {}
                for col in ("specuni_rag", "specuni_score", "specuni_ll_fwd", "specuni_r_cross", "specuni_s_duel"):
                    if col in dn.columns and col in dr.columns:
                        comp_p[col] = paired_family_bootstrap(
                            _align_mrr(dn, pinfo["ids"], col),
                            _align_mrr(dr, pinfo["ids"], col),
                            pinfo["fams"],
                        )
                report["new_vs_ref_zeroce"][pname] = comp_p
    report["elapsed_s"] = round(time.monotonic() - t_z0, 1)
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="SpecUni v23-Scale384-ZeroCE-PF3 pipeline")
    p.add_argument("--stages", type=str, default="stage1,stage2a,stage2b,eval", help="Comma-separated stages to run")
    p.add_argument("--out-s1", type=Path, default=RUNS / "specuni/v23_scale384_stage1")
    p.add_argument("--out-s2a", type=Path, default=RUNS / "specuni/v23_scale384_stage2a")
    p.add_argument("--out-s2b", type=Path, default=RUNS / "specuni/v23_scale384_zeroce_pf3")
    p.add_argument("--work-dir", type=Path, default=DATA / "tmp/specuni_v23_scale384_20261202")
    p.add_argument("--c1-ckpt", type=Path, default=RUNS / "c1_matcher/peakformer_v3/best.pt")
    p.add_argument("--d-cross", type=int, default=384)
    p.add_argument("--s1-steps", type=int, default=8000)
    p.add_argument("--s1-batch-bags", type=int, default=5)
    p.add_argument("--s2a-steps", type=int, default=8000)
    p.add_argument("--s2a-batch-bags", type=int, default=8)
    p.add_argument("--cands", type=int, default=20)
    p.add_argument("--train-s-max", type=int, default=4)
    p.add_argument("--cache-batch-bags", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    t0 = time.monotonic()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    c1_cache_dir = work / "c1_pf3_cache"
    eval_dir = work / "eval_full"
    export_dir = work / "v8_export"
    ckpt_s1 = Path(args.out_s1) / "ema_stage2a.pt"
    ckpt_s2a = Path(args.out_s2a) / "ema_stage2a.pt"
    ckpt_s2b = Path(args.out_s2b) / "ema_stage2b.pt"

    if "stage1" in stages:
        if not ckpt_s1.is_file():
            print(f"[v23] === Stage-1: 10xData d_cross={args.d_cross} ({args.s1_steps} steps, B={args.s1_batch_bags}, K={args.cands}, S={args.train_s_max}) ===", flush=True)
            train_main([
                "stage2a",
                "--out-dir", str(args.out_s1),
                "--v7-arch",
                "--d-cross", str(args.d_cross),
                "--cross-layers", "4",
                "--duel-axial-layers", "3",
                "--layerscale-init", "0.28",
                "--freeze-bottom-gnn", "0",
                "--bottom-gnn-lr-scale", "0.05",
                "--backbone-lr-scale", "0.10",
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
                "--use-latent-ce",
                "--ce-drop-prob", "0.45",
                "--ce-aux-weight", "0.10",
                "--use-mass-self-cal",
                "--batch-bags", str(args.s1_batch_bags),
                "--cands", str(args.cands),
                "--train-s-max", str(args.train_s_max),
                "--total-steps", str(args.s1_steps),
                "--wall-budget-s", "0",
                "--lr", "3e-4",
                "--min-lr", "2e-5",
                "--warmup-steps", "300",
                "--s3-perm-weight", "0.25",
                "--perm-ramp-start", "400",
                "--perm-ramp-steps", "800",
                "--l2sp-weight", "1e-2",
                "--seed", str(args.seed),
            ])
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            print(f"[v23] reusing existing Stage-1 ckpt: {ckpt_s1}", flush=True)

    if "stage2a" in stages:
        if not ckpt_s2a.is_file():
            print(f"[v23] === Stage-2a: Frozen Head-1 + 100% S3 d_cross={args.d_cross} ({args.s2a_steps} steps, B={args.s2a_batch_bags}, K={args.cands}, S={args.train_s_max}) ===", flush=True)
            train_main([
                "stage2a",
                "--out-dir", str(args.out_s2a),
                "--init-ckpt", str(ckpt_s1),
                "--init-head1-only",
                "--freeze-head1",
                "--l2sp-weight", "0.0",
                "--v7-arch",
                "--d-cross", str(args.d_cross),
                "--cross-layers", "4",
                "--duel-axial-layers", "3",
                "--layerscale-init", "0.28",
                "--freeze-bottom-gnn", "0",
                "--bottom-gnn-lr-scale", "0.05",
                "--backbone-lr-scale", "0.10",
                "--bottom-gnn-layers", "3",
                "--domain-rebalance",
                "--expanded-v4-data",
                "--expanded-v4-frac", "0.0",
                "--denoise-mode", "ABC",
                "--use-atom-peak",
                "--atom-peak-gate-init", "0.05",
                "--use-peak-duel",
                "--use-latent-ce",
                "--ce-drop-prob", "0.45",
                "--ce-aux-weight", "0.10",
                "--use-mass-self-cal",
                "--batch-bags", str(args.s2a_batch_bags),
                "--cands", str(args.cands),
                "--train-s-max", str(args.train_s_max),
                "--total-steps", str(args.s2a_steps),
                "--wall-budget-s", "0",
                "--lr", "3e-4",
                "--min-lr", "2e-5",
                "--warmup-steps", "300",
                "--s3-perm-weight", "0.25",
                "--perm-ramp-start", "400",
                "--perm-ramp-steps", "800",
                "--seed", str(args.seed),
            ])
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            print(f"[v23] reusing existing Stage-2a ckpt: {ckpt_s2a}", flush=True)

        # Verify 100% bit-identical Head-1 lock
        sd1 = torch.load(ckpt_s1, map_location="cpu", weights_only=False)["model"]
        sd2 = torch.load(ckpt_s2a, map_location="cpu", weights_only=False)["model"]
        fwd_keys = [k for k in sd1 if k.startswith("forward_v5.")]
        n_eq = sum(1 for k in fwd_keys if torch.equal(sd1[k], sd2[k]))
        print(f"[v23] Head-1 bit-identical check: {n_eq}/{len(fwd_keys)} forward_v5 tensors match Stage-1", flush=True)
        assert n_eq == len(fwd_keys), f"Head-1 drift detected: {n_eq}/{len(fwd_keys)}"

    if "stage2b" in stages:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        c1_stats = _build_pf3_c1_caches(args.c1_ckpt, c1_cache_dir, device)
        (work / "pf3_cache_stats.json").write_text(json.dumps(c1_stats, indent=2) + "\n")
        if not ckpt_s2b.is_file():
            print(f"[v23] === Stage-2b: C1PeakFormer v3 RAG readout -> {ckpt_s2b} ===", flush=True)
            train_main([
                "stage2b",
                "--out-dir", str(args.out_s2b),
                "--init-ckpt", str(ckpt_s2a),
                "--cache-batch-bags", str(args.cache_batch_bags),
                "--rag-batch-bags", "32",
                "--cands", "24",
                "--epochs", "6",
                "--lr", "3e-4",
                "--weight-decay", "0.03",
                "--rag-dropout", "0.35",
                "--use-exact-flash-feat",
                "--use-c1-readout",
                "--c1-dropout", "0.45",
                "--c1-gate-scale", "8.0",
                "--c1-lr-scale", "1.5",
                "--c1-oos-weight", "1.0",
                "--sg-perm-bags", "0",
                "--sg-perm-weight", "0.0",
                "--c1-scores-path", str(c1_cache_dir / "s3_fit_c1_scores.parquet"),
                "--seed", str(args.seed),
            ])
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            print(f"[v23] reusing existing Stage-2b ckpt: {ckpt_s2b}", flush=True)

    if "eval" in stages:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not (eval_dir / "eval_report.json").is_file():
            print(f"[v23] === Full 5-Panel Eval (eager, batch_queries=1) -> {eval_dir} ===", flush=True)
            eval_main([
                "--ckpt", str(ckpt_s2b),
                "--out-dir", str(eval_dir),
                "--mode", "full",
                "--batch-queries", "1",
                "--rag-eval",
                "--no-compile",
                "--c1-cache-dir", str(c1_cache_dir),
                "--export-dir", str(export_dir),
            ])
        else:
            print(f"[v23] reusing existing 5-panel eval in {eval_dir}", flush=True)

        # RAG+C1 SwapGuard on NP500-k128
        ck = torch.load(ckpt_s2b, map_location="cpu", weights_only=False)
        cfg = SpecUniConfig(**ck["config"])
        m = SpecUni(cfg).to(device)
        m.load_state_dict(ck["model"], strict=True)
        m.eval()
        rag_sg = _eval_rag_swapguard(
            m,
            eval_dir,
            device,
            c1_store=C1CandidateStore.load(c1_cache_dir / "np500_c1_scores.parquet"),
            batch_queries=1,
            denoise_mode=str(getattr(cfg, "denoise_mode", "raw")),
        )
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        v21_pf2_eval = DATA / "tmp/specuni_stage2b_pf2_20261202/v21_zeroce_peakduel_pf2/eval_full"
        d10x_pf2_eval = DATA / "tmp/specuni_stage2b_pf2_20261202/data10x_v1_pf2/eval_full"
        v7_base_eval = DATA / "tmp/specuni_v7_arch_20261130/eval_full"

        comp: dict = {
            "elapsed_total_s": round(time.monotonic() - t0, 1),
            "rag_swapguard_np500_k128": rag_sg,
            "h1_per_head": _per_head_breakdown(eval_dir, "h1_k128.parquet"),
            "np500_per_head": _per_head_breakdown(eval_dir, "np500_k128.parquet"),
        }
        if v21_pf2_eval.is_dir():
            comp["vs_v21_pf2"] = _paired_comparison(eval_dir, v21_pf2_eval, c1_cache_dir, "v21_zeroce_peakduel_pf2")
        if d10x_pf2_eval.is_dir():
            comp["vs_data10x_v1_pf2"] = _paired_comparison(eval_dir, d10x_pf2_eval, c1_cache_dir, "data10x_v1_pf2")
        comp["ensembles"] = _ensemble_check(
            eval_dir,
            {"v21_pf2": v21_pf2_eval, "data10x_v1_pf2": d10x_pf2_eval, "v7_base": v7_base_eval},
        )
        sd2a = torch.load(ckpt_s2a, map_location="cpu", weights_only=False)["model"]
        gates: dict = {}
        for gkey in ("atom_peak.res_gate", "duel_head.peak_duel.res_gate"):
            if gkey in sd2a:
                t = sd2a[gkey].float()
                gates[gkey] = {"norm": round(float(t.norm().item()), 5), "abs_mean": round(float(t.abs().mean().item()), 5), "abs_max": round(float(t.abs().max().item()), 5)}
        if gates:
            comp["gate_norms"] = gates
        (work / "comparison_report.json").write_text(json.dumps(comp, indent=2) + "\n")
        print("COMPARISON REPORT:", json.dumps(comp, indent=2), flush=True)

        # Zero-CE diagnostic vs v21_pf2
        print("[v23] === Zero-CE Diagnostic (H1-ZeroCE & NP500-ZeroCE vs v21_pf2) ===", flush=True)
        z_rep = _run_zeroce_diagnostic(
            new_ckpt=ckpt_s2b,
            new_eval_dir=eval_dir,
            ref_ckpt=RUNS / "specuni/v21_zeroce_peakduel_pf2/ema_stage2b.pt",
            ref_eval_dir=v21_pf2_eval,
            c1_cache_dir=c1_cache_dir,
            ref_c1_cache_dir=DATA / "tmp/specuni_stage2b_pf2_20261202/c1_pf2_cache",
            out_dir=work / "zeroce_diag",
        )
        (work / "zeroce_diagnostic.json").write_text(json.dumps(z_rep, indent=2) + "\n")
        print("ZEROCE DIAGNOSTIC:", json.dumps(z_rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
