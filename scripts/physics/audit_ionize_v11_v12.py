"""Part 1 Track D: Full-coverage IonizeBayes audit on live v11-Unify & v12-Unify + SwapGuard + Miss Diagnosis.

Strict compliance:
  - ZERO sealed H2 access (`check_unsealed` on all paths),
  - ZERO NIST, ZERO `pc_sids`, ZERO raw BPI (strictly within-molecule log-ratios & presence),
  - Strict V4 zero-exposure (`v1-v4-full` & `v3-coupled` checkpoints trained V4-clean),
  - Uses MolStore memmaps directly (zero RDKit hotpath; lazy RDKit fallback only for uncached written SMILES),
  - Saves Top-16 v11/v12 finalists for W1/H1/NP500/SwapGuard to `--out-dir` for Part 2 sub-ppm audit.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from casmi.absent import slotfill  # noqa: E402
from casmi.ionize.evaluate import load_checkpoint  # noqa: E402
from casmi.ionize.features import (  # noqa: E402
    N_PHYSCHEM,
    PHYSCHEM_NAMES,
    WL_DIM,
    PackedGraphs,
    extract_physchem_and_wl,
    graph_from_smiles,
)
from casmi.ionize.model import SLICE_PRESENCE  # noqa: E402
from casmi.ionize.score import (  # noqa: E402
    BagObservation,
    ScanInput,
    extract_bag_observation,
    score_bag,
)
from casmi.ionize.sidecar import compute_prec_tic_numba  # noqa: E402
from casmi.ionize.train import predict_molecules_batched  # noqa: E402
from casmi.metric import grouped_rr  # noqa: E402
from casmi.molstore import MolStore, mol_cache  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from casmi.v8_unify.decision import (  # noqa: E402
    load_bundle,
    make_family_folds,
    score_bundle,
)
from casmi.v8_unify.replay import (  # noqa: E402
    SLOT_WEIGHTS_REL,
    SWAPGUARD_PERM_CAP,
    SWAPGUARD_RHO_CAP,
    EnginePlugin,
    apply_plugins,
    eval_issued_rr,
    issue_top25_from_scores,
    load_h1_panel,
    load_np500_panel,
    load_swapguard_tables,
    load_w1_held_panel,
    paired_family_bootstrap,
)
from scripts.v11_unify.fit_eval_v11_unify import (  # noqa: E402
    DATA,
    SEV2_5M_V28_NAMES,
    _attach_fh_and_specuni,
    _build_truth_mask,
    _load_specuni_panel_df,
    _load_swapguard_specuni,
    _v11_plugins,
)

V1_CKPT = DATA / "tmp/ionize_bayes_20261129/runs/v4-full/ema_best.pt"
V3_CKPT = DATA / "tmp/ionize_bayes_20261129/runs/v3-coupled/ema_best.pt"


def _build_obs_from_parquet(
    queries_df: pl.DataFrame,
    spectra_parquet: Path,
    spectra_store_dir: Path | None,
    *,
    is_corpus: bool = False,
) -> tuple[dict[int, BagObservation], dict[int, dict]]:
    """Build per-qid BagObservation & stratum metadata from query spectra lists."""
    qids = queries_df["qid"].cast(pl.Int64).to_list()
    sps_list = queries_df["spectra"].to_list()
    needed = np.unique(np.concatenate([np.asarray(s, np.int64) for s in sps_list if len(s) > 0]))

    cols = ["lib", "instrument", "adduct", "mode", "base_peak_intensity", "ce"]
    meta = pl.read_parquet(check_unsealed(spectra_parquet), columns=cols).with_row_index("sid")
    sub = meta.filter(pl.col("sid").is_in(needed.tolist()))
    r_arr = sub["sid"].to_numpy().astype(np.int64)

    if spectra_store_dir is not None:
        st = SpectrumStore(check_unsealed(spectra_store_dir))
    else:
        st = SpectrumStore()
    pt_arr = compute_prec_tic_numba(st.mz, st.intensity, st.peak_off, st.precursor_mz, r_arr)

    by_sid: dict[int, tuple[ScanInput, str]] = {}
    libs = sub["lib"].to_list()
    insts = sub["instrument"].to_list()
    adds = sub["adduct"].to_list()
    modes = sub["mode"].to_list()
    bpis = sub["base_peak_intensity"].to_list()
    ces = sub["ce"].to_list()
    for i, sid in enumerate(r_arr):
        bval = float(bpis[i]) if (bpis[i] is not None and math.isfinite(float(bpis[i]))) else float("nan")
        ce_t = tuple(float(x) for x in ces[i] if x is not None and math.isfinite(float(x))) if ces[i] is not None else ()
        si = ScanInput(
            adduct=str(adds[i] or ""),
            mode=str(modes[i] or ""),
            bpi=bval,
            ce=ce_t,
            prec_tic=float(pt_arr[i]),
            is_gnps=(str(libs[i] or "").lower() == "gnps"),
        )
        by_sid[int(sid)] = (si, str(insts[i] or ""))

    obs_by_q: dict[int, BagObservation] = {}
    meta_by_q: dict[int, dict] = {}
    for qid, sps in zip(qids, sps_list, strict=True):
        scans = []
        has_timstof = False
        for s in sps:
            rec = by_sid.get(int(s))
            if rec is not None:
                scans.append(rec[0])
                if "tims" in rec[1].lower():
                    has_timstof = True
        obs = extract_bag_observation(scans)
        obs_by_q[int(qid)] = obs
        bits = obs.presence_bits
        meta_by_q[int(qid)] = {
            "dual_pol": bool(bits[0] == 1 and bits[1] == 1),
            "dual_pol_bpi": bool(obs.pol_obs is not None),
            "has_neg": bool(bits[1] == 1),
            "has_na": bool(bits[2] == 1),
            "has_nh4": bool(bits[3] == 1),
            "has_formate": bool(bits[4] == 1),
            "has_cl": bool(bits[5] == 1),
            "minor_adduct": bool(sum(bits[1:]) > 0),
            "multi_ce_bpi": bool(len(obs.ce_bpi_obs) > 0),
            "has_bpi_ratio": bool(obs.has_bpi_ratio),
            "timstof": has_timstof,
            "n_scans": len(scans),
        }
    return obs_by_q, meta_by_q


def _predict_unique_smiles_both(
    uniq_smiles: list[str],
    models: dict[str, tuple[torch.nn.Module, dict]],
    device: torch.device,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Predict `(U, 33)` params for each model AND `(U, 54)` physchem via MolStore + lazy RDKit fallback."""
    t0 = time.monotonic()
    n = len(uniq_smiles)
    cache = mol_cache()
    store = MolStore(cache)
    found_df = cache.found(pl.Series("smiles", uniq_smiles))
    smi_to_mid = dict(found_df.iter_rows())

    cached_pos: list[int] = []
    cached_mids: list[int] = []
    miss_pos: list[int] = []
    miss_smis: list[str] = []
    for i, smi in enumerate(uniq_smiles):
        mid = smi_to_mid.get(smi)
        if mid is not None and int(store.status[int(mid)]) == 0:
            cached_pos.append(i)
            cached_mids.append(int(mid))
        else:
            miss_pos.append(i)
            miss_smis.append(smi)

    print(
        f"  [ionize-featurize] unique SMILES={n:,}: MolStore hit={len(cached_pos):,} "
        f"({len(cached_pos)/max(1,n):.1%}), lazy RDKit fallback={len(miss_pos):,}",
        flush=True,
    )

    physchem_all = np.zeros((n, N_PHYSCHEM), dtype=np.float32)
    params_by_model = {k: np.zeros((n, 33), dtype=np.float32) for k in models}
    amp_dtype = torch.float32 if device.type == "cpu" else torch.bfloat16

    if cached_pos:
        pg_store = PackedGraphs(
            atom_feat=store.atom_feat,
            atom_off=store.atom_off,
            bonds=store.bonds,
            bond_feat=store.bond_feat,
            bond_off=store.bond_off,
        )
        mids_arr = np.asarray(cached_mids, dtype=np.int64)
        pos_arr = np.asarray(cached_pos, dtype=np.int64)
        phys_c, wo_c, wi_c, wv_c = extract_physchem_and_wl(pg_store, mids_arr, wl_dim=WL_DIM)
        physchem_all[pos_arr] = phys_c
        for mname, (model, _) in models.items():
            p = predict_molecules_batched(
                model, pg_store, mids_arr, phys_c, wo_c, wi_c, wv_c, device, batch_size=2048, amp_dtype=amp_dtype
            )
            params_by_model[mname][pos_arr] = p

    if miss_pos:
        pg_miss = graph_from_smiles(miss_smis)
        rows_m = np.arange(len(miss_smis), dtype=np.int64)
        pos_m = np.asarray(miss_pos, dtype=np.int64)
        phys_m, wo_m, wi_m, wv_m = extract_physchem_and_wl(pg_miss, rows_m, wl_dim=WL_DIM)
        physchem_all[pos_m] = phys_m
        for mname, (model, _) in models.items():
            p = predict_molecules_batched(
                model, pg_miss, rows_m, phys_m, wo_m, wi_m, wv_m, device, batch_size=2048, amp_dtype=amp_dtype
            )
            params_by_model[mname][pos_m] = p

    print(f"  [ionize-featurize] done in {time.monotonic() - t0:.1f}s", flush=True)
    return params_by_model, physchem_all


def _score_df_channels(
    df: pl.DataFrame,
    obs_by_q: dict[int, BagObservation],
    u_idx: np.ndarray,
    u_params: np.ndarray,
    ckpt: dict,
    *,
    group_by_formula: bool = True,
) -> dict[str, np.ndarray]:
    """Score rows of `df` with IonizeBayes channels, centered within `(qid, formula)` or `(qid,)`."""
    n = df.height
    ch_names = (
        "ll_pol",
        "ll_adduct",
        "ll_ce_bpi",
        "ll_bpi_only",
        "ll_prec_surv",
        "ll_pres_minor",
        "ll_pres_obs",
        "ll_pres_full",
        "ll_bpi_prec",
        "ll_bpi_pres_minor",
        "ll_zpol_diff",
        "ll_formate",
    )
    out = {c: np.zeros(n, dtype=np.float64) for c in ch_names}
    if n == 0:
        return out

    lsb = np.asarray(ckpt["log_sigma_base"], dtype=np.float64)
    nu = np.asarray(ckpt["nu"], dtype=np.float64)

    qids = df["qid"].to_numpy()
    if group_by_formula and "formula" in df.columns:
        forms = df["formula"].fill_null("").to_list()
        keys = [(int(q), f) for q, f in zip(qids, forms, strict=True)]
    else:
        keys = [int(q) for q in qids]

    # Group row indices by key
    groups: dict[object, list[int]] = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)

    for k, idxs in groups.items():
        qid = k[0] if isinstance(k, tuple) else int(k)
        obs = obs_by_q.get(qid)
        if obs is None:
            continue
        idx_arr = np.asarray(idxs, dtype=np.int64)
        valid = u_idx[idx_arr] >= 0
        if not valid.any():
            continue
        v_idx = idx_arr[valid]
        p = u_params[u_idx[v_idx]]
        sc = score_bag(p, obs, lsb, nu, use_hetero=False)
        for c in ("ll_pol", "ll_adduct", "ll_ce_bpi", "ll_bpi_only", "ll_prec_surv", "ll_pres_minor", "ll_pres_obs", "ll_pres_full"):
            out[c][v_idx] = sc[c]
        out["ll_bpi_prec"][v_idx] = sc["ll_bpi_only"] + 0.5 * sc["ll_prec_surv"]
        out["ll_bpi_pres_minor"][v_idx] = sc["ll_bpi_only"] + 0.5 * sc["ll_pres_minor"]

        # Extra diagnostic 1: z_pos - z_neg presence logit polarity contrast (beat alpha on CHO-only in v1!)
        if obs.pol_obs is not None:
            pr = p[:, SLICE_PRESENCE].astype(np.float64)
            z_diff = pr[:, 0] - pr[:, 1]
            # Student-t-like Gaussian match to observed y_pol (rough scale 2.5)
            z_ll = -0.5 * ((obs.pol_obs.y_pol - z_diff) / 2.5) ** 2
            out["ll_zpol_diff"][v_idx] = z_ll - float(z_ll.mean())

        # Extra diagnostic 2: formate [M+CH2O2-H]- specific log-prob
        if obs.presence_bits[4] == 1:
            pr_f = p[:, SLICE_PRESENCE][:, 4].astype(np.float64)
            lp_f = -np.logaddexp(0.0, -pr_f)
            out["ll_formate"][v_idx] = lp_f - float(lp_f.mean())

    return out


def _within_group_auc_mrr(
    df: pl.DataFrame,
    is_true: np.ndarray,
    scores: np.ndarray,
    qids_all: np.ndarray,
    *,
    by_formula: bool = True,
) -> dict:
    """Compute mean within-group AUC (truth vs rivals in same formula or query) and standalone active MRR@25."""
    qids = df["qid"].to_numpy()
    forms = df["formula"].fill_null("").to_list() if ("formula" in df.columns and by_formula) else None
    aucs: list[float] = []
    # Build groups
    groups: dict[object, list[int]] = {}
    if forms is not None:
        for i in range(len(qids)):
            groups.setdefault((int(qids[i]), forms[i]), []).append(i)
    else:
        for i in range(len(qids)):
            groups.setdefault(int(qids[i]), []).append(i)

    active_qids: set[int] = set()
    for k, idxs in groups.items():
        ia = np.asarray(idxs, dtype=np.int64)
        yt = is_true[ia]
        if not yt.any() or yt.all():
            continue
        sc = scores[ia]
        if not np.isfinite(sc).any() or float(np.nanstd(sc)) < 1e-8:
            continue
        qid = k[0] if isinstance(k, tuple) else int(k)
        active_qids.add(qid)
        sc_clean = np.nan_to_num(sc, nan=float(np.nanmean(sc)))
        aucs.append(float(roc_auc_score(yt.astype(int), sc_clean)))

    # Standalone MRR@25 over active_qids (using expected ties via grouped_rr)
    order = np.argsort(qids, kind="mergesort")
    qs = qids[order]
    ts = is_true[order]
    ss = np.nan_to_num(scores[order], nan=-1e9)
    ks = df["ik14"].to_numpy()[order]
    begins = np.flatnonzero(np.r_[True, np.diff(qs) != 0])
    uniq_q = qs[begins]
    rr = np.nan_to_num(grouped_rr(begins, ts, ss, ks), nan=0.0)
    rr_rev = np.nan_to_num(grouped_rr(begins, ts, -ss, ks), nan=0.0)
    rr_map = dict(zip(uniq_q.tolist(), rr.tolist(), strict=True))
    rev_map = dict(zip(uniq_q.tolist(), rr_rev.tolist(), strict=True))
    act_rr = [rr_map.get(int(q), 0.0) for q in qids_all if int(q) in active_qids]
    act_rev = [rev_map.get(int(q), 0.0) for q in qids_all if int(q) in active_qids]
    return {
        "n_active": len(aucs),
        "auc": round(float(np.mean(aucs)), 4) if aucs else float("nan"),
        "active_mrr25": round(float(np.mean(act_rr)), 5) if act_rr else float("nan"),
        "rev_mrr25": round(float(np.mean(act_rev)), 5) if act_rev else float("nan"),
    }


def _eval_swapguard_vec(sg_r: pl.DataFrame, sg_p: pl.DataFrame, sc_r: np.ndarray, sc_p: np.ndarray) -> dict:
    """Exact SwapGuard evaluation matching `_eval_swapguard` (expected-ties grouped_rr AND tie-break MRR)."""
    def _mrr_tiebreak(df: pl.DataFrame, sc: np.ndarray) -> float:
        sub = df.select("qid", "ik14", "is_true").with_columns(pl.Series("__sc", sc).fill_nan(None))
        ranked = (
            sub.sort(["qid", "__sc", "ik14"], descending=[False, True, False], nulls_last=True)
            .with_columns(rk=pl.int_range(1, pl.len() + 1).over("qid"))
            .filter("is_true")
            .group_by("qid")
            .agg(pl.col("rk").min().alias("rk"))
        )
        n_q = int(df["qid"].n_unique())
        return float((1.0 / ranked["rk"].to_numpy()).sum() / max(1, n_q))

    def _mrr_expected_ties(df: pl.DataFrame, sc: np.ndarray) -> float:
        q = df["qid"].to_numpy()
        order = np.argsort(q, kind="mergesort")
        qs = q[order]
        begins = np.flatnonzero(np.r_[True, np.diff(qs) != 0])
        rr = np.nan_to_num(
            grouped_rr(begins, df["is_true"].to_numpy()[order], np.nan_to_num(sc[order], nan=-1e9), df["ik14"].to_numpy()[order]),
            nan=0.0,
        )
        return float(rr.mean())

    r_mrr = _mrr_tiebreak(sg_r, sc_r)
    p_mrr = _mrr_tiebreak(sg_p, sc_p)
    r_et = _mrr_expected_ties(sg_r, sc_r)
    p_et = _mrr_expected_ties(sg_p, sc_p)

    j = (
        sg_r.select("qid", "ik14")
        .with_columns(pl.Series("sr", sc_r))
        .join(sg_p.select("qid", "ik14").with_columns(pl.Series("sp", sc_p)), on=["qid", "ik14"], how="inner")
    )
    rhos: list[float] = []
    for _, grp in j.group_by("qid"):
        a = grp["sr"].to_numpy()
        b = grp["sp"].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        if int(ok.sum()) >= 3 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12:
            r = spearmanr(a[ok], b[ok]).statistic
            if np.isfinite(r):
                rhos.append(float(r))
    med_rho = float(np.median(rhos)) if rhos else 0.0
    gate_pass = bool(p_mrr <= SWAPGUARD_PERM_CAP and med_rho <= SWAPGUARD_RHO_CAP)
    return {
        "right_mrr": round(r_mrr, 5),
        "perm_mrr": round(p_mrr, 5),
        "right_et": round(r_et, 5),
        "perm_et": round(p_et, 5),
        "median_rho": round(med_rho, 5),
        "n_rho_active": len(rhos),
        "gate_pass": gate_pass,
    }


def _compute_margin_z_and_z_ion(
    slots: pl.DataFrame,
    base_score: np.ndarray,
    ion_raw: np.ndarray,
    *,
    by_formula: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-row incumbent top1-top2 margin_z and zero-mean z-scored ionize channel (0 when inactive)."""
    grp = ["qid", "formula"] if by_formula else ["qid"]
    work = slots.select("qid", "formula").with_columns(
        pl.Series("__b", base_score).fill_nan(None),
        pl.Series("__i", ion_raw).fill_nan(None),
    )
    # Within-group z-score of ion_raw (0 when std <= 1e-4)
    i_mean = pl.col("__i").mean().over(*grp)
    i_std = pl.col("__i").std().over(*grp).fill_null(0.0).fill_nan(0.0)
    z_ion = (
        work.select(
            pl.when(i_std > 1e-4)
            .then(((pl.col("__i") - i_mean) / i_std).clip(-3.0, 3.0))
            .otherwise(0.0)
            .fill_null(0.0)
            .fill_nan(0.0)
        )
        .to_series()
        .to_numpy()
    )
    # Per-query top-25 std-normalized top1-top2 margin_z on base_score
    t25 = (
        work.select("qid", "__b")
        .sort(["qid", "__b"], descending=[False, True], nulls_last=True)
        .group_by("qid")
        .agg(
            __b1=pl.col("__b").first(),
            __b2=pl.col("__b").slice(1, 1).first(),
            __sd=pl.col("__b").head(25).std().fill_null(1.0).fill_nan(1.0).replace(0.0, 1.0),
        )
    )
    jm = work.select("qid").join(t25, on="qid", how="left", maintain_order="left")
    mz = (
        ((jm["__b1"] - jm["__b2"]).clip(0.0, None) / jm["__sd"].clip(1e-6, None))
        .clip(0.0, 4.0)
        .fill_null(0.0)
        .fill_nan(0.0)
        .to_numpy()
    )
    return mz, z_ion


def _fast_panel_rr(
    slots_sub: pl.DataFrame,
    scores: np.ndarray,
    owners: pl.DataFrame,
    is_true: np.ndarray,
) -> np.ndarray:
    """Fast exact MRR@25 (deduplicated by ik14/metric_key on top-K subset) aligned to `owners["qid"]`."""
    # Deduplicate per (qid, ik14) keeping max score (matching issue_top25_from_scores on already metric-key-mapped rows)
    df = slots_sub.select("qid", "ik14").with_columns(
        pl.Series("__sc", scores),
        pl.Series("__t", is_true),
    )
    dedup = (
        df.sort(["qid", "__sc", "ik14"], descending=[False, True, False], nulls_last=True)
        .unique(["qid", "ik14"], keep="first", maintain_order=True)
        .with_columns(rk=pl.int_range(1, pl.len() + 1).over("qid"))
    )
    hit = (
        dedup.filter(pl.col("__t") & (pl.col("rk") <= 25))
        .group_by("qid")
        .agg((1.0 / pl.col("rk").min().cast(pl.Float64)).alias("rr"))
    )
    out = owners.select("qid").join(hit, on="qid", how="left", maintain_order="left")["rr"].fill_null(0.0).to_numpy()
    return out


def _miss_diagnosis(
    name: str,
    slots_sub: pl.DataFrame,
    base_score: np.ndarray,
    is_true: np.ndarray,
    u_idx: np.ndarray,
    physchem: np.ndarray,
    v1_scores: dict[str, np.ndarray],
    v3_scores: dict[str, np.ndarray],
    meta_by_q: dict[int, dict],
    owners: pl.DataFrame,
) -> dict:
    """Diagnose Top-8 misses: do truth and Rank-1 rival differ in acid/base functional groups?"""
    fg_cols = {
        "COOH": PHYSCHEM_NAMES.index("n_carboxylic_acid"),
        "phenol": PHYSCHEM_NAMES.index("n_phenol"),
        "aliph_oh": PHYSCHEM_NAMES.index("n_aliph_oh"),
        "tert_amine": PHYSCHEM_NAMES.index("n_tert_aliph_amine"),
        "prim_sec_amine": PHYSCHEM_NAMES.index("n_prim_aliph_amine"),
        "sec_amine": PHYSCHEM_NAMES.index("n_sec_aliph_amine"),
        "sulfonamide": PHYSCHEM_NAMES.index("n_sulfonamide_nh"),
        "glycoside": PHYSCHEM_NAMES.index("n_glycosidic_acetal"),
        "lactone": PHYSCHEM_NAMES.index("n_lactone_cyclic"),
        "ester": PHYSCHEM_NAMES.index("n_ester_acyclic"),
        "n_N": PHYSCHEM_NAMES.index("n_N_s"),
    }
    df = slots_sub.select("qid", "ik14", "formula").with_columns(
        pl.Series("__sc", base_score),
        pl.Series("__t", is_true),
        pl.Series("__row_i", np.arange(slots_sub.height, dtype=np.int64)),
    )
    ranked = (
        df.sort(["qid", "__sc", "ik14"], descending=[False, True, False], nulls_last=True)
        .unique(["qid", "ik14"], keep="first", maintain_order=True)
        .with_columns(rk=pl.int_range(1, pl.len() + 1).over("qid"))
    )
    # Collect rank-1 and truth (rank 2..25) pairs
    r1_map: dict[int, tuple[int, str]] = {}
    tr_map: dict[int, tuple[int, int, str]] = {}
    for q, rk, ri, ist, fml in ranked.select("qid", "rk", "__row_i", "__t", "formula").iter_rows():
        q = int(q)
        if rk == 1:
            r1_map[q] = (int(ri), str(fml or ""))
        if ist and q not in tr_map:
            tr_map[q] = (int(rk), int(ri), str(fml or ""))

    owner_pool = dict(zip(owners["qid"].to_list(), owners["pool"].to_list(), strict=True)) if "pool" in owners.columns else {}

    def _summarize(q_filter) -> dict:
        n_miss = 0
        n_same_f = 0
        n_fg_diff = 0
        n_cho = 0
        v1_wins = {c: [0, 0] for c in ("ll_bpi_only", "ll_pres_minor", "ll_bpi_pres_minor", "ll_zpol_diff", "ll_formate")}
        v3_wins = {c: [0, 0] for c in ("ll_bpi_only", "ll_pres_minor", "ll_bpi_pres_minor", "ll_zpol_diff", "ll_formate")}
        for q, (trk, tri, tfml) in tr_map.items():
            if not (2 <= trk <= 25) or q not in r1_map or not q_filter(q):
                continue
            r1i, r1fml = r1_map[q]
            ut, ur = int(u_idx[tri]), int(u_idx[r1i])
            if ut < 0 or ur < 0:
                continue
            n_miss += 1
            if tfml == r1fml:
                n_same_f += 1
            pt, pr = physchem[ut], physchem[ur]
            if pt[fg_cols["n_N"]] == 0.0:
                n_cho += 1
            # Check if any key ionization functional group differs
            diff_any = any(abs(float(pt[ci]) - float(pr[ci])) > 1e-4 for k, ci in fg_cols.items() if k != "n_N")
            if diff_any:
                n_fg_diff += 1
            for c in v1_wins:
                dt = float(v1_scores[c][tri] - v1_scores[c][r1i])
                if abs(dt) > 1e-6:
                    v1_wins[c][1] += 1
                    if dt > 0:
                        v1_wins[c][0] += 1
                dt3 = float(v3_scores[c][tri] - v3_scores[c][r1i])
                if abs(dt3) > 1e-6:
                    v3_wins[c][1] += 1
                    if dt3 > 0:
                        v3_wins[c][0] += 1
        return {
            "n_miss_2_25": n_miss,
            "same_formula_frac": round(n_same_f / max(1, n_miss), 3),
            "fg_diff_frac": round(n_fg_diff / max(1, n_miss), 3),
            "cho_only_frac": round(n_cho / max(1, n_miss), 3),
            "v1_win_rate": {c: f"{w}/{t} ({w/max(1,t):.3f})" for c, (w, t) in v1_wins.items() if t > 0},
            "v3_win_rate": {c: f"{w}/{t} ({w/max(1,t):.3f})" for c, (w, t) in v3_wins.items() if t > 0},
        }

    res = {"all": _summarize(lambda q: True)}
    if name == "w1":
        res["envnp"] = _summarize(lambda q: owner_pool.get(q) == "np")
        res["dual_pol"] = _summarize(lambda q: meta_by_q.get(q, {}).get("dual_pol", False))
        res["envnp_dual_pol"] = _summarize(lambda q: owner_pool.get(q) == "np" and meta_by_q.get(q, {}).get("dual_pol", False))
        res["formate"] = _summarize(lambda q: meta_by_q.get(q, {}).get("has_formate", False))
    elif name == "h1":
        res["minor_adduct"] = _summarize(lambda q: meta_by_q.get(q, {}).get("minor_adduct", False))
        res["formate"] = _summarize(lambda q: meta_by_q.get(q, {}).get("has_formate", False))
    elif name == "np500":
        res["has_neg"] = _summarize(lambda q: meta_by_q.get(q, {}).get("has_neg", False))
        res["has_na"] = _summarize(lambda q: meta_by_q.get(q, {}).get("has_na", False))
        res["dual_pol"] = _summarize(lambda q: meta_by_q.get(q, {}).get("dual_pol", False))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=DATA / "tmp/v11_unify_20261203/caches")
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/physics_trackd_20261203")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.monotonic()
    sf_weights = slotfill.Weights.load(check_unsealed(DATA / SLOT_WEIGHTS_REL))
    v11_bundle = load_bundle(check_unsealed(_REPO_ROOT / "configs/v11_unify_bundle.json"))
    v12_bundle = load_bundle(check_unsealed(_REPO_ROOT / "configs/v12_unify_bundle.json"))
    v28_dir = args.cache_dir / "su1m_v28"

    with Scope() as scope:
        print("[1/6] Loading live v11/v12 panels (W1, H1, NP500, SwapGuard)...", flush=True)
        w1 = load_w1_held_panel(DATA, include_archived_plugins=False)
        w1.slots, _ = apply_plugins(w1.slots, _v11_plugins(args.cache_dir, "w1"))
        su_w1 = _load_specuni_panel_df(args.cache_dir, "w1", SEV2_5M_V28_NAMES, v28_dir=v28_dir)
        w1.slots = _attach_fh_and_specuni(w1.slots, args.cache_dir / "fh_w1.parquet", su_w1)

        h1 = load_h1_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(args.cache_dir, "h1"))
        su_h1 = _load_specuni_panel_df(args.cache_dir, "h1", SEV2_5M_V28_NAMES, v28_dir=v28_dir)
        h1.slots = _attach_fh_and_specuni(h1.slots, args.cache_dir / "fh_h1.parquet", su_h1)

        np5 = load_np500_panel(DATA, include_archived_plugins=False, extra_plugins=_v11_plugins(args.cache_dir, "np500"))
        su_np = _load_specuni_panel_df(args.cache_dir, "np500", SEV2_5M_V28_NAMES, v28_dir=v28_dir)
        np5.slots = _attach_fh_and_specuni(np5.slots, args.cache_dir / "fh_np500.parquet", su_np)

        # SwapGuard exact v11/v12 tables
        e2e_sg_r = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_e2e_v2_ortho_scores.parquet"
        e2e_sg_p = DATA / "tmp/e2e_v2_10x_zeroce_20261203/eval_fused/fused/swapguard/sg_table_perm_e2e_v2_ortho_scores.parquet"
        sg_r, sg_p, _ = load_swapguard_tables(
            DATA,
            extra_right_plugins=[
                EnginePlugin("tcv3", (args.cache_dir / "tcv3_sg_right.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_right.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_r,), {"e2e_v2_score": "e2e_score"}, replace_existing=True),
            ],
            extra_perm_plugins=[
                EnginePlugin("tcv3", (args.cache_dir / "tcv3_sg_perm.parquet",), {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"}, replace_existing=True),
                EnginePlugin("fwd5", (DATA / "tmp/forward_v5_10x_zeroce_20261203/eval/v8_export/sg_perm.parquet",), {"fwd_v5_bilat": "fwd5_bilat", "fwd_v5_ll": "fwd5_ll"}, replace_existing=True),
                EnginePlugin("fwd45_tta", (DATA / "tmp/v8_release_20261129/export/forward_tta/v45/np500-table_perm.parquet",), {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"}, replace_existing=True),
                EnginePlugin("e2e_v2", (e2e_sg_p,), {"e2e_v2_score": "e2e_score"}, replace_existing=True),
            ],
        )
        sg_r = sg_r.join(_load_swapguard_specuni(args.cache_dir, "right", specuni_tag="5m_v28", v28_dir=v28_dir), on=["qid", "ik14"], how="left", maintain_order="left")
        sg_p = sg_p.join(_load_swapguard_specuni(args.cache_dir, "perm", specuni_tag="5m_v28", v28_dir=v28_dir), on=["qid", "ik14"], how="left", maintain_order="left")
        t_r = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/table.parquet"), columns=["qid", "ik14", "formula", "row"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        t_p = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/table.parquet"), columns=["qid", "ik14", "formula", "row"]).with_columns(pl.col("qid").cast(pl.Int64)).unique(["qid", "ik14"])
        sg_r = sg_r.join(t_r, on=["qid", "ik14"], how="left", maintain_order="left")
        sg_p = sg_p.join(t_p, on=["qid", "ik14"], how="left", maintain_order="left")

        print("[2/6] Scoring exact v11-Unify & v12-Unify baselines & extracting active Top-96/Top-16 slates...", flush=True)
        key_map: dict[str, str] = {}
        w1_truth, key_map = _build_truth_mask(w1.slots, w1.owners, key_map, args.workers)
        h1_truth, key_map = _build_truth_mask(h1.slots, h1.owners, key_map, args.workers)
        np_truth, key_map = _build_truth_mask(np5.slots, np5.owners, key_map, args.workers)

        panel_info = {}
        for pname, panel, truth_arr in (("w1", w1, w1_truth), ("h1", h1, h1_truth), ("np500", np5, np_truth)):
            sl_in = panel.slots.drop("e2e_p_absent") if "e2e_p_absent" in panel.slots.columns else panel.slots
            sc_v11, _ = score_bundle(sl_in, v11_bundle, sf_weights, arm="arm2")
            sc_v12, _ = score_bundle(sl_in, v12_bundle, sf_weights, arm="arm2")
            p_phys = v11_bundle.pure_physics.score(sl_in, group=("qid", "formula"))

            # Verify exact baseline issued MRR@25
            iss11, key_map = issue_top25_from_scores(panel.slots, sc_v11, key_map, workers=args.workers)
            rr11_exact, _, key_map = eval_issued_rr(iss11, panel.owners, key_map, workers=args.workers)
            iss12, key_map = issue_top25_from_scores(panel.slots, sc_v12, key_map, workers=args.workers)
            rr12_exact, _, key_map = eval_issued_rr(iss12, panel.owners, key_map, workers=args.workers)
            print(f"  {pname.upper()} exact baseline MRR@25: v11={rr11_exact.mean():.5f} | v12={rr12_exact.mean():.5f}", flush=True)

            # Keep union of Top-64 by v11, Top-64 by v12, and all truth rows (100% covers Top-25 + swap headroom!)
            rank_df = panel.slots.select("qid", "ik14", "smiles", "formula", "member", "written", "s2").with_columns(
                pl.Series("__idx", np.arange(panel.slots.height, dtype=np.int64)),
                pl.Series("v11_score", sc_v11),
                pl.Series("v12_score", sc_v12),
                pl.Series("p_phys", p_phys),
                pl.Series("is_true", truth_arr),
            )
            rk11 = rank_df.select("qid", "__idx", "v11_score").sort(["qid", "v11_score"], descending=[False, True], nulls_last=True).with_columns(r11=pl.int_range(1, pl.len() + 1).over("qid")).select("__idx", "r11")
            rk12 = rank_df.select("qid", "__idx", "v12_score").sort(["qid", "v12_score"], descending=[False, True], nulls_last=True).with_columns(r12=pl.int_range(1, pl.len() + 1).over("qid")).select("__idx", "r12")
            rank_df = rank_df.join(rk11, on="__idx", how="left").join(rk12, on="__idx", how="left")
            keep = rank_df.filter((pl.col("r11") <= 64) | (pl.col("r12") <= 64) | pl.col("is_true"))
            # Save Top-16 finalists (union of top-16 v11, top-16 v12, and truth) for Part 2!
            top16 = rank_df.filter((pl.col("r11") <= 16) | (pl.col("r12") <= 16) | pl.col("is_true"))
            top16.write_parquet(args.out_dir / f"{pname}_top16_finalists.parquet")
            panel_info[pname] = {
                "keep": keep,
                "owners": panel.owners,
                "rr11_exact": rr11_exact,
                "rr12_exact": rr12_exact,
            }

        # Free giant full slot tables before IonizeBayes scoring
        del w1, h1, np5
        gc.collect()

        # Also save SwapGuard right/perm physics baseline scores for Part 2
        phys_ref = v11_bundle.pure_physics
        sg_phys_r = phys_ref.score(sg_r, group=("qid",))
        sg_phys_p = phys_ref.score(sg_p, group=("qid",))
        sg_base_res = _eval_swapguard_vec(sg_r, sg_p, sg_phys_r, sg_phys_p)
        print(f"  SwapGuard v11/v12 PurePhysics baseline: {sg_base_res}", flush=True)
        sg_r.select("qid", "ik14", "formula", "row", "is_true").with_columns(pl.Series("p_phys", sg_phys_r)).write_parquet(args.out_dir / "sg_right_phys.parquet")
        sg_p.select("qid", "ik14", "formula", "row", "is_true").with_columns(pl.Series("p_phys", sg_phys_p)).write_parquet(args.out_dir / "sg_perm_phys.parquet")

        print("[3/6] Extracting strictly scale-invariant BagObservations (W1, H1, NP500, SwapGuard)...", flush=True)
        w1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/iso_unified_20261124/w1-packed/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        w1_qdf = w1_qdf.filter(pl.col("qid").is_in(panel_info["w1"]["owners"]["qid"].to_list()))
        w1_obs, w1_meta = _build_obs_from_parquet(w1_qdf, DATA / "corpus/spectra.parquet", None, is_corpus=True)

        h1_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/omni_np_20261124/eval/h1/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        h1_obs, h1_meta = _build_obs_from_parquet(
            h1_qdf,
            DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra.parquet",
            DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
        )

        np_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        np_obs, np_meta = _build_obs_from_parquet(
            np_qdf,
            DATA / "bench/np-series/input-v1/input/spectra.parquet",
            DATA / "bench/np-series/input-v1/input/spectra_store",
        )
        np_perm_qdf = pl.read_parquet(check_unsealed(DATA / "tmp/verifier_20261122/np500/table_perm/queries.parquet")).with_columns(pl.col("qid").cast(pl.Int64))
        sg_perm_obs, _ = _build_obs_from_parquet(
            np_perm_qdf,
            DATA / "bench/np-series/input-v1/input/spectra.parquet",
            DATA / "bench/np-series/input-v1/input/spectra_store",
        )

        print("[4/6] Running IonizeBayesNet (v1-v4-full & v3-coupled) on unique candidates via MolStore...", flush=True)
        device = torch.device("cpu")
        torch.set_num_threads(max(1, args.workers))
        m_v1, ckpt_v1 = load_checkpoint(check_unsealed(V1_CKPT), device)
        m_v3, ckpt_v3 = load_checkpoint(check_unsealed(V3_CKPT), device)
        models = {"v1": (m_v1, ckpt_v1), "v3": (m_v3, ckpt_v3)}

        # Collect all unique SMILES across W1/H1/NP500 kept slates
        all_smi_set: set[str] = set()
        for pname in ("w1", "h1", "np500"):
            all_smi_set.update(s for s in panel_info[pname]["keep"]["smiles"].to_list() if s)
        uniq_smiles = sorted(all_smi_set)
        smi_to_u = {s: i for i, s in enumerate(uniq_smiles)}
        params_by_m, physchem_all = _predict_unique_smiles_both(uniq_smiles, models, device)

        # Also score SwapGuard unique packed rows directly from np500/table/packed (zero SMILES/RDKit needed!)
        sg_rows_needed = np.unique(np.concatenate([sg_r["row"].to_numpy(), sg_p["row"].to_numpy()]).astype(np.int64))
        sg_pg = PackedGraphs.open(check_unsealed(DATA / "tmp/verifier_20261122/np500/table/packed"))
        sg_phys_f, sg_wo, sg_wi, sg_wv = extract_physchem_and_wl(sg_pg, sg_rows_needed, wl_dim=WL_DIM)
        sg_row_to_u = {int(r): i for i, r in enumerate(sg_rows_needed)}
        sg_params = {
            mname: predict_molecules_batched(model, sg_pg, sg_rows_needed, sg_phys_f, sg_wo, sg_wi, sg_wv, device, batch_size=2048, amp_dtype=torch.float32)
            for mname, (model, _) in models.items()
        }
        sg_r_uidx = np.array([sg_row_to_u[int(r)] for r in sg_r["row"].to_numpy()], dtype=np.int64)
        sg_p_uidx = np.array([sg_row_to_u[int(r)] for r in sg_p["row"].to_numpy()], dtype=np.int64)

        print("[5/6] Evaluating SwapGuard, Standalone AUC/MRR@25, & Live v11/v12 Paired Bootstrap Lifts...", flush=True)
        report: dict = {"swapguard": {"baseline_phys": sg_base_res}, "standalone": {}, "v11_fusion": {}, "v12_fusion": {}, "miss_diagnosis": {}}

        # SwapGuard standalone & fused with PurePhysicsModel
        for mname, (_, ckpt) in models.items():
            sc_sg_r = _score_df_channels(sg_r, np_obs, sg_r_uidx, sg_params[mname], ckpt, group_by_formula=True)
            sc_sg_p = _score_df_channels(sg_p, sg_perm_obs, sg_p_uidx, sg_params[mname], ckpt, group_by_formula=True)
            report["swapguard"][mname] = {}
            for ch in ("ll_bpi_only", "ll_prec_surv", "ll_pres_minor", "ll_pres_obs", "ll_bpi_prec", "ll_bpi_pres_minor", "ll_zpol_diff", "ll_formate"):
                st_res = _eval_swapguard_vec(sg_r, sg_p, sc_sg_r[ch], sc_sg_p[ch])
                # Also fused onto v11/v12 PurePhysics (alpha = 0.05 on within-formula z-score)
                _, zr = _compute_margin_z_and_z_ion(sg_r, sg_phys_r, sc_sg_r[ch], by_formula=True)
                _, zp = _compute_margin_z_and_z_ion(sg_p, sg_phys_p, sc_sg_p[ch], by_formula=True)
                fu_res = _eval_swapguard_vec(sg_r, sg_p, sg_phys_r + 0.05 * zr, sg_phys_p + 0.05 * zp)
                report["swapguard"][mname][ch] = {"standalone": st_res, "fused_0p05": fu_res}

        # Score W1, H1, NP500 kept slates for both models (both within-formula AND cross-formula!)
        panel_obs = {"w1": w1_obs, "h1": h1_obs, "np500": np_obs}
        panel_meta = {"w1": w1_meta, "h1": h1_meta, "np500": np_meta}
        scores_wf: dict[str, dict[str, dict[str, np.ndarray]]] = {p: {} for p in ("w1", "h1", "np500")}
        scores_cf: dict[str, dict[str, dict[str, np.ndarray]]] = {p: {} for p in ("w1", "h1", "np500")}
        panel_uidx: dict[str, np.ndarray] = {}

        for pname in ("w1", "h1", "np500"):
            kdf = panel_info[pname]["keep"]
            uidx = np.array([smi_to_u.get(s, -1) if s else -1 for s in kdf["smiles"].to_list()], dtype=np.int64)
            panel_uidx[pname] = uidx
            for mname, (_, ckpt) in models.items():
                scores_wf[pname][mname] = _score_df_channels(kdf, panel_obs[pname], uidx, params_by_m[mname], ckpt, group_by_formula=True)
                scores_cf[pname][mname] = _score_df_channels(kdf, panel_obs[pname], uidx, params_by_m[mname], ckpt, group_by_formula=False)

        # Build panel strata masks aligned to owners
        w1_own = panel_info["w1"]["owners"]
        w1_qids = w1_own["qid"].to_numpy()
        w1_fam = w1_own["family"].to_numpy()
        w1_strata = {
            "all": np.ones(len(w1_qids), dtype=bool),
            "envnp": (w1_own["pool"] == "np").to_numpy(),
            "c2": (w1_own["cls"] == "C2").to_numpy(),
            "c3": (w1_own["cls"] == "C3").to_numpy(),
            "disjoint": w1_own["is_disjoint"].to_numpy().astype(bool),
            "dual_pol": np.array([w1_meta[int(q)]["dual_pol"] for q in w1_qids], dtype=bool),
            "envnp_dual_pol": np.array([(p == "np") and w1_meta[int(q)]["dual_pol"] for q, p in zip(w1_qids, w1_own["pool"].to_list(), strict=True)], dtype=bool),
            "formate": np.array([w1_meta[int(q)]["has_formate"] for q in w1_qids], dtype=bool),
            "multi_ce": np.array([w1_meta[int(q)]["multi_ce_bpi"] for q in w1_qids], dtype=bool),
            "minor_adduct": np.array([w1_meta[int(q)]["minor_adduct"] for q in w1_qids], dtype=bool),
        }
        h1_own = panel_info["h1"]["owners"]
        h1_qids = h1_own["qid"].to_numpy()
        h1_fam = h1_own["family"].to_numpy()
        h1_strata = {
            "all": np.ones(len(h1_qids), dtype=bool),
            "minor_adduct": np.array([h1_meta[int(q)]["minor_adduct"] for q in h1_qids], dtype=bool),
            "formate": np.array([h1_meta[int(q)]["has_formate"] for q in h1_qids], dtype=bool),
            "has_neg": np.array([h1_meta[int(q)]["has_neg"] for q in h1_qids], dtype=bool),
        }
        np_own = panel_info["np500"]["owners"]
        np_qids = np_own["qid"].to_numpy()
        np_fam = np_own["family"].to_numpy()
        np_strata = {
            "all": np.ones(len(np_qids), dtype=bool),
            "has_neg": np.array([np_meta[int(q)]["has_neg"] for q in np_qids], dtype=bool),
            "has_na": np.array([np_meta[int(q)]["has_na"] for q in np_qids], dtype=bool),
            "dual_pol": np.array([np_meta[int(q)]["dual_pol"] for q in np_qids], dtype=bool),
            "multi_ce": np.array([np_meta[int(q)]["multi_ce_bpi"] for q in np_qids], dtype=bool),
            "minor_adduct": np.array([np_meta[int(q)]["minor_adduct"] for q in np_qids], dtype=bool),
        }
        all_strata = {"w1": (w1_qids, w1_fam, w1_strata), "h1": (h1_qids, h1_fam, h1_strata), "np500": (np_qids, np_fam, np_strata)}

        # Standalone within-formula & cross-formula AUC / MRR@25
        for pname in ("w1", "h1", "np500"):
            kdf = panel_info[pname]["keep"]
            ist = kdf["is_true"].to_numpy()
            qids_p, _, st_map = all_strata[pname]
            report["standalone"][pname] = {}
            for mname in ("v1", "v3"):
                report["standalone"][pname][mname] = {}
                for ch in ("ll_bpi_only", "ll_prec_surv", "ll_pres_minor", "ll_bpi_prec", "ll_bpi_pres_minor", "ll_zpol_diff", "ll_formate"):
                    ch_res = {}
                    for sname, smask in st_map.items():
                        sub_q = set(qids_p[smask].tolist())
                        rm = kdf["qid"].is_in(list(sub_q)).to_numpy()
                        wf_m = _within_group_auc_mrr(kdf.filter(pl.Series(rm)), ist[rm], scores_wf[pname][mname][ch][rm], qids_p[smask], by_formula=True)
                        cf_m = _within_group_auc_mrr(kdf.filter(pl.Series(rm)), ist[rm], scores_cf[pname][mname][ch][rm], qids_p[smask], by_formula=False)
                        if wf_m["n_active"] >= 10 or sname == "all":
                            ch_res[sname] = {"wf": wf_m, "cf_auc": cf_m["auc"], "cf_n": cf_m["n_active"]}
                    report["standalone"][pname][mname][ch] = ch_res

        # Paired MRR@25 lifts on v11-Unify and v12-Unify (strict 5-fold W1 OOF weight selection + zero-shot H1/NP500)
        w1_folds = make_family_folds(w1_fam, n_folds=5, seed=20261129)
        alphas = (0.0, 0.01, 0.02, 0.04, 0.06, 0.10, 0.15, 0.25)

        for target_ver in ("v11", "v12"):
            sc_col = f"{target_ver}_score"
            # Verify fast_panel_rr parity against exact issued RR
            base_rrs = {}
            for pname in ("w1", "h1", "np500"):
                kdf = panel_info[pname]["keep"]
                base_rrs[pname] = _fast_panel_rr(kdf, kdf[sc_col].to_numpy(), panel_info[pname]["owners"], kdf["is_true"].to_numpy())
                exact_mean = float(panel_info[pname][f"rr{target_ver[1:]}_exact"].mean())
                print(f"  [{target_ver}] {pname} fast_rr={base_rrs[pname].mean():.5f} vs exact={exact_mean:.5f} (diff={base_rrs[pname].mean()-exact_mean:+.5f})", flush=True)

            out_v = {}
            configs_to_test = [
                ("v1", "ll_bpi_only", True, 0.0),
                ("v1", "ll_bpi_only", True, 1.0),
                ("v1", "ll_bpi_prec", True, 0.0),
                ("v1", "ll_bpi_prec", True, 1.0),
                ("v1", "ll_pres_minor", True, 0.0),
                ("v1", "ll_pres_minor", True, 1.0),
                ("v1", "ll_bpi_pres_minor", True, 0.0),
                ("v1", "ll_bpi_pres_minor", True, 1.0),
                ("v1", "ll_bpi_pres_minor", True, 2.0),
                ("v1", "ll_bpi_pres_minor", False, 1.0),  # cross-formula!
                ("v1", "ll_pres_minor", False, 1.0),      # cross-formula!
                ("v3", "ll_bpi_pres_minor", True, 1.0),
                ("v3", "ll_pres_minor", True, 1.0),
                ("v3", "ll_bpi_pres_minor", False, 1.0),
            ]
            for mname, ch, by_f, mg in configs_to_test:
                tag = f"{mname}_{ch}_{'wf' if by_f else 'cf'}_mg{mg:.0f}"
                src = scores_wf if by_f else scores_cf
                # Precompute gated delta vector on W1, H1, NP500
                delta_vec = {}
                for pname in ("w1", "h1", "np500"):
                    kdf = panel_info[pname]["keep"]
                    b = kdf[sc_col].to_numpy()
                    mz, zi = _compute_margin_z_and_z_ion(kdf, b, src[pname][mname][ch], by_formula=by_f)
                    gate = np.exp(-mg * mz) if mg > 0.0 else 1.0
                    delta_vec[pname] = gate * zi

                # 5-fold W1 OOF alpha selection
                w1_kdf = panel_info["w1"]["keep"]
                w1_b = w1_kdf[sc_col].to_numpy()
                w1_ist = w1_kdf["is_true"].to_numpy()
                grid_w1 = {a: _fast_panel_rr(w1_kdf, w1_b + a * delta_vec["w1"], w1_own, w1_ist) for a in alphas}
                oof_w1 = np.zeros_like(base_rrs["w1"])
                fold_as = []
                for f in range(5):
                    tr = w1_folds != f
                    va = w1_folds == f
                    best_a = max(alphas, key=lambda a: float(grid_w1[a][tr].mean()))
                    fold_as.append(best_a)
                    oof_w1[va] = grid_w1[best_a][va]
                full_a = max(alphas, key=lambda a: float(grid_w1[a].mean()))
                # Also test fixed canonical light weight a=0.04 so we see zero-shot H1/NP500 even if W1 OOF picks 0.0!
                eval_a = full_a if full_a > 0.0 else 0.04

                entry = {
                    "oof_fold_alphas": fold_as,
                    "w1_full_alpha": full_a,
                    "eval_alpha_used": eval_a,
                    "w1_oof": {},
                    "w1_fixed_0p04": {},
                    "h1_zeroshot": {},
                    "np500_zeroshot": {},
                }
                for sname, smask in w1_strata.items():
                    entry["w1_oof"][sname] = paired_family_bootstrap(base_rrs["w1"][smask], oof_w1[smask], w1_fam[smask], draws=5000, seed=0)
                    entry["w1_fixed_0p04"][sname] = paired_family_bootstrap(base_rrs["w1"][smask], grid_w1[0.04][smask], w1_fam[smask], draws=5000, seed=0)

                for pname, st_map, fam_p in (("h1", h1_strata, h1_fam), ("np500", np_strata, np_fam)):
                    kdf = panel_info[pname]["keep"]
                    rr_new = _fast_panel_rr(kdf, kdf[sc_col].to_numpy() + eval_a * delta_vec[pname], panel_info[pname]["owners"], kdf["is_true"].to_numpy())
                    for sname, smask in st_map.items():
                        entry[f"{pname}_zeroshot"][sname] = paired_family_bootstrap(base_rrs[pname][smask], rr_new[smask], fam_p[smask], draws=5000, seed=0)
                out_v[tag] = entry
            report[f"{target_ver}_fusion"] = out_v

        print("[6/6] Running Top-8 miss functional-group & win-rate diagnosis...", flush=True)
        for pname in ("w1", "h1", "np500"):
            kdf = panel_info[pname]["keep"]
            report["miss_diagnosis"][pname] = {
                "v11": _miss_diagnosis(
                    pname, kdf, kdf["v11_score"].to_numpy(), kdf["is_true"].to_numpy(),
                    panel_uidx[pname], physchem_all, scores_wf[pname]["v1"], scores_wf[pname]["v3"],
                    panel_meta[pname], panel_info[pname]["owners"],
                ),
                "v12": _miss_diagnosis(
                    pname, kdf, kdf["v12_score"].to_numpy(), kdf["is_true"].to_numpy(),
                    panel_uidx[pname], physchem_all, scores_wf[pname]["v1"], scores_wf[pname]["v3"],
                    panel_meta[pname], panel_info[pname]["owners"],
                ),
            }

    report["usage"] = {
        "wall_s": round(time.monotonic() - t_all, 1),
        "scope": scope.summary() if hasattr(scope, "summary") else str(scope),
    }
    out_path = args.out_dir / "part1_ionize_audit.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Part 1 audit report -> {out_path} ({report['usage']['wall_s']}s)", flush=True)

    # Print crisp executive summary
    print("\n=== SWAPGUARD (v1) ===")
    for ch, r in report["swapguard"]["v1"].items():
        s, f = r["standalone"], r["fused_0p05"]
        print(f"  {ch:18s}: standalone R={s['right_mrr']:.5f} P={s['perm_mrr']:.5f} rho={s['median_rho']:.4f} {'PASS' if s['gate_pass'] else 'FAIL'} | fused R={f['right_mrr']:.5f} P={f['perm_mrr']:.5f} rho={f['median_rho']:.4f} {'PASS' if f['gate_pass'] else 'FAIL'}")

    print("\n=== STANDALONE WITHIN-FORMULA & CROSS-FORMULA AUC (v1 vs v3, ll_bpi_pres_minor) ===")
    for pname in ("w1", "h1", "np500"):
        for sname, d1 in report["standalone"][pname]["v1"]["ll_bpi_pres_minor"].items():
            d3 = report["standalone"][pname]["v3"]["ll_bpi_pres_minor"].get(sname, {})
            w1a, c1a = d1["wf"]["auc"], d1["cf_auc"]
            w3a = d3.get("wf", {}).get("auc", float("nan"))
            c3a = d3.get("cf_auc", float("nan"))
            print(f"  {pname:5s} {sname:15s} (n={d1['wf']['n_active']:4d}): v1 WF_AUC={w1a:.4f} CF_AUC={c1a:.4f} | v3 WF_AUC={w3a:.4f} CF_AUC={c3a:.4f}")

    for ver in ("v11", "v12"):
        print(f"\n=== {ver.upper()} PAIRED BOOTSTRAP LIFTS (W1 OOF / Fixed 0.04 / H1 / NP500) ===")
        for tag, e in report[f"{ver}_fusion"].items():
            w1a = e["w1_oof"]["all"]
            w1e = e["w1_oof"]["envnp"]
            w1dp = e["w1_oof"]["dual_pol"]
            w1fm = e["w1_oof"]["formate"]
            h1a = e["h1_zeroshot"]["all"]
            npa = e["np500_zeroshot"]["all"]
            npn = e["np500_zeroshot"]["has_neg"]
            print(
                f"  {tag:28s} a={e['w1_full_alpha']:.2f}({e['eval_alpha_used']:.2f}) | "
                f"W1={w1a['delta']:+.5f}[{w1a['ci95'][0]:+.5f},{w1a['ci95'][1]:+.5f}] "
                f"EnvNP={w1e['delta']:+.5f} DP={w1dp['delta']:+.5f} Form={w1fm['delta']:+.5f} | "
                f"H1={h1a['delta']:+.5f}[{h1a['ci95'][0]:+.5f},{h1a['ci95'][1]:+.5f}] | "
                f"NP={npa['delta']:+.5f} NPneg={npn['delta']:+.5f}"
            )


if __name__ == "__main__":
    main()
