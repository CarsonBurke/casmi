"""Single-job V4-clean training + in-process W1/NP500/SwapGuard eval for C1NeuralMatcher.

Strict compliance:
  - ZERO NIST, ZERO third-party weights, ZERO pc_sids, NEVER touches sealed H2.
  - Training strictly uses V4-clean `guard-v2/fit-scans.npy` excluding ALL blocked keys
    (`outer`, `synthetic`, `omni_veto`, `s2`, `selection`, `W1`, `H1`, `NP500`) and
    `held-owners.npy`, enforcing `components[q] != components[r]`.
  - Validation & threshold calibration strictly use V4-clean `selection-scans.npy`
    (disjoint from fit and all eval panels).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numba
import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from casmi import usage
from casmi.compile_cache import grant
from casmi.isoformer.c1_matcher import (
    C1MatcherConfig,
    C1NeuralMatcher,
    DEFAULT_M_MAX,
    ZERO_MATCH_FLOOR,
    build_adduct_carrier_table,
    extract_scan_pair_features,
    scalar_ce_from_store,
    score_candidate_pairs_neural,
)
from casmi.spectra import LIB_ALIASES, SpectrumStore
from scripts.iso_rag import c1_census as census
from scripts.iso_rag.reference_guard import copy_components
from scripts.w1_autopsy.inputs import load as load_w1_pack
from scripts.w1_autopsy.report import rank as rank_w1

ROOT = Path(__file__).resolve().parents[2]
MAIN_ROOT = ROOT if (ROOT / "data/library/spectra_store").exists() else ROOT.parents[1]
DATA = MAIN_ROOT / "data"
RUNS = MAIN_ROOT / "runs"


def _load_v4_guard_and_components(store: SpectrumStore) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, set[str]]:
    """Load library metadata with corrected metric keys, copy components, fit/selection scans, and blocked keys."""
    meta = store.meta.with_row_index("spec_row")
    atlas = pl.read_parquet(DATA / census.ATLAS, columns=["mol_id", "metric_key"])
    meta = meta.join(atlas, on="mol_id", how="left").rename({"metric_key": "key"})

    guard_dir = DATA / census.GUARD
    guard = json.loads((guard_dir / "manifest.json").read_text())
    fit_scans = np.load(guard_dir / "fit-scans.npy")
    sel_scans = np.load(guard_dir / "selection-scans.npy")
    held_owners = np.load(guard_dir / "held-owners.npy")

    outer_keys = pl.read_parquet(guard_dir / "outer-keys.parquet")["metric_key"]
    synth_keys = pl.read_parquet(guard_dir / "synthetic-excluded-keys.parquet")["metric_key"]
    omni_veto = pl.read_parquet(DATA / census.OMNI_FIT / "blocked-keys.parquet")["metric_key"]
    s2_owners = pl.read_parquet(DATA / "e2s/ksel/s2.parquet", columns=["mol_id"])["mol_id"].unique()
    s2_keys = atlas.filter(pl.col("mol_id").cast(pl.Int64).is_in(s2_owners.implode()))["metric_key"]
    sel_owners = meta["mol_id"].gather(sel_scans).unique()
    sel_keys = atlas.filter(pl.col("mol_id").is_in(sel_owners.implode()))["metric_key"]
    w1_keys = pl.read_parquet(DATA / census.W1, columns=["key"])["key"]
    h1_schema = pl.read_parquet_schema(DATA / census.H1)
    h1_keys = pl.read_parquet(DATA / census.H1, columns=["key"])["key"] if "key" in h1_schema else pl.Series([], dtype=pl.String)
    np5_keys = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet", columns=["truth_key"])["truth_key"]

    eval_blocked = set(pl.concat([outer_keys, synth_keys, w1_keys, h1_keys, np5_keys]).drop_nulls().unique().to_list())
    fit_blocked = eval_blocked | set(pl.concat([omni_veto, s2_keys, sel_keys]).drop_nulls().unique().to_list())

    # Copy components: exact mirror map + enveda/np processed witnesses + contained copy witnesses
    analog = census.read(DATA / census.ANALOG)["guard"]
    exact, proc_w, _ = census.source_snapshots(DATA, meta, analog["mirrors"])
    cont_path = DATA / "tmp/iso_rag_20261124/c1-w1-cross-adduct/contained-copy-witnesses.parquet"
    if cont_path.exists():
        cw = pl.read_parquet(cont_path, columns=["query_row", "reference_row"]).to_numpy()
        if len(cw):
            proc_w = np.concatenate([proc_w, cw], axis=0)
    components = copy_components(exact, proc_w)
    return meta, components, fit_scans, sel_scans, held_owners, (fit_blocked, eval_blocked)


def _sample_bags_from_pool(
    pool_df: pl.DataFrame,
    store: SpectrumStore,
    components: np.ndarray,
    *,
    n_pos: int,
    n_hard_neg: int,
    n_sg_neg: int,
    m_max: int,
    seed: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    """Sample multi-scan `(q_rows, r_rows)` bags: positives, hard isobaric negatives, and SwapGuard negatives.

    Returns
    -------
    bags: list of `(qa, rb)` 1D int64 arrays (each len <= m_max)
    labels: (N,) float32 in {0.0, 1.0}
    kinds: (N,) int8 (1=pos_xlib, 2=pos_xce, 0=hard_neg, -1=sg_neg)
    """
    rng = np.random.default_rng(seed)
    car_tbl, pol_tbl = build_adduct_carrier_table(store.adducts.names)

    spec_rows = pool_df["spec_row"].to_numpy().astype(np.int64)
    keys = pool_df["key"].to_numpy()
    libs = pool_df["lib_canon"].to_numpy()
    adducts = store.adduct_id[spec_rows]
    precs = store.precursor_mz[spec_rows]
    ces = scalar_ce_from_store(store)[spec_rows]

    valid_ad = (adducts >= 0) & (adducts < len(car_tbl))
    carrier = np.where(valid_ad, car_tbl[np.maximum(adducts, 0)], np.nan)
    pol = np.where(valid_ad, pol_tbl[np.maximum(adducts, 0)], 0)
    neutral = precs - carrier
    ok = np.isfinite(neutral) & (pol != 0) & (neutral > 50.0)

    spec_rows = spec_rows[ok]
    keys = keys[ok]
    libs = libs[ok]
    adducts = adducts[ok]
    ces = ces[ok]
    pol = pol[ok]
    neutral = neutral[ok]
    comps = components[spec_rows]

    # Group indices by (key, pol)
    order = np.lexsort((libs, pol, keys))
    spec_rows = spec_rows[order]
    keys = keys[order]
    libs = libs[order]
    adducts = adducts[order]
    ces = ces[order]
    pol = pol[order]
    neutral = neutral[order]
    comps = comps[order]

    # Build contiguous key-pol groups
    n_tot = len(spec_rows)
    change = np.ones(n_tot, dtype=bool)
    change[1:] = (keys[1:] != keys[:-1]) | (pol[1:] != pol[:-1])
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], n_tot)

    xlib_groups: list[tuple[int, int]] = []
    multi_groups: list[tuple[int, int]] = []
    all_groups: list[tuple[int, int]] = []
    group_neutral = np.empty(len(starts), dtype=np.float64)
    group_pol = np.empty(len(starts), dtype=np.int8)
    group_key = np.empty(len(starts), dtype=object)

    for gi, (s, e) in enumerate(zip(starts, ends, strict=True)):
        all_groups.append((int(s), int(e)))
        group_neutral[gi] = float(np.median(neutral[s:e]))
        group_pol[gi] = int(pol[s])
        group_key[gi] = keys[s]
        if e - s >= 2:
            multi_groups.append((int(s), int(e)))
            if np.any(libs[s:e] != libs[s]):
                xlib_groups.append((int(s), int(e)))

    raw_bags: list[tuple[np.ndarray, np.ndarray]] = []
    raw_labels: list[float] = []
    raw_kinds: list[int] = []

    def _cap_pairs(q_r: np.ndarray, r_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Cartesian product capped at m_max (random subsample if larger; pre-rank happens later for hard negs)
        qa = np.repeat(q_r, len(r_r))
        rb = np.tile(r_r, len(q_r))
        if len(qa) > m_max:
            sel = rng.choice(len(qa), size=m_max, replace=False)
            qa, rb = qa[sel], rb[sel]
        return qa.astype(np.int64), rb.astype(np.int64)

    # 1. Positives: 70% cross-library, 30% cross-adduct/CE
    n_pos_xlib = int(0.70 * n_pos)
    n_pos_xce = n_pos - n_pos_xlib

    # Cross-library positives
    if xlib_groups:
        g_idx = rng.integers(0, len(xlib_groups), size=n_pos_xlib * 2)
        got = 0
        for gi in g_idx:
            if got >= n_pos_xlib:
                break
            s, e = xlib_groups[int(gi)]
            ulibs = np.unique(libs[s:e])
            if len(ulibs) < 2:
                continue
            qlib = ulibs[int(rng.integers(0, len(ulibs)))]
            q_loc = np.flatnonzero(libs[s:e] == qlib) + s
            r_loc = np.flatnonzero(libs[s:e] != qlib) + s
            sq = int(rng.integers(1, min(3, len(q_loc)) + 1))
            q_pick = rng.choice(q_loc, size=sq, replace=False)
            q_comps = set(comps[q_pick].tolist())
            r_ok = [idx for idx in r_loc if int(comps[idx]) not in q_comps]
            if not r_ok:
                continue
            sr = int(rng.integers(1, min(6, len(r_ok)) + 1))
            r_pick = rng.choice(np.asarray(r_ok, dtype=np.int64), size=sr, replace=False)
            qa, rb = _cap_pairs(spec_rows[q_pick], spec_rows[r_pick])
            raw_bags.append((qa, rb))
            raw_labels.append(1.0)
            raw_kinds.append(1)
            got += 1

    # Cross-adduct / cross-CE positives
    if multi_groups:
        g_idx = rng.integers(0, len(multi_groups), size=n_pos_xce * 3)
        got = 0
        for gi in g_idx:
            if got >= n_pos_xce:
                break
            s, e = multi_groups[int(gi)]
            idxs = np.arange(s, e)
            q_pick = rng.choice(idxs, size=int(rng.integers(1, min(3, len(idxs)) + 1)), replace=False)
            q_comps = set(comps[q_pick].tolist())
            q_ads = set(adducts[q_pick].tolist())
            q_ce = float(np.nanmedian(ces[q_pick])) if np.any(np.isfinite(ces[q_pick])) else np.nan
            r_ok = []
            for idx in idxs:
                if int(comps[idx]) in q_comps:
                    continue
                if (int(adducts[idx]) not in q_ads) or (
                    np.isfinite(q_ce) and np.isfinite(ces[idx]) and abs(float(ces[idx]) - q_ce) >= 10.0
                ):
                    r_ok.append(int(idx))
            if not r_ok:
                # Fallback: any independent scan of same molecule
                r_ok = [int(idx) for idx in idxs if int(comps[idx]) not in q_comps]
            if not r_ok:
                continue
            sr = int(rng.integers(1, min(5, len(r_ok)) + 1))
            r_pick = rng.choice(np.asarray(r_ok, dtype=np.int64), size=sr, replace=False)
            qa, rb = _cap_pairs(spec_rows[q_pick], spec_rows[r_pick])
            raw_bags.append((qa, rb))
            raw_labels.append(1.0)
            raw_kinds.append(2)
            got += 1

    # 2. Hard isobaric negatives (|neutral_q - neutral_r| <= 0.02 Da, key_q != key_r, same pol)
    # Sort groups by (pol, neutral) for fast 20-mDa window sampling
    cand_hard: list[tuple[np.ndarray, np.ndarray]] = []
    n_cand_hard = int(n_hard_neg * 2.2)
    for pval in (1, -1):
        g_sub = np.flatnonzero(group_pol == pval)
        if len(g_sub) < 2:
            continue
        ord_m = g_sub[np.argsort(group_neutral[g_sub])]
        nm_sorted = group_neutral[ord_m]
        # Precompute 20-mDa window [lo, hi) for each group
        lo = np.searchsorted(nm_sorted, nm_sorted - 0.02, side="left")
        hi = np.searchsorted(nm_sorted, nm_sorted + 0.02, side="right")
        has_nbr = np.flatnonzero((hi - lo) >= 2)
        if len(has_nbr) == 0:
            continue
        target_p = int(n_cand_hard * (len(g_sub) / max(1, len(all_groups)))) + 100
        picks = rng.choice(has_nbr, size=target_p, replace=True)
        for pos in picks:
            g1 = int(ord_m[pos])
            j = int(rng.integers(lo[pos], hi[pos]))
            if j == pos:
                j = lo[pos] + ((j - lo[pos] + 1) % (hi[pos] - lo[pos]))
            g2 = int(ord_m[j])
            if group_key[g1] == group_key[g2]:
                continue
            s1, e1 = all_groups[g1]
            s2, e2 = all_groups[g2]
            q_pick = rng.choice(np.arange(s1, e1), size=int(rng.integers(1, min(3, e1 - s1) + 1)), replace=False)
            r_pick = rng.choice(np.arange(s2, e2), size=int(rng.integers(1, min(6, e2 - s2) + 1)), replace=False)
            cand_hard.append(_cap_pairs(spec_rows[q_pick], spec_rows[r_pick]))

    # Hard-negative mining: check matched peak counts in Numba, keep 70% with >=2 matched peaks + 30% general
    if cand_hard:
        h_qa = np.concatenate([b[0] for b in cand_hard])
        h_rb = np.concatenate([b[1] for b in cand_hard])
        h_off = np.zeros(len(cand_hard) + 1, dtype=np.int64)
        for i, b in enumerate(cand_hard):
            h_off[i + 1] = h_off[i] + len(b[0])
        _, _, _, h_nm = extract_scan_pair_features(h_qa, h_rb, store, store, t_max=1)
        bag_max_nm = np.array([int(h_nm[h_off[i] : h_off[i + 1]].max()) for i in range(len(cand_hard))])
        hard_idx = np.flatnonzero(bag_max_nm >= 2)
        easy_idx = np.flatnonzero(bag_max_nm < 2)
        n_take_hard = min(len(hard_idx), int(0.75 * n_hard_neg))
        n_take_easy = min(len(easy_idx), n_hard_neg - n_take_hard)
        chosen_h = np.concatenate([
            rng.choice(hard_idx, size=n_take_hard, replace=False) if n_take_hard else np.empty(0, np.int64),
            rng.choice(easy_idx, size=n_take_easy, replace=False) if n_take_easy else np.empty(0, np.int64),
        ])
        for idx in chosen_h:
            raw_bags.append(cand_hard[int(idx)])
            raw_labels.append(0.0)
            raw_kinds.append(0)

    # 3. SwapGuard permuted-spectrum negatives (unrelated random pairs)
    n_g = len(all_groups)
    g1s = rng.integers(0, n_g, size=n_sg_neg)
    g2s = rng.integers(0, n_g, size=n_sg_neg)
    for g1, g2 in zip(g1s, g2s, strict=True):
        if group_key[int(g1)] == group_key[int(g2)]:
            g2 = (int(g2) + 1) % n_g
        s1, e1 = all_groups[int(g1)]
        s2, e2 = all_groups[int(g2)]
        q_pick = rng.choice(np.arange(s1, e1), size=int(rng.integers(1, min(3, e1 - s1) + 1)), replace=False)
        r_pick = rng.choice(np.arange(s2, e2), size=int(rng.integers(1, min(6, e2 - s2) + 1)), replace=False)
        raw_bags.append(_cap_pairs(spec_rows[q_pick], spec_rows[r_pick]))
        raw_labels.append(0.0)
        raw_kinds.append(-1)

    return raw_bags, np.asarray(raw_labels, dtype=np.float32), np.asarray(raw_kinds, dtype=np.int8)


class _PackedBagDataset:
    """Compact RAM-resident bag dataset storing unique scan-pair features in float16."""

    def __init__(
        self,
        bags: list[tuple[np.ndarray, np.ndarray]],
        labels: np.ndarray,
        kinds: np.ndarray,
        store: SpectrumStore,
        t_max: int,
    ) -> None:
        self.labels = labels
        self.kinds = kinds
        self.n_bags = len(bags)
        all_qa = np.concatenate([b[0] for b in bags])
        all_rb = np.concatenate([b[1] for b in bags])
        self.bag_off = np.zeros(self.n_bags + 1, dtype=np.int64)
        for i, b in enumerate(bags):
            self.bag_off[i + 1] = self.bag_off[i] + len(b[0])

        # Deduplicate scan pairs before Numba extraction
        pair_df = pl.DataFrame({"q": all_qa, "r": all_rb})
        uniq = pair_df.unique().sort("q", "r").with_row_index("_pid")
        self.bag_pids = pair_df.join(uniq, on=["q", "r"], how="left", validate="m:1")["_pid"].to_numpy().astype(np.int32)
        u_qa = uniq["q"].to_numpy().astype(np.int64)
        u_rb = uniq["r"].to_numpy().astype(np.int64)

        pf, pm, pc, nm = extract_scan_pair_features(u_qa, u_rb, store, store, t_max=t_max)
        self.peak_feats = pf.astype(np.float16)
        self.peak_mask = pm
        self.pair_ctx = pc.astype(np.float16)
        self.n_matched = nm

    def get_batch(self, idxs: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
        bs = len(idxs)
        lens = self.bag_off[idxs + 1] - self.bag_off[idxs]
        m_cur = int(lens.max())
        t_max = self.peak_feats.shape[1]
        fp = self.peak_feats.shape[2]
        fc = self.pair_ctx.shape[1]

        pf_b = np.zeros((bs, m_cur, t_max, fp), dtype=np.float16)
        pm_b = np.zeros((bs, m_cur, t_max), dtype=np.bool_)
        pc_b = np.zeros((bs, m_cur, fc), dtype=np.float16)
        msk_b = np.zeros((bs, m_cur), dtype=np.bool_)
        has_pk = np.zeros(bs, dtype=np.bool_)

        for i, bi in enumerate(idxs):
            s = self.bag_off[bi]
            e = self.bag_off[bi + 1]
            k = e - s
            pids = self.bag_pids[s:e]
            pf_b[i, :k] = self.peak_feats[pids]
            pm_b[i, :k] = self.peak_mask[pids]
            pc_b[i, :k] = self.pair_ctx[pids]
            msk_b[i, :k] = True
            has_pk[i] = bool(self.n_matched[pids].max() > 0)

        return (
            torch.from_numpy(pf_b).to(device, dtype=torch.float32, non_blocking=True),
            torch.from_numpy(pm_b).to(device, non_blocking=True),
            torch.from_numpy(pc_b).to(device, dtype=torch.float32, non_blocking=True),
            torch.from_numpy(msk_b).to(device, non_blocking=True),
            torch.from_numpy(has_pk).to(device, non_blocking=True),
            torch.from_numpy(self.labels[idxs]).to(device, non_blocking=True),
        )


@torch.no_grad()
def _eval_val_dataset(model: C1NeuralMatcher, ds: _PackedBagDataset, device: torch.device, batch_size: int = 512) -> dict:
    model.eval()
    logits = np.empty(ds.n_bags, dtype=np.float32)
    amp = device.type == "cuda"
    for i0 in range(0, ds.n_bags, batch_size):
        idxs = np.arange(i0, min(i0 + batch_size, ds.n_bags))
        pf, pm, pc, msk, hpk, _ = ds.get_batch(idxs, device)
        with torch.amp.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
            bl, _ = model(pf, pm, pc, msk, has_any_peak_match=hpk)
        logits[i0 : i0 + len(idxs)] = bl.float().cpu().numpy()

    y = ds.labels
    auroc = float(roc_auc_score(y, logits))
    ap = float(average_precision_score(y, logits))

    pos_l = logits[y > 0.5]
    hard_l = logits[ds.kinds == 0]
    sg_l = logits[ds.kinds == -1]

    # Calibrate threshold tau for <= 0.1% SwapGuard FP and <= 0.5% hard-neg FP
    tau_sg01 = float(np.quantile(sg_l, 0.999)) if len(sg_l) else 0.0
    tau_hard05 = float(np.quantile(hard_l, 0.995)) if len(hard_l) else 0.0
    tau_hard10 = float(np.quantile(hard_l, 0.990)) if len(hard_l) else 0.0
    tau_cal = max(0.0, tau_sg01, tau_hard05)

    return {
        "auroc": round(auroc, 5),
        "ap": round(ap, 5),
        "tpr_at_0": round(float((pos_l > 0.0).mean()), 4),
        "hard_fp_at_0": round(float((hard_l > 0.0).mean()), 4),
        "sg_fp_at_0": round(float((sg_l > 0.0).mean()), 5),
        "tau_cal": round(tau_cal, 3),
        "tpr_at_cal": round(float((pos_l > tau_cal).mean()), 4),
        "hard_fp_at_cal": round(float((hard_l > tau_cal).mean()), 4),
        "sg_fp_at_cal": round(float((sg_l > tau_cal).mean()), 5),
        "tau_hard10": round(max(0.0, tau_sg01, tau_hard10), 3),
        "tpr_at_hard10": round(float((pos_l > max(0.0, tau_sg01, tau_hard10)).mean()), 4),
    }


def _eval_w1_fusion(
    pack,
    base_df: pl.DataFrame,
    base_col: str,
    c1_ik_df: pl.DataFrame,
    truth_in_ca_bags: set[int],
    *,
    prob_thresh: float,
    weight: float,
    min_peaks: int = 2,
) -> dict:
    """Evaluate additive zero-unmatched fusion `base + weight * relu(c1_prob - prob_thresh)` on W1.

    `c1_ik_df` must carry `ik14` joined via `(bag_id, row)` from `lists_s3.parquet` (since corrected
    metric `key` differs from raw `ik14` on 23,105/351,632 W1 candidates).
    """
    base_agg = base_df.group_by(["bag_id", "ik14"]).agg(pl.col(base_col).max().alias("_base"))
    c1_agg = (
        c1_ik_df.with_columns(
            pl.when((pl.col("c1_max_n_matched") >= min_peaks) & (pl.col("c1_prob") >= prob_thresh))
            .then((pl.col("c1_prob") - prob_thresh) * weight)
            .otherwise(0.0)
            .alias("_boost")
        )
        .group_by(["bag_id", "ik14"])
        .agg(pl.col("_boost").max().alias("_boost"))
    )
    df = (
        pack.rows.join(base_agg, on=["bag_id", "ik14"], how="left")
        .join(c1_agg, on=["bag_id", "ik14"], how="left")
        .with_columns(
            (pl.col("_base").fill_null(-10.0) + pl.col("_boost").fill_null(0.0)).alias("_sc")
        )
    )
    per = rank_w1(pack.queries, df, ("_sc",)).filter("guarded")

    def _m(sub: pl.DataFrame) -> dict:
        return {
            "n": sub.height,
            "mrr": round(float(sub["_sc"].mean()), 5),
            "top1": round(float((sub["_sc"] == 1.0).mean()), 5),
        }

    return {
        "strict_2736": _m(per),
        "C1_175": _m(per.filter(pl.col("cls") == "C1")),
        "C2_1420": _m(per.filter(pl.col("cls") == "C2")),
        "C3_1141": _m(per.filter(pl.col("cls") == "C3")),
        "truth_IN_ca": _m(per.filter(pl.col("bag_id").is_in(list(truth_in_ca_bags)))),
        "disjoint_exact0": _m(per.filter(~pl.col("any_candidate_exact"))),
        "disjoint_1713": _m(per.filter(~pl.col("any_candidate_identity_donor"))),
        "e180": _m(per.filter(pl.col("pool") == "e180")),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/c1_matcher_v1_20261201")
    ap.add_argument("--ckpt-dir", type=Path, default=RUNS / "c1_matcher/v1")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--n-pos", type=int, default=40000)
    ap.add_argument("--n-hard-neg", type=int, default=60000)
    ap.add_argument("--n-sg-neg", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    t0 = time.monotonic()
    n_threads = max(1, grant())
    numba.set_num_threads(n_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[c1_matcher] device={device} threads={n_threads}", flush=True)

    # 1. Load V4-clean pools
    store = SpectrumStore(DATA / census.LIBRARY)
    meta, components, fit_scans, sel_scans, held_owners, (fit_blocked, eval_blocked) = _load_v4_guard_and_components(store)

    fit_df = meta.filter(
        pl.col("spec_row").cast(pl.Int64).is_in(pl.Series(fit_scans, dtype=pl.Int64).implode())
        & pl.col("high_res")
        & (pl.col("key").str.len_bytes() == 14)
        & ~pl.col("key").is_in(pl.Series(list(fit_blocked), dtype=pl.String).implode())
        & ~pl.col("mol_id").is_in(pl.Series(held_owners).implode())
        & (pl.col("n_peaks") >= 2)
    ).with_columns(lib_canon=pl.col("lib").replace(LIB_ALIASES))

    val_df = meta.filter(
        pl.col("spec_row").cast(pl.Int64).is_in(pl.Series(sel_scans, dtype=pl.Int64).implode())
        & pl.col("high_res")
        & (pl.col("key").str.len_bytes() == 14)
        & ~pl.col("key").is_in(pl.Series(list(eval_blocked), dtype=pl.String).implode())
        & (pl.col("n_peaks") >= 2)
    ).with_columns(lib_canon=pl.col("lib").replace(LIB_ALIASES))

    # Strict V4 zero-leak assertions
    fit_keys = set(fit_df["key"].unique().to_list())
    val_keys = set(val_df["key"].unique().to_list())
    assert len(fit_keys & eval_blocked) == 0, "LEAK: fit overlaps eval_blocked!"
    assert len(val_keys & eval_blocked) == 0, "LEAK: val overlaps eval_blocked!"
    assert len(fit_keys & val_keys) == 0, "LEAK: fit overlaps val!"
    print(f"[v4-clean] fit: {fit_df.height} scans ({len(fit_keys)} keys) | val: {val_df.height} scans ({len(val_keys)} keys)", flush=True)

    # 2. Sample & extract train/val datasets
    t_data = time.monotonic()
    cfg = C1MatcherConfig(d_model=128, n_heads=4, n_layers=2, d_ff=256, dropout=0.10, t_max=32, m_max=12)
    tr_bags, tr_y, tr_k = _sample_bags_from_pool(
        fit_df, store, components, n_pos=args.n_pos, n_hard_neg=args.n_hard_neg, n_sg_neg=args.n_sg_neg, m_max=cfg.m_max, seed=args.seed
    )
    va_bags, va_y, va_k = _sample_bags_from_pool(
        val_df, store, components, n_pos=4000, n_hard_neg=6000, n_sg_neg=2000, m_max=cfg.m_max, seed=args.seed + 1
    )
    tr_ds = _PackedBagDataset(tr_bags, tr_y, tr_k, store, t_max=cfg.t_max)
    va_ds = _PackedBagDataset(va_bags, va_y, va_k, store, t_max=cfg.t_max)
    data_s = time.monotonic() - t_data
    print(
        f"[data] built in {data_s:.1f}s | train={tr_ds.n_bags} bags ({len(tr_ds.n_matched)} uniq pairs) "
        f"| val={va_ds.n_bags} bags ({len(va_ds.n_matched)} uniq pairs)",
        flush=True,
    )

    # 3. Train C1NeuralMatcher with EMA
    model = C1NeuralMatcher(cfg).to(device)
    ema = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_ep = max(1, (tr_ds.n_bags + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep, eta_min=1e-5)

    best_score = -1.0
    best_val = {}
    best_state = None
    rng = np.random.default_rng(args.seed + 7)
    amp = device.type == "cuda"

    t_tr = time.monotonic()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(tr_ds.n_bags)
        loss_sum = 0.0
        n_steps = 0
        for i0 in range(0, tr_ds.n_bags, args.batch_size):
            idxs = perm[i0 : i0 + args.batch_size]
            pf, pm, pc, msk, hpk, y = tr_ds.get_batch(idxs, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
                bl, mpl = model(pf, pm, pc, msk, has_any_peak_match=hpk)
                bce_bag = F.binary_cross_entropy_with_logits(bl, y, reduction="none")
                # Asymmetric hard-FP penalty on negatives to drive SwapGuard & disjoint FP -> 0%
                fp_pen = (1.0 - y) * 0.5 * F.relu(bl + 0.5).pow(2)
                bce_pair = F.binary_cross_entropy_with_logits(mpl, y)
                loss = (bce_bag + fp_pen).mean() + 0.25 * bce_pair
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for p_e, p_m in zip(ema.parameters(), model.parameters(), strict=True):
                    p_e.data.mul_(0.995).add_(p_m.data, alpha=0.005)
            loss_sum += float(loss.item())
            n_steps += 1

        val_m = _eval_val_dataset(ema, va_ds, device)
        sel_metric = val_m["tpr_at_cal"] + 0.5 * val_m["ap"]
        if sel_metric > best_score:
            best_score = sel_metric
            best_val = val_m
            best_state = {k: v.cpu().clone() for k, v in ema.state_dict().items()}
        if ep in (1, 3, 6, 10, 14, args.epochs):
            print(
                f"[ep {ep:02d}/{args.epochs}] loss={loss_sum/n_steps:.4f} | val_ap={val_m['ap']:.5f} "
                f"auroc={val_m['auroc']:.5f} tpr@cal={val_m['tpr_at_cal']:.4f} "
                f"(tau={val_m['tau_cal']:.2f} hFP={val_m['hard_fp_at_cal']:.4f} sgFP={val_m['sg_fp_at_cal']:.5f})",
                flush=True,
            )
    train_s = time.monotonic() - t_tr
    assert best_state is not None
    ema.load_state_dict(best_state)
    ema.to(device).eval()

    ckpt_path = args.ckpt_dir / "best.pt"
    torch.save({"cfg": cfg.to_dict(), "state_dict": best_state, "val_metrics": best_val, "n_params": n_params}, ckpt_path)
    print(f"[train] done in {train_s:.1f}s | n_params={n_params:,} | best_val={best_val}", flush=True)

    # Free training dataset RAM before W1/NP500 eval
    del tr_ds, va_ds, tr_bags, va_bags

    # 4. W1 Evaluation (exact V4-clean c1-w1-cross-adduct pairs + SwapGuard control)
    w1_pairs = pl.read_parquet(DATA / "tmp/iso_rag_20261124/c1-w1-cross-adduct/pairs.parquet")
    # Also enforce contained-copy-witnesses exclusion for 100% V4 parity
    cont_path = DATA / "tmp/iso_rag_20261124/c1-w1-cross-adduct/contained-copy-witnesses.parquet"
    if cont_path.exists():
        cw = pl.read_parquet(cont_path, columns=["query_row", "reference_row"])
        if cw.height:
            w1_pairs = w1_pairs.join(
                cw.rename({"reference_row": "lib_row"}), on=["query_row", "lib_row"], how="anti"
            )
    t_w1 = time.monotonic()
    w1_c1 = score_candidate_pairs_neural(w1_pairs, store, store, ema, device, m_max=DEFAULT_M_MAX)
    w1_score_s = time.monotonic() - t_w1
    w1_c1.write_parquet(args.out_dir / "w1_c1_scores.parquet")

    # Map (bag_id, row) -> ik14 from lists_s3.parquet (corrected metric key != ik14 on 23,105 W1 rows)
    w1_lists = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/w1/lists_s3.parquet", columns=["bag_id", "row", "ik14", "key"])
    w1_c1_ik = w1_c1.join(w1_lists.select("bag_id", "row", "ik14").unique(), on=["bag_id", "row"], how="left")

    # Exact SwapGuard permuted-spectrum control: shift bags cyclically and run c1_pairs
    from scripts.iso_rag.reference_guard import c1_pairs as _c1_pairs
    w1_bags_df = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/w1/bags.parquet", columns=["bag_id", "spectra"])
    bag_ids_sorted = w1_bags_df["bag_id"].sort().to_list()
    shift_map = {bag_ids_sorted[i]: bag_ids_sorted[(i + 137) % len(bag_ids_sorted)] for i in range(len(bag_ids_sorted))}
    perm_bags = w1_bags_df.with_columns(bag_id=pl.col("bag_id").replace_strict(shift_map))
    elig_ref = meta.filter(pl.col("spec_row").cast(pl.Int64).is_in(w1_pairs["lib_row"].unique().implode()))
    sg_pairs = _c1_pairs(
        perm_bags, w1_lists.select("bag_id", "row", "key"), meta, elig_ref, components, precursor_da=0.02, cross_adduct=True
    )
    sg_c1 = score_candidate_pairs_neural(sg_pairs, store, store, ema, device, m_max=DEFAULT_M_MAX)

    pack = load_w1_pack(DATA, include_v3=True)
    strict_q = pack.queries.filter("guarded")
    truth_ca = (
        w1_c1_ik.join(strict_q.select("bag_id", key=pl.col("truth_key")), on=["bag_id", "key"], how="inner")
        .select("bag_id")
        .unique()
    )
    truth_in_ca_bags = set(truth_ca["bag_id"].to_list())
    strict_bag_set = set(strict_q["bag_id"].to_list())
    sg_strict = sg_c1.filter(pl.col("bag_id").is_in(list(strict_bag_set)))

    print(
        f"[w1] scored {w1_pairs.height:,} pairs ({w1_c1.height:,} cand-bags, {len(truth_in_ca_bags)} truth_IN_ca) "
        f"in {w1_score_s:.2f}s (est Kaggle 400q: {w1_score_s * 400 / 2736:.2f}s)",
        flush=True,
    )

    # Evaluate on SpecUni v7-arch and v8-recycle
    v7_w1 = pl.read_parquet(DATA / "tmp/specuni_v7_arch_20261130/eval_full/w1.parquet")
    v8_w1 = pl.read_parquet(DATA / "tmp/specuni_v8_recycle_20261130/eval_full/w1.parquet")

    sweeps = [
        ("p2_prob0.3_w15", 0.3, 15.0, 2),
        ("p2_prob0.4_w18", 0.4, 18.0, 2),
        ("p2_prob0.5_w20", 0.5, 20.0, 2),
        ("p2_prob0.7_w25", 0.7, 25.0, 2),
        ("p2_prob0.9_w60", 0.9, 60.0, 2),
    ]

    v7_results = {
        "baseline": _eval_w1_fusion(pack, v7_w1, "specuni_rag", w1_c1_ik.head(0), truth_in_ca_bags, prob_thresh=1.0, weight=0.0)
    }
    v8_results = {
        "baseline": _eval_w1_fusion(pack, v8_w1, "specuni_rag", w1_c1_ik.head(0), truth_in_ca_bags, prob_thresh=1.0, weight=0.0)
    }
    sg_results = {}
    for name, p_thr, w, mp in sweeps:
        v7_results[name] = _eval_w1_fusion(pack, v7_w1, "specuni_rag", w1_c1_ik, truth_in_ca_bags, prob_thresh=p_thr, weight=w, min_peaks=mp)
        v8_results[name] = _eval_w1_fusion(pack, v8_w1, "specuni_rag", w1_c1_ik, truth_in_ca_bags, prob_thresh=p_thr, weight=w, min_peaks=mp)
        fp_bags = sg_strict.filter((pl.col("c1_prob") >= p_thr) & (pl.col("c1_max_n_matched") >= mp))["bag_id"].n_unique()
        sg_results[name] = {"fp_bags": int(fp_bags), "fp_pct": round(100.0 * fp_bags / strict_q.height, 4)}

    # 5. NP500-k128 zero-degradation check (V4-clean: eval_blocked keys excluded from reference library)
    np_qstore = SpectrumStore(DATA / "bench/np-series/input-v1/input/spectra_store")
    np_bags = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet")
    np_lists = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/lists_s3.parquet")
    np_qmeta = np_qstore.meta.with_row_index("spec_row").select(
        query_row=pl.col("spec_row").cast(pl.Int64),
        query_precursor="precursor_mz",
        mode="mode",
        adduct="adduct",
    )
    np_q = (
        np_bags.select("bag_id", "spectra")
        .explode("spectra", empty_as_null=False)
        .rename({"spectra": "query_row"})
        .cast({"query_row": pl.Int64})
        .join(np_qmeta, on="query_row", how="left")
    )
    np_ref = (
        meta.filter(
            pl.col("high_res")
            & (pl.col("key").str.len_bytes() == 14)
            & ~pl.col("key").is_in(pl.Series(list(eval_blocked), dtype=pl.String).implode())
        )
        .select("key", "mode", "adduct", lib_row=pl.col("spec_row").cast(pl.Int64), ref_precursor="precursor_mz")
    )
    # Cross-adduct neutral mass matching for NP500
    from casmi.chem import parse_adduct as _parse_adduct
    ad_masses = {}
    for name in pl.concat([np_q["adduct"], np_ref["adduct"]]).drop_nulls().unique():
        ion = _parse_adduct(name)
        if ion is not None and ion.n_mol == 1 and abs(ion.charge) == 1:
            ad_masses[name] = ion.neutral_mass(0)
    np_q = np_q.with_columns(q_neu=pl.col("query_precursor") + pl.col("adduct").replace_strict(ad_masses, default=None, return_dtype=pl.Float64))
    np_ref = np_ref.with_columns(r_neu=pl.col("ref_precursor") + pl.col("adduct").replace_strict(ad_masses, default=None, return_dtype=pl.Float64))
    np_pairs = (
        np_lists.select("bag_id", "row", "key")
        .filter((pl.col("key").str.len_bytes() == 14) & pl.col("key").is_in(np_ref["key"].unique().implode()))
        .join(np_q, on="bag_id")
        .join(np_ref, on=["key", "mode"])
        .filter(
            ((pl.col("adduct") == pl.col("adduct_right")) & ((pl.col("query_precursor") - pl.col("ref_precursor")).abs() <= 0.02))
            | ((pl.col("q_neu") - pl.col("r_neu")).abs() <= 0.02)
        )
        .select("bag_id", "row", "key", "query_row", "lib_row")
        .unique()
    )
    np_c1 = score_candidate_pairs_neural(np_pairs, np_qstore, store, ema, device, m_max=DEFAULT_M_MAX)
    np_c1_ik = np_c1.join(np_lists.select("bag_id", "row", "ik14").unique(), on=["bag_id", "row"], how="left")

    def _mrr_np500(base_df: pl.DataFrame, c1_ik_df: pl.DataFrame, p_thr: float, w: float, mp: int) -> dict:
        c1_agg = (
            c1_ik_df.with_columns(
                pl.when((pl.col("c1_max_n_matched") >= mp) & (pl.col("c1_prob") >= p_thr))
                .then((pl.col("c1_prob") - p_thr) * w)
                .otherwise(0.0)
                .alias("_b")
            )
            .group_by(["bag_id", "ik14"])
            .agg(pl.col("_b").max().alias("_b"))
        )
        df = base_df.join(c1_agg, on=["bag_id", "ik14"], how="left").with_columns(
            (pl.col("specuni_rag") + pl.col("_b").fill_null(0.0)).alias("_sc")
        )
        r = df.with_columns(pl.col("_sc").rank(method="ordinal", descending=True).over("bag_id").alias("_rk"))
        t = r.filter("is_true").group_by("bag_id").agg(pl.col("_rk").min().alias("_rk"))
        mrr = float(t.filter(pl.col("_rk") <= 25).select((1.0 / pl.col("_rk")).sum()).item() or 0.0) / float(np_bags.height)
        top1 = float(t.filter(pl.col("_rk") == 1).height) / float(np_bags.height)
        return {"mrr": round(mrr, 5), "top1": round(top1, 5)}

    v7_np = pl.read_parquet(DATA / "tmp/specuni_v7_arch_20261130/eval_full/np500_k128.parquet")
    v8_np = pl.read_parquet(DATA / "tmp/specuni_v8_recycle_20261130/eval_full/np500_k128.parquet")
    np500_res = {
        "n_pairs": int(np_pairs.height),
        "n_cand_bags": int(np_c1.height),
        "v7_baseline": _mrr_np500(v7_np, np_c1_ik.head(0), 1.0, 0.0, 2),
        "v8_baseline": _mrr_np500(v8_np, np_c1_ik.head(0), 1.0, 0.0, 2),
    }
    for name, p_thr, w, mp in sweeps:
        np500_res[f"v7_{name}"] = _mrr_np500(v7_np, np_c1_ik, p_thr, w, mp)
        np500_res[f"v8_{name}"] = _mrr_np500(v8_np, np_c1_ik, p_thr, w, mp)

    report = {
        "n_params": n_params,
        "cfg": cfg.to_dict(),
        "timing_s": {
            "data_build_s": round(data_s, 2),
            "train_s": round(train_s, 2),
            "w1_score_s": round(w1_score_s, 2),
            "est_kaggle_400q_s": round(w1_score_s * 400.0 / 2736.0, 2),
            "total_s": round(time.monotonic() - t0, 2),
        },
        "v4_val_selection": best_val,
        "w1_pairs": int(w1_pairs.height),
        "w1_cand_bags": int(w1_c1.height),
        "truth_IN_ca_n": len(truth_in_ca_bags),
        "swapguard_perm_fp": sg_results,
        "v7_arch": v7_results,
        "v8_recycle": v8_results,
        "np500_k128": np500_res,
        "gpu_peak_gib": round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0,
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print("\n=== SUMMARY (SpecUni v7-arch W1) ===", flush=True)
    for k, r in v7_results.items():
        sg = sg_results.get(k, {"fp_bags": 0, "fp_pct": 0.0})
        print(
            f"  {k:15s} | strict={r['strict_2736']['mrr']:.5f} (T1 {r['strict_2736']['top1']*100:.2f}%) "
            f"| C1={r['C1_175']['mrr']:.5f} (T1 {r['C1_175']['top1']*100:.2f}%) "
            f"| IN_ca={r['truth_IN_ca']['mrr']:.5f} (T1 {r['truth_IN_ca']['top1']*100:.2f}%) "
            f"| disj0={r['disjoint_exact0']['mrr']:.5f} | e180={r['e180']['mrr']:.5f} "
            f"| SG_FP={sg['fp_bags']}/{strict_q.height} ({sg['fp_pct']:.3f}%)",
            flush=True,
        )
    print("\n=== SUMMARY (SpecUni v8-recycle W1) ===", flush=True)
    for k, r in v8_results.items():
        print(
            f"  {k:15s} | strict={r['strict_2736']['mrr']:.5f} (T1 {r['strict_2736']['top1']*100:.2f}%) "
            f"| C1={r['C1_175']['mrr']:.5f} (T1 {r['C1_175']['top1']*100:.2f}%) "
            f"| IN_ca={r['truth_IN_ca']['mrr']:.5f} (T1 {r['truth_IN_ca']['top1']*100:.2f}%) "
            f"| disj0={r['disjoint_exact0']['mrr']:.5f} | e180={r['e180']['mrr']:.5f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
