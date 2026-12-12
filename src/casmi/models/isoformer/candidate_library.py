from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.analogs import MAX_TOL_DA, TOL_DA, _clean
from casmi.spectra import SpectrumStore
from casmi.spectral import entropy_similarity


@njit(parallel=True, cache=True)
def _cross_instrument_pair_metrics(
    qa: np.ndarray,
    rb: np.ndarray,
    mz_q: np.ndarray,
    in_q: np.ndarray,
    off_q: np.ndarray,
    prec_q: np.ndarray,
    mz_r: np.ndarray,
    in_r: np.ndarray,
    off_r: np.ndarray,
    prec_r: np.ndarray,
    tol_wide: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(qa)
    ent_fine = np.zeros(n, dtype=np.float32)
    ent_wide = np.zeros(n, dtype=np.float32)
    mod_cos = np.zeros(n, dtype=np.float32)
    nl_cos = np.zeros(n, dtype=np.float32)
    match_frac = np.zeros(n, dtype=np.float32)
    n_matched = np.zeros(n, dtype=np.int32)

    for t in prange(n):
        a = qa[t]
        b = rb[t]
        pq = prec_q[a]
        pr = prec_r[b]
        ma_raw = mz_q[off_q[a] : off_q[a + 1]]
        ia_raw = in_q[off_q[a] : off_q[a + 1]]
        mb_raw = mz_r[off_r[b] : off_r[b + 1]]
        ib_raw = in_r[off_r[b] : off_r[b + 1]]

        ka = 0
        for i in range(len(ma_raw)):
            if ma_raw[i] < pq - 1.6 and ia_raw[i] > 0.0:
                ka += 1
        kb = 0
        for j in range(len(mb_raw)):
            if mb_raw[j] < pr - 1.6 and ib_raw[j] > 0.0:
                kb += 1
        if ka == 0 or kb == 0:
            continue

        ma = np.empty(ka, dtype=np.float64)
        ia = np.empty(ka, dtype=np.float64)
        idx = 0
        max_ia = 0.0
        for i in range(len(ma_raw)):
            if ma_raw[i] < pq - 1.6 and ia_raw[i] > 0.0:
                ma[idx] = ma_raw[i]
                ia[idx] = ia_raw[i]
                if ia_raw[i] > max_ia:
                    max_ia = ia_raw[i]
                idx += 1

        mb = np.empty(kb, dtype=np.float64)
        ib = np.empty(kb, dtype=np.float64)
        idx = 0
        max_ib = 0.0
        for j in range(len(mb_raw)):
            if mb_raw[j] < pr - 1.6 and ib_raw[j] > 0.0:
                mb[idx] = mb_raw[j]
                ib[idx] = ib_raw[j]
                if ib_raw[j] > max_ib:
                    max_ib = ib_raw[j]
                idx += 1

        ent_fine[t] = entropy_similarity(ma, ia, mb, ib, 0.01, 10.0, 1e9)
        ent_wide[t] = entropy_similarity(ma, ia, mb, ib, 0.03, 25.0, 1e9)

        thr_a = 0.005 * max_ia
        thr_b = 0.005 * max_ib
        fa = 0
        for i in range(ka):
            if ia[i] >= thr_a:
                fa += 1
        fb = 0
        for j in range(kb):
            if ib[j] >= thr_b:
                fb += 1
        if fa == 0 or fb == 0:
            continue

        q_mz = np.empty(fa, dtype=np.float64)
        q_in = np.empty(fa, dtype=np.float64)
        q_sq = np.empty(fa, dtype=np.float64)
        q_sum = 0.0
        q_norm = 0.0
        idx = 0
        for i in range(ka):
            if ia[i] >= thr_a:
                q_mz[idx] = ma[i]
                q_in[idx] = ia[i]
                q_sum += ia[i]
                s = np.sqrt(ia[i])
                q_sq[idx] = s
                q_norm += ia[i]
                idx += 1

        r_mz = np.empty(fb, dtype=np.float64)
        r_sq = np.empty(fb, dtype=np.float64)
        r_norm = 0.0
        idx = 0
        for j in range(kb):
            if ib[j] >= thr_b:
                r_mz[idx] = mb[j]
                s = np.sqrt(ib[j])
                r_sq[idx] = s
                r_norm += ib[j]
                idx += 1

        denom = np.sqrt(q_norm * r_norm)
        if denom <= 0.0 or q_sum <= 0.0:
            continue

        shift = pq - pr
        used_r_mod = np.zeros(fb, dtype=np.uint8)
        used_r_nl = np.zeros(fb, dtype=np.uint8)
        dot_mod = 0.0
        dot_nl = 0.0
        matched_i = 0.0
        cnt = 0

        for i in range(fa):
            best_j = -1
            best_w = -1.0
            best_nl_j = -1
            best_nl_w = -1.0
            qm = q_mz[i]
            for j in range(fb):
                dm_dir = abs(qm - r_mz[j])
                dm_sh = abs(qm - (r_mz[j] + shift))
                if used_r_mod[j] == 0 and (dm_dir <= tol_wide or dm_sh <= tol_wide):
                    if r_sq[j] > best_w:
                        best_w = r_sq[j]
                        best_j = j
                if used_r_nl[j] == 0 and dm_sh <= tol_wide:
                    if r_sq[j] > best_nl_w:
                        best_nl_w = r_sq[j]
                        best_nl_j = j
            if best_j >= 0:
                used_r_mod[best_j] = 1
                dot_mod += q_sq[i] * r_sq[best_j]
                matched_i += q_in[i]
                cnt += 1
            if best_nl_j >= 0:
                used_r_nl[best_nl_j] = 1
                dot_nl += q_sq[i] * r_sq[best_nl_j]

        mod_cos[t] = min(dot_mod / denom, 1.0)
        nl_cos[t] = min(dot_nl / denom, 1.0)
        match_frac[t] = min(matched_i / q_sum, 1.0)
        n_matched[t] = cnt

    return ent_fine, ent_wide, mod_cos, nl_cos, match_frac, n_matched


def _batch_flash_hybrid(
    u_q: np.ndarray,
    u_r: np.ndarray,
    pair_q: np.ndarray,
    pair_r: np.ndarray,
    qstore: SpectrumStore,
    rstore: SpectrumStore,
) -> np.ndarray:
    if len(pair_q) == 0:
        return np.zeros(0, dtype=np.float32)
    from ms_entropy.entropy_search.flash_entropy_search_core import FlashEntropySearchCore

    ref_to_i: dict[int, int] = {}
    specs: list[dict] = []
    for r in u_r:
        pk = _clean(*rstore.peaks(int(r)), float(rstore.precursor_mz[r]))
        if len(pk) > 0:
            ref_to_i[int(r)] = len(specs)
            specs.append({"precursor_mz": float(rstore.precursor_mz[r]), "peaks": pk})
    if not specs:
        return np.zeros(len(pair_q), dtype=np.float32)

    core = FlashEntropySearchCore(max_ms2_tolerance_in_da=MAX_TOL_DA)
    core.build_index(specs)

    q_sims: dict[int, np.ndarray | None] = {}
    for q in u_q:
        qpk = _clean(*qstore.peaks(int(q)), float(qstore.precursor_mz[q]))
        if len(qpk) == 0:
            q_sims[int(q)] = None
        else:
            q_sims[int(q)] = core.search_hybrid(
                precursor_mz=float(qstore.precursor_mz[q]), peaks=qpk, ms2_tolerance_in_da=TOL_DA
            )

    out = np.zeros(len(pair_q), dtype=np.float32)
    for idx, (q, r) in enumerate(zip(pair_q, pair_r, strict=True)):
        sims = q_sims[int(q)]
        ri = ref_to_i.get(int(r))
        if sims is not None and ri is not None:
            v = float(sims[ri])
            if np.isfinite(v) and v > 0.0:
                out[idx] = min(v, 1.0)
    return out


def score_candidate_anchored_pairs(
    pairs: pl.DataFrame,
    qstore: SpectrumStore,
    rstore: SpectrumStore,
    *,
    tol_wide: float = 0.025,
) -> pl.DataFrame:
    schema = {
        "bag_id": pl.Int64,
        "row": pl.Int64,
        "key": pl.String,
        "ca_ent_fine": pl.Float32,
        "ca_ent_wide": pl.Float32,
        "ca_flash_hybrid": pl.Float32,
        "ca_mod_cos": pl.Float32,
        "ca_nl_cos": pl.Float32,
        "ca_match_frac": pl.Float32,
        "ca_n_matched": pl.Int32,
        "ca_same_ion_ent": pl.Float32,
        "ca_n_pairs": pl.UInt32,
    }
    if pairs.is_empty():
        return pl.DataFrame(schema=schema)

    uniq = pairs.select("query_row", "lib_row").unique().sort("query_row", "lib_row")
    qa = uniq["query_row"].to_numpy().astype(np.int64)
    rb = uniq["lib_row"].to_numpy().astype(np.int64)

    ent_fine, ent_wide, mod_cos, nl_cos, match_frac, n_matched = _cross_instrument_pair_metrics(
        qa,
        rb,
        np.asarray(qstore.mz),
        np.asarray(qstore.intensity),
        qstore.peak_off,
        qstore.precursor_mz,
        np.asarray(rstore.mz),
        np.asarray(rstore.intensity),
        rstore.peak_off,
        rstore.precursor_mz,
        tol_wide,
    )
    flash = _batch_flash_hybrid(np.unique(qa), np.unique(rb), qa, rb, qstore, rstore)

    qnames = np.asarray(qstore.adducts.names)
    rnames = np.asarray(rstore.adducts.names)
    qad = qstore.adduct_id[qa]
    rad = rstore.adduct_id[rb]
    same_ion = (
        (qad >= 0)
        & (rad >= 0)
        & (qnames[np.maximum(qad, 0)] == rnames[np.maximum(rad, 0)])
        & (np.abs(qstore.precursor_mz[qa] - rstore.precursor_mz[rb]) <= 0.02)
    )
    same_ion_ent = np.where(same_ion, ent_fine, 0.0).astype(np.float32)

    scored_pairs = uniq.with_columns(
        pl.Series("ent_fine", ent_fine),
        pl.Series("ent_wide", ent_wide),
        pl.Series("flash_hybrid", flash),
        pl.Series("mod_cos", mod_cos),
        pl.Series("nl_cos", nl_cos),
        pl.Series("match_frac", match_frac),
        pl.Series("n_matched", n_matched),
        pl.Series("same_ion_ent", same_ion_ent),
    )

    joined = pairs.select(
        pl.col("bag_id").cast(pl.Int64),
        pl.col("row").cast(pl.Int64),
        pl.col("key").cast(pl.String),
        "query_row",
        "lib_row",
    ).join(scored_pairs, on=["query_row", "lib_row"], how="left", validate="m:1")

    return joined.group_by("bag_id", "row", "key").agg(
        pl.col("ent_fine").max().alias("ca_ent_fine"),
        pl.col("ent_wide").max().alias("ca_ent_wide"),
        pl.col("flash_hybrid").max().alias("ca_flash_hybrid"),
        pl.col("mod_cos").max().alias("ca_mod_cos"),
        pl.col("nl_cos").max().alias("ca_nl_cos"),
        pl.col("match_frac").max().alias("ca_match_frac"),
        pl.col("n_matched").max().alias("ca_n_matched"),
        pl.col("same_ion_ent").max().alias("ca_same_ion_ent"),
        pl.len().cast(pl.UInt32).alias("ca_n_pairs"),
    )
