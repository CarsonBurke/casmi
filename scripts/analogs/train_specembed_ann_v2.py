"""Train `SpecEmbed-ANN v2` (Mass-Invariant Dual-Channel Spectral-Analog Encoder) on V4-clean `data/library_open_v2`.

Directly fixes the `p_mz + p_nl = pmz` precursor-mass leak diagnosed in `2026-12-02_analogs_c2-specembed-404k.md`:
  - Dual-channel mass-invariant architecture (`SpecEmbedEncoderV2`): separate Fragment-m/z and Neutral-Loss
    3L Transformers, ZERO `pmz`/`neutral_mass` global features, unfragmented precursor peaks (`p_nl <= 1.5 Da`)
    masked out and fragment intensities re-normalized.
  - Strictly V4-clean `data/library_open_v2` (`380,146` HR keys, `2.01M` scans; ZERO NIST, ZERO V4-blocked keys).
  - Stratified calibrated cosine-to-Tanimoto regression + explicit Same-Mass (`|Δmass| <= 2.0 Da`, `Tan < 0.25`)
    hard negative penalty + Cross-Mass (`|Δmass| > 5.0 Da`, `Tan >= 0.45`) Analog InfoNCE + Analog-Only Listwise KL.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import usage  # noqa: E402
from casmi.analogs_embed import (  # noqa: E402
    SpecEmbedEncoderV2,
    SpecEmbedV2Config,
    adduct_neutral_offset_lut,
)
from casmi.cache import FingerprintCache  # noqa: E402
from casmi.chem import _morgan_chunk, pack_morgan  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.treecross.bienc import _build_strict_v4_blocked  # noqa: E402
from scripts.analogs.train_eval_specembed_ann import (  # noqa: E402
    _gpu_tanimoto_matrix,
    _tokenize_csr_denoise_abc,
)


@njit(cache=True)
def _popcount_u64(x: np.uint64) -> int:
    c = 0
    v = x
    while v != np.uint64(0):
        v &= v - np.uint64(1)
        c += 1
    return c


@njit(cache=True)
def _pair_tanimoto_u64(fp_a: np.ndarray, pop_a: int, fp_b: np.ndarray, pop_b: int) -> float:
    if pop_a <= 0 or pop_b <= 0:
        return 0.0
    inter = 0
    for j in range(fp_a.shape[0]):
        inter += _popcount_u64(fp_a[j] & fp_b[j])
    denom = pop_a + pop_b - inter
    if denom <= 0:
        return 0.0
    return float(inter) / float(denom)


@njit(cache=True)
def _sample_batch_indices(
    cdf: np.ndarray,
    scan_off: np.ndarray,
    scans: np.ndarray,
    scan_pol: np.ndarray,
    scan_add: np.ndarray,
    xmass_oidx: np.ndarray,
    xmass_cnt: np.ndarray,
    b_anchor: int,
    seed: np.uint64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """O(B log N) Numba sampler for anchors, same-mol cross-ion views, and cross-mass analogs (< 0.1 ms)."""
    n = len(cdf)
    anchors = np.empty(b_anchor, dtype=np.int64)
    x_owners = np.empty(b_anchor, dtype=np.int64)
    scans_a = np.empty(b_anchor, dtype=np.int64)
    scans_x = np.empty(b_anchor, dtype=np.int64)
    scans_v = np.empty(b_anchor, dtype=np.int64)
    aug_a = np.zeros(b_anchor, dtype=np.bool_)
    aug_v = np.zeros(b_anchor, dtype=np.bool_)

    state = seed ^ np.uint64(0xD1B54A32D192ED03)

    for i in range(b_anchor):
        # Draw anchor from precomputed CDF
        state ^= state >> np.uint64(12)
        state ^= state << np.uint64(25)
        state ^= state >> np.uint64(27)
        u = float((state * np.uint64(2685821657736338717)) >> np.uint64(11)) * (1.0 / 9007199254740992.0)
        oi = int(np.searchsorted(cdf, u, side="right"))
        if oi >= n:
            oi = n - 1
        anchors[i] = oi

        lo = scan_off[oi]
        hi = scan_off[oi + 1]
        n_s = hi - lo
        if n_s <= 1:
            scans_a[i] = scans[lo]
            scans_v[i] = scans[lo]
            aug_v[i] = True
        else:
            state ^= state >> np.uint64(12)
            state ^= state << np.uint64(25)
            state ^= state >> np.uint64(27)
            q_pos = lo + int((state * np.uint64(2685821657736338717)) % np.uint64(n_s))
            scans_a[i] = scans[q_pos]
            q_pol = scan_pol[q_pos]
            q_add = scan_add[q_pos]

            state ^= state >> np.uint64(12)
            state ^= state << np.uint64(25)
            state ^= state >> np.uint64(27)
            u_x = float((state * np.uint64(2685821657736338717)) >> np.uint64(11)) * (1.0 / 9007199254740992.0)
            best_p = -1
            if u_x < 0.85:
                # Prefer opposite polarity, else different adduct
                n_xp = 0
                for pos in range(lo, hi):
                    if scan_pol[pos] != q_pol:
                        n_xp += 1
                if n_xp > 0:
                    state ^= state >> np.uint64(12)
                    state ^= state << np.uint64(25)
                    state ^= state >> np.uint64(27)
                    pick = int((state * np.uint64(2685821657736338717)) % np.uint64(n_xp))
                    k_seen = 0
                    for pos in range(lo, hi):
                        if scan_pol[pos] != q_pol:
                            if k_seen == pick:
                                best_p = pos
                                break
                            k_seen += 1
                else:
                    n_xa = 0
                    for pos in range(lo, hi):
                        if scan_add[pos] != q_add:
                            n_xa += 1
                    if n_xa > 0:
                        state ^= state >> np.uint64(12)
                        state ^= state << np.uint64(25)
                        state ^= state >> np.uint64(27)
                        pick = int((state * np.uint64(2685821657736338717)) % np.uint64(n_xa))
                        k_seen = 0
                        for pos in range(lo, hi):
                            if scan_add[pos] != q_add:
                                if k_seen == pick:
                                    best_p = pos
                                    break
                                k_seen += 1
            if best_p < 0:
                state ^= state >> np.uint64(12)
                state ^= state << np.uint64(25)
                state ^= state >> np.uint64(27)
                off_p = int((state * np.uint64(2685821657736338717)) % np.uint64(n_s - 1))
                best_p = lo + off_p + (1 if (lo + off_p) >= q_pos else 0)
            scans_v[i] = scans[best_p]
            if u_x < 0.25:
                aug_a[i] = True

        # Cross-mass structural analog
        xc = xmass_cnt[oi]
        if xc > 0:
            lim = xc if xc < 12 else 12
            state ^= state >> np.uint64(12)
            state ^= state << np.uint64(25)
            state ^= state >> np.uint64(27)
            xoi = np.int64(xmass_oidx[oi, np.int64((state * np.uint64(2685821657736338717)) % np.uint64(lim))])
        else:
            state ^= state >> np.uint64(12)
            state ^= state << np.uint64(25)
            state ^= state >> np.uint64(27)
            xoi = np.int64((state * np.uint64(2685821657736338717)) % np.uint64(n))
        x_owners[i] = xoi
        xlo = scan_off[xoi]
        xhi = scan_off[xoi + 1]
        state ^= state >> np.uint64(12)
        state ^= state << np.uint64(25)
        state ^= state >> np.uint64(27)
        scans_x[i] = scans[xlo + np.int64((state * np.uint64(2685821657736338717)) % np.uint64(xhi - xlo))]

    return anchors, x_owners, scans_a, scans_x, scans_v, aug_a, aug_v


@njit(cache=True)
def _sample_same_mass_hard_negs(
    anchors: np.ndarray,
    owner_mass: np.ndarray,
    mass_sorted: np.ndarray,
    mass_order: np.ndarray,
    owner_fp: np.ndarray,
    owner_pop: np.ndarray,
    seed: np.uint64,
    tol_da: float = 2.0,
    max_tan: float = 0.25,
) -> np.ndarray:
    """Sample one fresh same-mass (`|Δmass| <= tol_da`) low-Tanimoto (`< max_tan`) hard negative per anchor."""
    b = len(anchors)
    n = len(mass_sorted)
    out = np.empty(b, dtype=np.int64)
    state = seed ^ np.uint64(0x9E3779B97F4A7C15)

    for i in range(b):
        ai = anchors[i]
        m = owner_mass[ai]
        lo = np.searchsorted(mass_sorted, m - tol_da, side="left")
        hi = np.searchsorted(mass_sorted, m + tol_da, side="right")
        span = hi - lo
        chosen = -1
        best_tan = 2.0
        best_cand = -1
        if span > 1:
            trials = 10 if span >= 10 else span
            for _ in range(trials):
                state ^= state >> np.uint64(12)
                state ^= state << np.uint64(25)
                state ^= state >> np.uint64(27)
                r = int((state * np.uint64(2685821657736338717)) % np.uint64(span))
                cand = mass_order[lo + r]
                if cand == ai:
                    continue
                t = _pair_tanimoto_u64(owner_fp[ai], int(owner_pop[ai]), owner_fp[cand], int(owner_pop[cand]))
                if t < max_tan:
                    chosen = cand
                    break
                if t < best_tan:
                    best_tan = t
                    best_cand = cand
        if chosen < 0:
            if best_cand >= 0:
                chosen = best_cand
            else:
                state ^= state >> np.uint64(12)
                state ^= state << np.uint64(25)
                state ^= state >> np.uint64(27)
                cand = int((state * np.uint64(2685821657736338717)) % np.uint64(n))
                if cand == ai:
                    cand = (cand + 1) % n
                chosen = cand
        out[i] = chosen
    return out


class _V4OpenV2TrainData:
    """Strictly V4-clean `data/library_open_v2` dataset (`380k` HR keys, `2.01M` scans) for SpecEmbed-ANN v2."""

    def __init__(self, data_root: Path) -> None:
        t0 = time.monotonic()
        lib_dir = data_root / "library_open_v2"
        self.store = SpectrumStore(lib_dir / "spectra_store")
        self.add_off_lut, self.add_pol_lut = adduct_neutral_offset_lut(list(self.store.adducts.names))

        # Strict V4 zero-exposure embargo (NEVER touches sealed H2)
        blocked_keys, _, _, _, _ = _build_strict_v4_blocked(data_root.parent)
        v4_bk_path = data_root / "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet"
        v4_bk = set(pl.read_parquet(v4_bk_path, columns=["metric_key"])["metric_key"].to_list())
        all_blocked = blocked_keys | v4_bk

        struct = (
            pl.read_parquet(lib_dir / "structures.parquet", columns=["mol_id", "key", "smiles", "mass"])
            .with_columns(
                pl.col("mol_id").cast(pl.Int64),
                pl.col("key").cast(pl.String),
                pl.col("smiles").cast(pl.String),
                pl.col("mass").cast(pl.Float64),
            )
            .filter(
                pl.col("key").is_not_null()
                & (pl.col("key").str.len_bytes() == 14)
                & pl.col("smiles").is_not_null()
                & (pl.col("smiles") != "")
                & pl.col("mass").is_finite()
                & (pl.col("mass") > 30.0)
                & (~pl.col("key").is_in(sorted(all_blocked)))
            )
        )

        meta = (
            self.store.meta.with_row_index("lib_row")
            .with_columns(pl.col("lib_row").cast(pl.Int64), pl.col("mol_id").cast(pl.Int64))
            .filter(
                pl.col("high_res").fill_null(False)
                & (pl.col("n_peaks") >= 2)
                & (pl.col("adduct_id") >= 0)
                & pl.col("precursor_mz").is_finite()
                & (pl.col("precursor_mz") > 0.0)
            )
            .join(struct, on="mol_id", how="inner")
        )

        # Group by 14-char InChIKey (unifies 2D stereoisomers under one owner)
        # Keep up to 16 diverse scans per key (fast sampling, bounded RAM)
        meta_sel = (
            meta.sort(["key", "mode", "adduct", "n_peaks"], descending=[False, False, False, True])
            .with_columns(pl.int_range(0, pl.len()).over("key").alias("_rk"))
            .filter(pl.col("_rk") < 16)
        )

        key_df = (
            meta_sel.group_by("key", maintain_order=True)
            .agg(
                pl.col("smiles").first().alias("smiles"),
                pl.col("mass").first().alias("mass"),
                pl.col("lib_row").alias("scans"),
                pl.col("adduct_id").alias("aids"),
                pl.col("mode").alias("modes"),
            )
            .sort("key")
        )

        self.n_owners = key_df.height
        self.owner_mass = key_df["mass"].to_numpy().astype(np.float32)
        self.owner_key_id = np.arange(self.n_owners, dtype=np.int64)
        o_smis = key_df["smiles"].to_list()

        # Flatten scans CSR per owner
        scans_lists = key_df["scans"].to_list()
        aids_lists = key_df["aids"].to_list()
        modes_lists = key_df["modes"].to_list()

        o_scan_off = np.zeros(self.n_owners + 1, dtype=np.int64)
        total_scans = sum(len(s) for s in scans_lists)
        self.scans = np.empty(total_scans, dtype=np.int64)
        self.scan_pol = np.empty(total_scans, dtype=np.int8)
        self.scan_add = np.empty(total_scans, dtype=np.int16)
        o_weights = np.ones(self.n_owners, dtype=np.float64)

        pos = 0
        n_multi = 0
        n_xadd = 0
        n_xpol = 0
        for i in range(self.n_owners):
            ss = scans_lists[i]
            aa = aids_lists[i]
            mm = modes_lists[i]
            k_len = len(ss)
            pols_set = set()
            adds_set = set()
            for j in range(k_len):
                self.scans[pos + j] = int(ss[j])
                aid = int(aa[j])
                self.scan_add[pos + j] = aid
                pol = 1 if mm[j] == "positive" else (2 if mm[j] == "negative" else 0)
                self.scan_pol[pos + j] = pol
                pols_set.add(pol)
                adds_set.add(aid)
            pos += k_len
            o_scan_off[i + 1] = pos
            if k_len >= 2:
                n_multi += 1
            if len(adds_set) >= 2:
                n_xadd += 1
            if 1 in pols_set and 2 in pols_set:
                n_xpol += 1
                o_weights[i] *= 1.8
            elif len(adds_set) >= 2:
                o_weights[i] *= 1.3
            if self.owner_mass[i] > 500.0:
                o_weights[i] *= 1.35

        self.scan_off = o_scan_off
        self.sample_probs = o_weights / o_weights.sum()
        self.sample_cdf = np.cumsum(self.sample_probs, dtype=np.float64)
        self.sample_cdf[-1] = 1.0

        # Precompute charge array for store rows (for _tokenize_csr_denoise_abc)
        mode_arr = self.store.meta["mode"].to_numpy()
        self.store_chg = np.where(mode_arr == "positive", 1, np.where(mode_arr == "negative", -1, 0)).astype(np.int32)
        self.store_add = self.store.meta["adduct_id"].to_numpy().astype(np.int32)

        # Load precomputed Morgan2-2048 fingerprints (ZERO RDKit)
        mc = FingerprintCache(data_root / "cache/rdkit-2026.03.3/morgan2-2048", _morgan_chunk, val_dtype=None)
        idx_arr, _, off_arr = mc.arrays()
        found = mc.found(pl.Series("smiles", o_smis, dtype=pl.String))
        f_rows = found["row"].to_numpy().astype(np.int64)
        f_smis = found["smiles"].to_list()
        u_fp = np.zeros((len(f_rows), 32), dtype=np.uint64)
        u_pop = (off_arr[f_rows + 1] - off_arr[f_rows]).astype(np.int32)
        for c0 in range(0, len(f_rows), 32768):
            c1 = min(c0 + 32768, len(f_rows))
            u_fp[c0:c1] = pack_morgan(idx_arr, off_arr, f_rows[c0:c1])
        s2u = {s: i for i, s in enumerate(f_smis)}
        self.owner_fp = np.zeros((self.n_owners, 32), dtype=np.uint64)
        self.owner_pop = np.zeros(self.n_owners, dtype=np.int32)
        for i, s in enumerate(o_smis):
            ui = s2u.get(s)
            if ui is not None:
                self.owner_fp[i] = u_fp[ui]
                self.owner_pop[i] = u_pop[ui]
        del o_smis, f_smis, s2u, u_fp, u_pop, key_df, meta_sel, meta, struct

        # Mass-sorted index for O(log N) same-mass (±2.0 Da) hard negative sampling
        self.mass_order = np.argsort(self.owner_mass).astype(np.int64)
        self.mass_sorted = self.owner_mass[self.mass_order].astype(np.float32)

        # Populated by mine_cross_mass_analogs_gpu()
        self.xmass_oidx = np.full((self.n_owners, 16), -1, dtype=np.int32)
        self.xmass_cnt = np.zeros(self.n_owners, dtype=np.int32)

        n_fp_ok = int((self.owner_pop > 0).sum())
        print(
            f"[train_data_v2] loaded in {time.monotonic() - t0:.1f}s | V4-clean keys={self.n_owners:,} "
            f"scans={len(self.scans):,} | multi={n_multi:,} xadd={n_xadd:,} xpol={n_xpol:,} "
            f"fp_ok={n_fp_ok:,}/{self.n_owners:,}",
            flush=True,
        )

    @torch.no_grad()
    def mine_cross_mass_analogs_gpu(
        self,
        device: torch.device,
        *,
        k: int = 16,
        min_tan: float = 0.45,
        min_delta_mass: float = 5.0,
    ) -> None:
        """Mine exact top-K CROSS-MASS (`|Δmass| > 5 Da`, `Tan >= 0.45`) structural analogs across 380k keys on GPU."""
        t0 = time.monotonic()
        n = self.n_owners
        bit_masks = torch.ones(64, device=device, dtype=torch.int64) << torch.arange(64, device=device, dtype=torch.int64)
        fp_all = torch.empty((n, 2048), device=device, dtype=torch.float16)
        for c0 in range(0, n, 16384):
            c1 = min(c0 + 16384, n)
            u64 = torch.from_numpy(self.owner_fp[c0:c1].view(np.int64)).to(device)
            fp_all[c0:c1] = ((u64.unsqueeze(-1) & bit_masks) != 0).reshape(c1 - c0, 2048).to(torch.float16)
        pop_all = torch.from_numpy(self.owner_pop.astype(np.float32)).to(device).clamp_min(1.0)
        mass_all = torch.from_numpy(self.owner_mass).to(device)  # (N,) float32

        out_idx = np.full((n, k), -1, dtype=np.int32)
        out_cnt = np.zeros(n, dtype=np.int32)
        chunk = 512
        for c0 in range(0, n, chunk):
            c1 = min(c0 + chunk, n)
            inter = torch.matmul(fp_all[c0:c1], fp_all.T).float()
            denom = (pop_all[c0:c1].unsqueeze(1) + pop_all.unsqueeze(0) - inter).clamp_min(1.0)
            tan = inter / denom
            # Strictly mask out same-mass (|Δmass| <= min_delta_mass) AND self!
            dm = torch.abs(mass_all[c0:c1].unsqueeze(1) - mass_all.unsqueeze(0))
            tan.masked_fill_(dm <= float(min_delta_mass), -1.0)
            vals, idxs = torch.topk(tan, k=k, dim=-1, largest=True, sorted=True)
            v_np = vals.cpu().numpy()
            i_np = idxs.cpu().numpy().astype(np.int32)
            valid_counts = (v_np >= min_tan).sum(axis=1)
            for j in range(c1 - c0):
                cnt = int(valid_counts[j])
                if cnt > 0:
                    out_idx[c0 + j, :cnt] = i_np[j, :cnt]
                    out_cnt[c0 + j] = cnt

        del fp_all, pop_all, mass_all
        torch.cuda.empty_cache()
        self.xmass_oidx = out_idx
        self.xmass_cnt = out_cnt
        n_ge1 = int((out_cnt > 0).sum())
        print(
            f"[xmass_mine] mined top-{k} cross-mass (|Δm|>{min_delta_mass}Da, Tan>={min_tan}) analogs "
            f"for {n_ge1:,}/{n:,} ({100.0 * n_ge1 / n:.1f}%) keys in {time.monotonic() - t0:.1f}s",
            flush=True,
        )

    def sample_batch(
        self,
        rng: np.random.Generator,
        *,
        b_anchor: int = 256,
        max_peaks: int = 96,
    ) -> dict[str, np.ndarray]:
        """Sample `4 * b_anchor` scans: [A: anchors | X: cross-mass analogs | V: same-mol views | H: same-mass hard negs]."""
        anchors, x_owners, scans_a, scans_x, scans_v, aug_a, aug_v = _sample_batch_indices(
            self.sample_cdf,
            self.scan_off,
            self.scans,
            self.scan_pol,
            self.scan_add,
            self.xmass_oidx,
            self.xmass_cnt,
            b_anchor,
            np.uint64(rng.integers(1, 2**62)),
        )

        # Same-mass low-Tanimoto hard negatives H (|Δmass| <= 2.0 Da, Tan < 0.25)
        h_owners = _sample_same_mass_hard_negs(
            anchors,
            self.owner_mass,
            self.mass_sorted,
            self.mass_order,
            self.owner_fp,
            self.owner_pop,
            np.uint64(rng.integers(1, 2**62)),
            tol_da=2.0,
            max_tan=0.25,
        )
        h_lo = self.scan_off[h_owners]
        h_cnt = self.scan_off[h_owners + 1] - h_lo
        scans_h = self.scans[h_lo + (rng.integers(0, 2**31, size=b_anchor) % h_cnt)]

        all_scans = np.concatenate([scans_a, scans_x, scans_v, scans_h])
        all_owners = np.concatenate([anchors, x_owners, anchors, h_owners])
        all_aug = np.concatenate([aug_a, np.zeros(b_anchor, dtype=np.bool_), aug_v, np.zeros(b_anchor, dtype=np.bool_)])

        p_mz, p_nl, p_int, p_mask, pmz, neu, add_id, pol_id = _tokenize_csr_denoise_abc(
            all_scans,
            self.store.peak_off,
            self.store.mz,
            self.store.intensity,
            self.store.precursor_mz,
            self.store_add,
            self.store_chg,
            self.add_off_lut,
            self.add_pol_lut,
            max_peaks,
            all_aug,
            np.int64(rng.integers(1, 2**62)),
        )
        return {
            "p_mz": p_mz,
            "p_nl": p_nl,
            "p_int": p_int,
            "p_mask": p_mask,
            "pmz": pmz,
            "neutral_mass": neu,
            "adduct_id": add_id,
            "polarity_id": pol_id,
            "key_id": self.owner_key_id[all_owners],
            "mass": self.owner_mass[all_owners],
            "fp": self.owner_fp[all_owners],
            "pop": self.owner_pop[all_owners],
        }


def _compute_v2_loss(
    z: torch.Tensor,
    logit_scale: torch.Tensor,
    tan: torch.Tensor,
    key_id: torch.Tensor,
    mass: torch.Tensor,
    b_anchor: int,
    *,
    return_metrics: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sync-free Stratified Calibrated Cosine-to-Tanimoto + Same-Mass Hard-Neg Hinge + Cross-Mass InfoNCE + Listwise KL."""
    n = z.shape[0]
    sim = z @ z.T  # (N, N) float32 in [-1, 1]
    eye = torch.eye(n, device=z.device, dtype=torch.bool)
    same_key = key_id.unsqueeze(1) == key_id.unsqueeze(0)
    dm = torch.abs(mass.unsqueeze(1) - mass.unsqueeze(0))

    err = F.smooth_l1_loss(sim, tan, beta=0.05, reduction="none")
    not_self_key = (~eye) & (~same_key)

    # Stratum A: Random background pairs (different mass, low Tanimoto)
    m_bg = (not_self_key & (dm > 2.0) & (tan < 0.45)).float()
    c_bg = m_bg.sum().clamp_min(1.0)
    l_bg = (err * m_bg).sum() / c_bg

    # Stratum B: Same-mass low-Tanimoto hard negatives (|Δm| <= 2.0 Da, Tan < 0.25)
    m_hneg = (not_self_key & (dm <= 2.0) & (tan < 0.25)).float()
    c_hneg = m_hneg.sum().clamp_min(1.0)
    hinge_hneg = F.relu(sim - (tan + 0.05)).pow(2)
    l_hneg = ((err + 2.0 * hinge_hneg) * m_hneg).sum() / c_hneg

    # Stratum C: Cross-mass structural analogs (|Δm| > 5.0 Da, Tan >= 0.45)
    m_xpos = (not_self_key & (dm > 5.0) & (tan >= 0.45)).float()
    c_xpos = m_xpos.sum().clamp_min(1.0)
    w_xp = (1.0 + 2.0 * (tan >= 0.65).float()) * m_xpos
    l_xpos = (err * w_xp).sum() / w_xp.sum().clamp_min(1.0)

    # Stratum D: Same-molecule cross-adduct / cross-pol / cross-CE views
    m_same = ((~eye) & same_key).float()
    c_same = m_same.sum().clamp_min(1.0)
    l_same = (err * m_same).sum() / c_same

    # Cross-Mass Analog InfoNCE (sync-free masked cross-entropy)
    ar = torch.arange(b_anchor, device=z.device)
    x_idx = ar + b_anchor
    valid_x = ((dm[ar, x_idx] > 5.0) & (tan[ar, x_idx] >= 0.45) & (~same_key[ar, x_idx])).float()
    logits_a = sim[:b_anchor] * logit_scale
    mask_out = same_key[:b_anchor] | (tan[:b_anchor] >= 0.45)
    mask_out[ar, x_idx] = False
    logits_a = logits_a.masked_fill(mask_out, -1e4)
    ce_per = F.cross_entropy(logits_a, x_idx, reduction="none")
    c_vx = valid_x.sum().clamp_min(1.0)
    l_xnce = (ce_per * valid_x).sum() / c_vx

    # Analog-Only Listwise Tanimoto-KL
    s_ana = sim.masked_fill(same_key, -1e4)
    t_ana = tan.masked_fill(same_key, -1e4)
    p_tgt = F.softmax(t_ana / 0.08, dim=-1)
    log_p_pred = F.log_softmax(s_ana / 0.08, dim=-1)
    l_kl = F.kl_div(log_p_pred, p_tgt, reduction="batchmean")

    loss = 1.5 * l_bg + 4.0 * l_hneg + 4.0 * l_xpos + 1.0 * l_same + 0.75 * l_xnce + 1.0 * l_kl
    if not return_metrics:
        return loss, {}

    with torch.no_grad():
        xnce_acc1 = float((((logits_a.argmax(dim=-1) == x_idx).float() * valid_x).sum() / c_vx).item())
        return loss, {
            "loss": float(loss.item()),
            "bg": float(l_bg.item()),
            "hneg": float(l_hneg.item()),
            "xpos": float(l_xpos.item()),
            "same": float(l_same.item()),
            "xnce": float(l_xnce.item()),
            "kl": float(l_kl.item()),
            "cos_bg": float(((sim * m_bg).sum() / c_bg).item()),
            "cos_hneg": float(((sim * m_hneg).sum() / c_hneg).item()),
            "cos_xpos": float(((sim * m_xpos).sum() / c_xpos).item()),
            "cos_same": float(((sim * m_same).sum() / c_same).item()),
            "xnce_acc1": xnce_acc1,
            "scale": float(logit_scale.item()),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/runs/analogs/specembed_ann_v2"))
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--b-anchor", type=int, default=256)
    ap.add_argument("--max-peaks", type=int, default=96)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with usage.Scope() as scope:
        train_data = _V4OpenV2TrainData(args.data_root.resolve())
        train_data.mine_cross_mass_analogs_gpu(device, k=16, min_tan=0.45, min_delta_mass=5.0)

        cfg = SpecEmbedV2Config(max_peaks=args.max_peaks)
        model = SpecEmbedEncoderV2(cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[model] SpecEmbedEncoderV2 params={n_params:,} cfg={cfg.to_dict()}", flush=True)

        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

        compiled_model = torch.compile(model)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98), fused=(device.type == "cuda"))
        bit_masks = torch.ones(64, device=device, dtype=torch.int64) << torch.arange(64, device=device, dtype=torch.int64)

        # Warm up Numba kernels before starting background prefetch
        rng_warm = np.random.default_rng(args.seed + 1)
        _ = train_data.sample_batch(rng_warm, b_anchor=args.b_anchor, max_peaks=args.max_peaks)

        q_batches: queue.Queue = queue.Queue(maxsize=4)
        stop_ev = threading.Event()

        def _prefetch_worker() -> None:
            rng_w = np.random.default_rng(args.seed)
            while not stop_ev.is_set():
                b = train_data.sample_batch(rng_w, b_anchor=args.b_anchor, max_peaks=args.max_peaks)
                while not stop_ev.is_set():
                    try:
                        q_batches.put(b, timeout=0.2)
                        break
                    except queue.Full:
                        continue

        pref = threading.Thread(target=_prefetch_worker, daemon=True)
        pref.start()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        t_train0 = time.monotonic()
        warmup = min(500, args.steps // 10)
        ema_decay = 0.998
        ema_params = list(ema_model.parameters())
        mod_params = list(model.parameters())
        history: list[dict] = []

        try:
            for step in range(1, args.steps + 1):
                if step <= warmup:
                    lr_cur = args.lr * (step / float(max(1, warmup)))
                else:
                    prog = (step - warmup) / float(max(1, args.steps - warmup))
                    lr_cur = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur

                batch = q_batches.get()
                p_mz = torch.from_numpy(batch["p_mz"]).to(device, non_blocking=True)
                p_nl = torch.from_numpy(batch["p_nl"]).to(device, non_blocking=True)
                p_int = torch.from_numpy(batch["p_int"]).to(device, non_blocking=True)
                p_mask = torch.from_numpy(batch["p_mask"]).to(device, non_blocking=True)
                pmz = torch.from_numpy(batch["pmz"]).to(device, non_blocking=True)
                neu = torch.from_numpy(batch["neutral_mass"]).to(device, non_blocking=True)
                add_id = torch.from_numpy(batch["adduct_id"]).to(device, non_blocking=True)
                pol_id = torch.from_numpy(batch["polarity_id"]).to(device, non_blocking=True)
                key_id = torch.from_numpy(batch["key_id"]).to(device, non_blocking=True)
                mass = torch.from_numpy(batch["mass"]).to(device, non_blocking=True)
                fp_u64 = torch.from_numpy(batch["fp"].view(np.int64)).to(device, non_blocking=True)
                pop = torch.from_numpy(batch["pop"]).to(device, non_blocking=True)

                tan = _gpu_tanimoto_matrix(fp_u64, pop, key_id, bit_masks)

                do_log = (step == 1) or (step % 500 == 0) or (step == args.steps)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    z, _ = compiled_model(p_mz, p_nl, p_int, p_mask, pmz, neu, add_id, pol_id)
                loss, m = _compute_v2_loss(
                    z.float(), model.logit_scale, tan, key_id, mass, args.b_anchor, return_metrics=do_log
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

                with torch.no_grad():
                    for ep, mp in zip(ema_params, mod_params, strict=True):
                        ep.mul_(ema_decay).add_(mp, alpha=1.0 - ema_decay)

                if do_log:
                    dt = time.monotonic() - t_train0
                    ms_step = 1000.0 * dt / step
                    m["step"] = step
                    m["lr"] = round(lr_cur, 6)
                    m["ms_step"] = round(ms_step, 2)
                    history.append(m)
                    print(
                        f"[step {step:5d}/{args.steps}] loss={m['loss']:.4f} bg={m['bg']:.4f} "
                        f"hneg={m['hneg']:.4f} xpos={m['xpos']:.4f} xnce={m['xnce']:.3f}(acc1={m['xnce_acc1']:.3f}) "
                        f"kl={m['kl']:.3f} | cos[bg={m['cos_bg']:.3f} hneg={m['cos_hneg']:.3f} "
                        f"xpos={m['cos_xpos']:.3f} same={m['cos_same']:.3f}] | {ms_step:.1f}ms/st",
                        flush=True,
                    )
        finally:
            stop_ev.set()
            pref.join(timeout=2.0)

        train_wall_s = round(time.monotonic() - t_train0, 2)
        peak_vram_gib = (
            round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3)
            if device.type == "cuda"
            else 0.0
        )

        ckpt_path = args.out_dir / "best.pt"
        torch.save(
            {
                "arch": "specembed_ann_v2",
                "cfg": cfg.to_dict(),
                "state_dict": {k: v.cpu() for k, v in ema_model.state_dict().items()},
                "steps": args.steps,
                "train_wall_s": train_wall_s,
                "peak_vram_gib": peak_vram_gib,
                "n_v4_clean_keys": train_data.n_owners,
            },
            ckpt_path,
        )
        print(f"[saved] {ckpt_path} | train_wall={train_wall_s}s | peak_vram={peak_vram_gib} GiB", flush=True)

    meta_out = {
        "arch": "specembed_ann_v2",
        "cfg": cfg.to_dict(),
        "params": n_params,
        "steps": args.steps,
        "b_anchor": args.b_anchor,
        "train_wall_s": train_wall_s,
        "peak_vram_gib": peak_vram_gib,
        "n_v4_clean_keys": train_data.n_owners,
        "final_metrics": history[-1] if history else {},
        "history": history,
        "usage": scope.report(),
    }
    (args.out_dir / "train_meta.json").write_text(json.dumps(meta_out, indent=2) + "\n")


if __name__ == "__main__":
    main()
