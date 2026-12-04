"""Part 2: Train & Benchmark `SpecEmbed-ANN v1` (Tanimoto-Supervised Spectral Analog Retriever).

Single GPU job (`--priority 2 --memory 12G --vram 12G --cpus 4 --time-limit 20m`):
  1. Loads strictly V4-clean `switch-pack/packed` + `data/e2s/kmine2/spectra` (`235k` owners / `1.57M` scans),
     Morgan2-2048 fingerprints (`data/cache/rdkit-2026.03.3/morgan2-2048`), and `36 MiB`
     `data/cache/specuni_tanimoto_hard_v4_k24/`.
  2. Trains `SpecEmbedEncoder` (`~4.0M` params, `d=256`, `4L` Transformer + 2-slot PMA, `SpecDenoise ABC`)
     with `torch.compile` + BF16 + fused SDPA + Tanimoto-Supervised InfoNCE + Cosine Regression + Listwise KL.
  3. Saves EMA checkpoint to `runs/analogs/specembed_ann_v1/best.pt`.
  4. Benchmarks head-to-head vs `FlashEntropySearch` (`FlashHybrid`) + Union (`SpecEmbed` top-32 + `Flash` top-16 -> top-25)
     on `H1` (`154q`), `NP500` (`500q`), and `W1` (`2,736q`) across:
       (a) All queries, (b) `>500 Da` heavy NPs, (c) cross-adduct (`[M+Na]+` vs `[M+H]+`), (d) cross-polarity (`[M-H]-` vs `[M+H]+`).
  5. Measures GPU retrieval wall time for `400` queries against `404k` library embeddings (`target < 100 ms`).
  6. Runs SwapGuard permuted-spectrum control and Part 1 `C1PeakFormer` test-set hit counts on GPU.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from numba import njit, prange

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi.analogs_embed import (  # noqa: E402
    MAX_ADDUCT_ID,
    SpecEmbedConfig,
    SpecEmbedEncoder,
    adduct_neutral_offset_lut,
    extract_mean_ce_ev,
    merge_union_rankings,
    pool_bag_embeddings,
    search_specembed_ann,
)
from casmi.cache import FingerprintCache  # noqa: E402
from casmi.chem import _morgan_chunk, pack_morgan  # noqa: E402
from casmi.compile_cache import grant  # noqa: E402
from casmi.data.domains import DOMAINS  # noqa: E402
from casmi.e2s.kpack import PackedSpectra  # noqa: E402
from casmi.isoformer.c1_peakformer import (  # noqa: E402
    DEFAULT_M_MAX,
    C1PeakFormer,
    C1PeakFormerConfig,
    score_candidate_pairs_peakformer,
)
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.data import DOMAIN_REBALANCE_WEIGHTS  # noqa: E402
from casmi.specuni.denoise import (  # noqa: E402
    ABOVE_PMZ_DA,
    DEFECT_NEG_INTERCEPT,
    DEFECT_NEG_SLOPE,
    DEFECT_POS_INTERCEPT,
    DEFECT_POS_SLOPE,
    RINGING_MAX_DA,
    RINGING_MIN_DA,
)
from casmi.treecross.bienc import _build_strict_v4_blocked  # noqa: E402
from casmi.v8_unify.serve_c1_matcher import _adduct_neutral_offsets  # noqa: E402

DATA = ROOT / "data"
RUNS = ROOT / "runs"


@njit(parallel=True, cache=True)
def _tokenize_csr_denoise_abc(
    scan_ids: np.ndarray,
    off: np.ndarray,
    mz_all: np.ndarray,
    w_all: np.ndarray,
    pmz_all: np.ndarray,
    add_all: np.ndarray,
    chg_all: np.ndarray,
    add_offset_lut: np.ndarray,
    add_pol_lut: np.ndarray,
    max_peaks: int,
    aug_flags: np.ndarray,
    aug_seed: np.int64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Numba-parallel `SpecDenoise ABC` + top-K peak selection directly from mmap CSR arrays."""
    b = len(scan_ids)
    p_mz = np.zeros((b, max_peaks), dtype=np.float32)
    p_nl = np.zeros((b, max_peaks), dtype=np.float32)
    p_int = np.zeros((b, max_peaks), dtype=np.float32)
    p_mask = np.zeros((b, max_peaks), dtype=np.bool_)
    out_pmz = np.zeros(b, dtype=np.float32)
    out_neu = np.zeros(b, dtype=np.float32)
    out_add = np.zeros(b, dtype=np.int64)
    out_pol = np.zeros(b, dtype=np.int64)
    n_lut = len(add_offset_lut)

    for i in prange(b):
        s = scan_ids[i]
        lo = off[s]
        hi = off[s + 1]
        pmz = float(pmz_all[s])
        aid = int(add_all[s])
        chg = int(chg_all[s])
        if aid < 0 or aid >= n_lut:
            aid_c = 0
            a_off = 0.0
            pol = 1 if chg > 0 else (2 if chg < 0 else 0)
        else:
            aid_c = aid if aid <= MAX_ADDUCT_ID else MAX_ADDUCT_ID
            a_off = float(add_offset_lut[aid])
            pol = int(add_pol_lut[aid])
            if pol == 0:
                pol = 1 if chg > 0 else (2 if chg < 0 else 0)

        out_pmz[i] = np.float32(pmz)
        out_neu[i] = np.float32(pmz + a_off if pmz > 0.0 else 0.0)
        out_add[i] = aid_c
        out_pol[i] = pol

        n = hi - lo
        if n <= 0 or not np.isfinite(pmz) or pmz <= 0.0:
            continue

        # SpecDenoise ABC filter pass
        keep = np.empty(n, dtype=np.bool_)
        n_keep = 0
        w_keep_sum = 0.0
        abs_chg = abs(chg)
        for j in range(n):
            m = float(mz_all[lo + j])
            w = float(w_all[lo + j])
            ok = True
            # Filter A: precursor ringing
            d = abs(m - pmz)
            if d > RINGING_MIN_DA and d < RINGING_MAX_DA:
                ok = False
            # Filter B: above precursor
            if ok and m > pmz + ABOVE_PMZ_DA:
                ok = False
            # Filter C: mass defect for |charge| == 1
            if ok and abs_chg == 1:
                frac = m - math.floor(m)
                max_pos = DEFECT_POS_SLOPE * m + DEFECT_POS_INTERCEPT
                max_neg = DEFECT_NEG_SLOPE * m + DEFECT_NEG_INTERCEPT
                if not (frac <= max_pos or frac >= (1.0 - max_neg)):
                    ok = False
            keep[j] = ok
            if ok:
                n_keep += 1
                w_keep_sum += w

        # Safety guard: fallback to unfiltered if < min(2, n) kept
        min_req = 2 if n >= 2 else n
        use_filter = (n_keep >= min_req) and (w_keep_sum > 0.0)

        # Collect kept peaks
        m_cnt = n_keep if use_filter else n
        buf_m = np.empty(m_cnt, dtype=np.float32)
        buf_w = np.empty(m_cnt, dtype=np.float32)
        idx = 0
        do_aug = aug_flags[i]
        rng_state = np.uint64(aug_seed) ^ np.uint64((i + 1) * 0x9E3779B97F4A7C15)
        for j in range(n):
            if (not use_filter) or keep[j]:
                w = float(w_all[lo + j])
                if do_aug and m_cnt > 4:
                    # Fast xorshift64* for light intensity jitter + 10% dropout
                    rng_state ^= rng_state >> np.uint64(12)
                    rng_state ^= rng_state << np.uint64(25)
                    rng_state ^= rng_state >> np.uint64(27)
                    u = float((rng_state * np.uint64(2685821657736338717)) >> np.uint64(11)) * (1.0 / 9007199254740992.0)
                    if u < 0.10:
                        w = 0.0
                    else:
                        # jitter in [0.75, 1.30]
                        w *= 0.75 + 0.55 * u
                buf_m[idx] = np.float32(mz_all[lo + j])
                buf_w[idx] = np.float32(w)
                idx += 1

        # Select top-max_peaks by intensity
        order = np.argsort(-buf_w)
        k = m_cnt if m_cnt < max_peaks else max_peaks
        w_sum = 0.0
        for t in range(k):
            w_sum += float(buf_w[order[t]])
        if w_sum <= 0.0:
            # Fallback if augmentation zeroed everything
            w_sum = 1.0
        for t in range(k):
            oj = order[t]
            mt = buf_m[oj]
            wt = buf_w[oj] / np.float32(w_sum)
            nl = np.float32(pmz) - mt
            if nl < np.float32(-1.0):
                nl = np.float32(-1.0)
            elif nl > np.float32(2000.0):
                nl = np.float32(2000.0)
            p_mz[i, t] = mt
            p_nl[i, t] = nl
            p_int[i, t] = wt
            p_mask[i, t] = True

    return p_mz, p_nl, p_int, p_mask, out_pmz, out_neu, out_add, out_pol


def _lookup_morgan_packed(smiles_list: list[str], root: Path = ROOT) -> tuple[np.ndarray, np.ndarray]:
    """Load precomputed `(N, 32) uint64` Morgan2-2048 fingerprints + `(N,) int32` popcounts (ZERO RDKit)."""
    morgan_root = root / "data/cache/rdkit-2026.03.3/morgan2-2048"
    mc = FingerprintCache(morgan_root, _morgan_chunk, val_dtype=None)
    idx_arr, _, off_arr = mc.arrays()
    n = len(smiles_list)
    fp_out = np.zeros((n, 32), dtype=np.uint64)
    pop_out = np.zeros(n, dtype=np.int32)
    uniq = list(dict.fromkeys(s for s in smiles_list if s))
    if not uniq:
        return fp_out, pop_out
    found = mc.found(pl.Series("smiles", uniq, dtype=pl.String))
    if found.is_empty():
        return fp_out, pop_out
    f_rows = found["row"].to_numpy().astype(np.int64)
    f_smis = found["smiles"].to_list()
    n_u = len(f_rows)
    u_fp = np.zeros((n_u, 32), dtype=np.uint64)
    u_pop = (off_arr[f_rows + 1] - off_arr[f_rows]).astype(np.int32)
    for c0 in range(0, n_u, 32768):
        c1 = min(c0 + 32768, n_u)
        u_fp[c0:c1] = pack_morgan(idx_arr, off_arr, f_rows[c0:c1])
    s2u = {s: i for i, s in enumerate(f_smis)}
    for i, s in enumerate(smiles_list):
        ui = s2u.get(s)
        if ui is not None:
            fp_out[i] = u_fp[ui]
            pop_out[i] = u_pop[ui]
    return fp_out, pop_out


class _V4TrainData:
    """Strictly V4-clean 235k-owner dataset with cross-pol/cross-adduct/cross-CE & hard-Tanimoto sampling."""

    def __init__(self, root: Path = ROOT) -> None:
        t0 = time.monotonic()
        packed_dir = root / "data/tmp/iso_unified_20261124/switch-pack/packed"
        self.spectra = PackedSpectra.load(root / "data/e2s/kmine2/spectra")
        status = np.load(packed_dir / "status.npy", mmap_mode="r")

        # Adduct LUT from corpus spectra_store/adducts.txt
        adduct_txt = (root / "data/corpus/spectra_store/adducts.txt").read_text().splitlines()
        self.add_off_lut, self.add_pol_lut = adduct_neutral_offset_lut(adduct_txt)

        blocked_keys, blocked_owners, cs_spec_mask, v4_copy_scans, _ = _build_strict_v4_blocked(root)
        n_spec = len(self.spectra.kept)
        scan_ok = np.asarray(self.spectra.kept, dtype=np.bool_).copy()
        if cs_spec_mask is not None:
            m_len = min(n_spec, len(cs_spec_mask))
            scan_ok[:m_len] &= ~np.asarray(cs_spec_mask[:m_len], dtype=np.bool_)
        if v4_copy_scans is not None and len(v4_copy_scans) > 0:
            vc = v4_copy_scans[(v4_copy_scans >= 0) & (v4_copy_scans < n_spec)]
            scan_ok[vc] = False

        mols_pq = pq.read_table(root / "data/corpus/structures.parquet", columns=["mol_id", "key", "smiles"])
        m_ids_all = mols_pq["mol_id"].to_numpy()
        mid_to_key = dict(zip(m_ids_all.tolist(), mols_pq["key"].to_pylist(), strict=True))
        mid_to_smi = dict(zip(m_ids_all.tolist(), mols_pq["smiles"].to_pylist(), strict=True))
        del mols_pq, m_ids_all

        v4_members = pq.read_table(
            root / "data/tmp/omni_np_v4_20261125/corpus/members.parquet",
            columns=["mol_id", "row", "spectra"],
        )
        m_mids = v4_members["mol_id"].to_numpy()
        m_rows = v4_members["row"].to_numpy()
        m_sp_list = v4_members["spectra"].to_pylist()
        del v4_members

        dom_ids = np.asarray(self.spectra.domain_id, dtype=np.int64)
        add_ids = np.asarray(self.spectra.adduct_id, dtype=np.int32)
        chg_ids = np.asarray(self.spectra.charge, dtype=np.int32)
        w_map = dict(DOMAIN_REBALANCE_WEIGHTS)

        o_rows: list[int] = []
        o_mids: list[int] = []
        o_smis: list[str] = []
        o_scan_off: list[int] = [0]
        o_scans: list[int] = []
        o_scan_pol: list[int] = []
        o_scan_add: list[int] = []
        o_weights: list[float] = []
        n_multi_scan = 0
        n_xadd = 0
        n_xpol = 0

        for i in range(len(m_rows)):
            r = int(m_rows[i])
            if r < 0 or r >= len(status) or status[r] != 0:
                continue
            mid = int(m_mids[i])
            if mid in blocked_owners:
                continue
            key = mid_to_key.get(mid)
            if not key or key in blocked_keys:
                continue
            raw_ss = m_sp_list[i]
            if not raw_ss:
                continue
            clean_ss = [int(s) for s in raw_ss if 0 <= int(s) < n_spec and scan_ok[int(s)]]
            if not clean_ss:
                continue

            o_rows.append(r)
            o_mids.append(mid)
            o_smis.append(str(mid_to_smi.get(mid, "") or ""))
            pols_set = set()
            adds_set = set()
            for s in clean_ss:
                aid = int(add_ids[s])
                pol = int(self.add_pol_lut[aid]) if 0 <= aid < len(self.add_pol_lut) else (1 if chg_ids[s] > 0 else 2)
                o_scans.append(s)
                o_scan_pol.append(pol)
                o_scan_add.append(aid)
                pols_set.add(pol)
                adds_set.add(aid)
            o_scan_off.append(len(o_scans))

            if len(clean_ss) >= 2:
                n_multi_scan += 1
            if len(adds_set) >= 2:
                n_xadd += 1
            if 1 in pols_set and 2 in pols_set:
                n_xpol += 1

            did = int(dom_ids[clean_ss[0]])
            dom_name = DOMAINS[did] if 0 <= did < len(DOMAINS) else "other"
            wi = float(w_map.get(dom_name, 1.0))
            # Mildly upweight cross-polarity & cross-adduct owners so the model sees plenty of cross-ion pairs
            if 1 in pols_set and 2 in pols_set:
                wi *= 2.0
            elif len(adds_set) >= 2:
                wi *= 1.35
            o_weights.append(wi)

        del m_sp_list, mid_to_key, mid_to_smi
        self.owner_row = np.asarray(o_rows, dtype=np.int32)
        self.owner_mol_id = np.asarray(o_mids, dtype=np.int64)
        self.scan_off = np.asarray(o_scan_off, dtype=np.int64)
        self.scans = np.asarray(o_scans, dtype=np.int64)
        self.scan_pol = np.asarray(o_scan_pol, dtype=np.int8)
        self.scan_add = np.asarray(o_scan_add, dtype=np.int16)
        w_arr = np.asarray(o_weights, dtype=np.float64)
        self.sample_probs = w_arr / w_arr.sum()
        self.n_owners = len(self.owner_row)

        # Load Morgan2-2048 fingerprints (ZERO RDKit)
        self.owner_fp, self.owner_pop = _lookup_morgan_packed(o_smis, root)
        del o_smis

        # Load 36 MiB same-formula Tanimoto hard cache and map hard_rows -> owner_idx
        hard_dir = root / "data/cache/specuni_tanimoto_hard_v4_k24"
        h_owner_row = np.load(hard_dir / "owner_row.npy")
        h_rows = np.load(hard_dir / "hard_rows.npy")
        row_to_oidx = {int(r): idx for idx, r in enumerate(self.owner_row.tolist())}
        self.hard_oidx = np.full((self.n_owners, h_rows.shape[1]), -1, dtype=np.int32)
        self.hard_cnt = np.zeros(self.n_owners, dtype=np.int32)
        for i in range(len(h_owner_row)):
            oi = row_to_oidx.get(int(h_owner_row[i]), -1)
            if oi < 0:
                continue
            cnt = 0
            for j in range(h_rows.shape[1]):
                hr = int(h_rows[i, j])
                if hr < 0:
                    break
                hoi = row_to_oidx.get(hr, -1)
                if hoi >= 0 and hoi != oi:
                    self.hard_oidx[oi, cnt] = hoi
                    cnt += 1
            self.hard_cnt[oi] = cnt

        self.analog_oidx = np.full((self.n_owners, 16), -1, dtype=np.int32)
        self.analog_cnt = np.zeros(self.n_owners, dtype=np.int32)

        n_with_hard = int((self.hard_cnt > 0).sum())
        print(
            f"[train_data] loaded in {time.monotonic() - t0:.1f}s | owners={self.n_owners:,} scans={len(self.scans):,} | "
            f"multi_scan={n_multi_scan:,} xadd={n_xadd:,} xpol={n_xpol:,} with_hard_owner={n_with_hard:,}",
            flush=True,
        )

    @torch.no_grad()
    def mine_anymass_analogs_gpu(self, device: torch.device, k: int = 16, min_tan: float = 0.50) -> None:
        """Mine exact top-K ANY-MASS Morgan2-2048 structural analogs across all 235k V4-clean owners on GPU (~3s)."""
        t0 = time.monotonic()
        n = self.n_owners
        bit_masks = (torch.ones(64, device=device, dtype=torch.int64) << torch.arange(64, device=device, dtype=torch.int64))
        # Unpack all 235k fingerprints on GPU in FP16 (235k x 2048 x 2B = 963 MB VRAM)
        fp_all = torch.empty((n, 2048), device=device, dtype=torch.float16)
        for c0 in range(0, n, 16384):
            c1 = min(c0 + 16384, n)
            u64 = torch.from_numpy(self.owner_fp[c0:c1].view(np.int64)).to(device)
            fp_all[c0:c1] = ((u64.unsqueeze(-1) & bit_masks) != 0).reshape(c1 - c0, 2048).to(torch.float16)
        pop_all = torch.from_numpy(self.owner_pop.astype(np.float32)).to(device).clamp_min(1.0)
        fp_all_t = fp_all.T.contiguous()

        out_idx = np.full((n, k), -1, dtype=np.int32)
        out_cnt = np.zeros(n, dtype=np.int32)
        chunk = 2048
        for c0 in range(0, n, chunk):
            c1 = min(c0 + chunk, n)
            inter = torch.matmul(fp_all[c0:c1], fp_all_t).float()  # (chunk, N)
            denom = (pop_all[c0:c1].unsqueeze(1) + pop_all.unsqueeze(0) - inter).clamp_min(1.0)
            tan = inter / denom
            # Mask self
            ar = torch.arange(c1 - c0, device=device)
            tan[ar, ar + c0] = -1.0
            vals, idxs = torch.topk(tan, k=k, dim=-1, largest=True, sorted=True)
            v_np = vals.cpu().numpy()
            i_np = idxs.cpu().numpy().astype(np.int32)
            for j in range(c1 - c0):
                valid = v_np[j] >= min_tan
                cnt = int(valid.sum())
                if cnt > 0:
                    out_idx[c0 + j, :cnt] = i_np[j, :cnt]
                    out_cnt[c0 + j] = cnt

        del fp_all, fp_all_t, pop_all
        torch.cuda.empty_cache()
        self.analog_oidx = out_idx
        self.analog_cnt = out_cnt
        n_ge1 = int((out_cnt > 0).sum())
        print(
            f"[anymass_mine] mined top-{k} any-mass Tan>={min_tan} analogs for {n_ge1:,}/{n:,} owners in {time.monotonic() - t0:.1f}s",
            flush=True,
        )

    def sample_batch(
        self,
        rng: np.random.Generator,
        b_anchor: int = 256,
        b_hard: int = 128,
        max_peaks: int = 96,
    ) -> dict[str, np.ndarray]:
        """Sample `b_anchor` View-A + `b_anchor` View-B (same-mol cross-ion) + `b_hard` ANY-MASS analogs + `b_hard` same-formula hard rivals."""
        anchors = rng.choice(self.n_owners, size=b_anchor, replace=False, p=self.sample_probs)
        scans_q = np.empty(b_anchor, dtype=np.int64)
        scans_p = np.empty(b_anchor, dtype=np.int64)
        aug_q = np.zeros(b_anchor, dtype=np.bool_)
        aug_p = np.zeros(b_anchor, dtype=np.bool_)

        for i in range(b_anchor):
            oi = int(anchors[i])
            lo = int(self.scan_off[oi])
            hi = int(self.scan_off[oi + 1])
            n_s = hi - lo
            if n_s == 1:
                scans_q[i] = self.scans[lo]
                scans_p[i] = self.scans[lo]
                aug_p[i] = True
            else:
                q_pos = lo + int(rng.integers(0, n_s))
                scans_q[i] = self.scans[q_pos]
                q_pol = self.scan_pol[q_pos]
                q_add = self.scan_add[q_pos]
                best_p = -1
                if rng.random() < 0.85:
                    xpol_cands = [pos for pos in range(lo, hi) if self.scan_pol[pos] != q_pol]
                    if xpol_cands:
                        best_p = xpol_cands[int(rng.integers(0, len(xpol_cands)))]
                    else:
                        xadd_cands = [pos for pos in range(lo, hi) if self.scan_add[pos] != q_add]
                        if xadd_cands:
                            best_p = xadd_cands[int(rng.integers(0, len(xadd_cands)))]
                if best_p < 0:
                    off_p = int(rng.integers(0, n_s - 1))
                    best_p = lo + off_p + (1 if (lo + off_p) >= q_pos else 0)
                scans_p[i] = self.scans[best_p]

        # Sample ANY-MASS structural analogs (different mass, high Tanimoto >= 0.50!) + same-formula hard rivals (same mass, lower Tanimoto!)
        extra_owners: list[int] = []
        extra_scans: list[int] = []
        n_ana_target = b_hard
        for i in range(b_anchor):
            if len(extra_owners) >= n_ana_target:
                break
            oi = int(anchors[i])
            ac = int(self.analog_cnt[oi])
            if ac > 0:
                aoi = int(self.analog_oidx[oi, int(rng.integers(0, min(ac, 8)))])
                lo = int(self.scan_off[aoi])
                hi = int(self.scan_off[aoi + 1])
                extra_owners.append(aoi)
                extra_scans.append(int(self.scans[lo + int(rng.integers(0, hi - lo))]))

        n_total_target = 2 * b_hard
        for i in range(b_anchor):
            if len(extra_owners) >= n_total_target:
                break
            oi = int(anchors[i])
            hc = int(self.hard_cnt[oi])
            if hc > 0:
                hoi = int(self.hard_oidx[oi, int(rng.integers(0, min(hc, 8)))])
                lo = int(self.scan_off[hoi])
                hi = int(self.scan_off[hoi + 1])
                extra_owners.append(hoi)
                extra_scans.append(int(self.scans[lo + int(rng.integers(0, hi - lo))]))

        if len(extra_owners) < n_total_target:
            pad = rng.integers(0, self.n_owners, size=n_total_target - len(extra_owners))
            for hoi in pad.tolist():
                lo = int(self.scan_off[hoi])
                hi = int(self.scan_off[hoi + 1])
                extra_owners.append(hoi)
                extra_scans.append(int(self.scans[lo + int(rng.integers(0, hi - lo))]))

        extra_owners_arr = np.asarray(extra_owners, dtype=np.int64)
        all_scans = np.concatenate([scans_q, scans_p, np.asarray(extra_scans, dtype=np.int64)])
        all_owners = np.concatenate([anchors, anchors, extra_owners_arr])
        all_aug = np.concatenate([aug_q, aug_p, np.zeros(len(extra_owners), dtype=np.bool_)])

        p_mz, p_nl, p_int, p_mask, pmz, neu, add_id, pol_id = _tokenize_csr_denoise_abc(
            all_scans,
            self.spectra.off,
            self.spectra.mz,
            self.spectra.w,
            self.spectra.precursor_mz,
            self.spectra.adduct_id,
            self.spectra.charge,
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
            "mol_id": self.owner_mol_id[all_owners],
            "fp": self.owner_fp[all_owners],
            "pop": self.owner_pop[all_owners],
        }


def _gpu_tanimoto_matrix(
    fp_u64: torch.Tensor,
    pop: torch.Tensor,
    mol_id: torch.Tensor,
    bit_masks: torch.Tensor,
) -> torch.Tensor:
    """Exact pairwise Morgan2-2048 Tanimoto matrix on GPU in <0.05ms (`(N, N)` float32)."""
    # fp_u64: (N, 32) int64 (view of uint64), bit_masks: (64,) int64
    bits = ((fp_u64.unsqueeze(-1) & bit_masks) != 0).reshape(fp_u64.shape[0], 2048).to(torch.float32)
    inter = bits @ bits.T  # (N, N)
    p = pop.to(torch.float32)
    denom = (p.unsqueeze(1) + p.unsqueeze(0) - inter).clamp_min(1.0)
    tan = (inter / denom).clamp(0.0, 1.0)
    same_mol = mol_id.unsqueeze(1) == mol_id.unsqueeze(0)
    tan = torch.where(same_mol, torch.ones_like(tan), tan)
    return tan


def _compute_loss(
    z: torch.Tensor,
    logit_scale: torch.Tensor,
    tan: torch.Tensor,
    mol_id: torch.Tensor,
    b_anchor: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Tanimoto-Supervised InfoNCE + Tail-Weighted Cosine Regression + Listwise Tanimoto-KL."""
    n = z.shape[0]
    sim = z @ z.T  # (N, N) in [-1, 1]

    # 1. Symmetrized cross-view InfoNCE between View A (0..B) and View B (B..2B)
    z_q = z[:b_anchor]
    z_p = z[b_anchor : 2 * b_anchor]
    logits_qp = (z_q @ z_p.T) * logit_scale
    labels = torch.arange(b_anchor, device=z.device)
    l_nce = 0.5 * (F.cross_entropy(logits_qp, labels) + F.cross_entropy(logits_qp.T, labels))

    # 2. Tail-weighted SmoothL1 cosine regression to exact Morgan2-2048 Tanimoto
    eye = torch.eye(n, device=z.device, dtype=torch.bool)
    off = ~eye
    s_off = sim[off]
    t_off = tan[off]
    w_off = 1.0 + 4.0 * (t_off >= 0.40).float() + 8.0 * (t_off >= 0.70).float()
    l_reg = (w_off * F.smooth_l1_loss(s_off, t_off, beta=0.05, reduction="none")).mean()

    # 3. Listwise Tanimoto-KL ranking loss over all j != i
    s_masked = sim.masked_fill(eye, -1e4)
    t_masked = tan.masked_fill(eye, -1e4)
    p_tgt = F.softmax(t_masked / 0.12, dim=-1)
    log_p_pred = F.log_softmax(s_masked / 0.12, dim=-1)
    l_kl = F.kl_div(log_p_pred, p_tgt, reduction="batchmean")

    loss = 1.0 * l_nce + 3.0 * l_reg + 1.0 * l_kl
    return loss, {
        "loss": float(loss.item()),
        "nce": float(l_nce.item()),
        "reg": float(l_reg.item()),
        "kl": float(l_kl.item()),
        "scale": float(logit_scale.item()),
    }


@torch.no_grad()
def _encode_store_rows(
    model: torch.nn.Module,
    store: SpectrumStore,
    rows: np.ndarray,
    add_off_lut: np.ndarray,
    add_pol_lut: np.ndarray,
    device: torch.device,
    *,
    max_peaks: int = 96,
    batch_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode arbitrary rows of a `SpectrumStore` into `(z_all, gate_all)` on CPU (float16 / float32)."""
    n = len(rows)
    d = model.cfg.d_model if hasattr(model, "cfg") else 256
    z_out = torch.empty((n, d), dtype=torch.float16)
    g_out = torch.empty(n, dtype=torch.float32)

    off = store.peak_off
    mz_all = store.mz
    w_all = store.intensity
    pmz_all = store.precursor_mz
    add_all = store.meta["adduct_id"].to_numpy().astype(np.int32)
    mode_arr = store.meta["mode"].to_numpy()
    chg_all = np.where(mode_arr == "positive", 1, np.where(mode_arr == "negative", -1, 0)).astype(np.int32)
    no_aug = np.zeros(batch_size, dtype=np.bool_)
    accepts_ce = bool(getattr(model, "accepts_ce", False))
    ce_all = extract_mean_ce_ev(store.ce) if (accepts_ce and getattr(store, "ce", None) is not None) else None

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sl = rows[start:end].astype(np.int64, copy=False)
        p_mz, p_nl, p_int, p_mask, pmz, neu, add_id, pol_id = _tokenize_csr_denoise_abc(
            sl,
            off,
            mz_all,
            w_all,
            pmz_all,
            add_all,
            chg_all,
            add_off_lut,
            add_pol_lut,
            max_peaks,
            no_aug[: len(sl)],
            np.int64(0),
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            fwd_args = (
                torch.from_numpy(p_mz).to(device, non_blocking=True),
                torch.from_numpy(p_nl).to(device, non_blocking=True),
                torch.from_numpy(p_int).to(device, non_blocking=True),
                torch.from_numpy(p_mask).to(device, non_blocking=True),
                torch.from_numpy(pmz).to(device, non_blocking=True),
                torch.from_numpy(neu).to(device, non_blocking=True),
                torch.from_numpy(add_id).to(device, non_blocking=True),
                torch.from_numpy(pol_id).to(device, non_blocking=True),
            )
            if accepts_ce:
                ce_b = ce_all[sl] if ce_all is not None else np.zeros(len(sl), dtype=np.float32)
                z_b, g_b = model(*fwd_args, ce=torch.from_numpy(ce_b).to(device, non_blocking=True))
            else:
                z_b, g_b = model(*fwd_args)
        z_out[start:end] = z_b.to(torch.float16).cpu()
        g_out[start:end] = g_b.float().cpu()
    return z_out, g_out


def _build_library_index(
    model: torch.nn.Module,
    store: SpectrumStore,
    structures: pl.DataFrame,
    device: torch.device,
    *,
    max_peaks: int = 96,
    max_scans_per_key: int = 8,
    exclude_rows: np.ndarray | None = None,
) -> dict:
    """Encode all high-res library keys -> `(z_key, key_arr, smiles_arr, has_pos, has_neg, lib_set_per_key)`."""
    t0 = time.monotonic()
    adducts = (store.path / "adducts.txt").read_text().splitlines()
    add_off_lut, add_pol_lut = adduct_neutral_offset_lut(adducts)

    struct_clean = (
        structures.select(
            pl.col("mol_id").cast(pl.Int64),
            pl.col("key").cast(pl.String),
            pl.col("smiles").cast(pl.String),
        )
        .filter(pl.col("key").is_not_null() & (pl.col("key").str.len_bytes() == 14))
    )
    meta = (
        store.meta.with_row_index("lib_row")
        .with_columns(pl.col("lib_row").cast(pl.Int64), pl.col("mol_id").cast(pl.Int64))
        .filter(
            pl.col("high_res").fill_null(False)
            & (pl.col("n_peaks") >= 2)
            & (pl.col("adduct_id") >= 0)
            & pl.col("precursor_mz").is_finite()
            & (pl.col("precursor_mz") > 0.0)
        )
    )
    if exclude_rows is not None and len(exclude_rows) > 0:
        meta = meta.filter(~pl.col("lib_row").is_in(pl.Series(exclude_rows, dtype=pl.Int64).implode()))
    meta = meta.join(struct_clean, on="mol_id", how="inner")

    # Cap to at most `max_scans_per_key` diverse scans per key (preferring diverse mode/adduct, highest n_peaks)
    meta_sel = (
        meta.sort(["key", "mode", "adduct", "n_peaks"], descending=[False, False, False, True])
        .with_columns(pl.int_range(0, pl.len()).over("key").alias("_rk"))
        .filter(pl.col("_rk") < max_scans_per_key)
    )
    key_df = (
        meta_sel.group_by("key", maintain_order=True)
        .agg(
            pl.col("smiles").first().alias("smiles"),
            (pl.col("mode") == "positive").any().alias("has_pos"),
            (pl.col("mode") == "negative").any().alias("has_neg"),
            pl.col("lib").unique().alias("libs"),
        )
        .with_row_index("key_idx")
    )
    meta_sel = meta_sel.join(key_df.select("key", "key_idx"), on="key", how="inner")

    rows = meta_sel["lib_row"].to_numpy()
    kidx = meta_sel["key_idx"].to_numpy().astype(np.int64)
    z_scans, g_scans = _encode_store_rows(model, store, rows, add_off_lut, add_pol_lut, device, max_peaks=max_peaks)

    z_key = pool_bag_embeddings(
        z_scans.to(device, dtype=torch.float32),
        g_scans.to(device),
        torch.from_numpy(kidx).to(device),
        n_bags=key_df.height,
    ).to(torch.float16)

    keys_arr = key_df["key"].to_list()
    smis_arr = key_df["smiles"].to_list()
    fp_key, pop_key = _lookup_morgan_packed(smis_arr, ROOT)

    print(
        f"[lib_index {store.path.parent.name}] encoded {len(rows):,} scans -> {key_df.height:,} keys in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {
        "z": z_key,  # (L, 256) float16 on GPU
        "keys": keys_arr,
        "key_to_idx": {k: i for i, k in enumerate(keys_arr)},
        "fp": fp_key,
        "pop": pop_key,
        "has_pos": key_df["has_pos"].to_numpy(),
        "has_neg": key_df["has_neg"].to_numpy(),
        "libs": key_df["libs"].to_list(),
    }


def _tanimoto_to_list(
    q_fp: np.ndarray,
    q_pop: int,
    cand_idxs: list[int],
    lib_fp: np.ndarray,
    lib_pop: np.ndarray,
) -> np.ndarray:
    """Exact Morgan2-2048 Tanimoto between one query and a list of library indices."""
    if not cand_idxs or q_pop <= 0:
        return np.zeros(len(cand_idxs), dtype=np.float32)
    c_fp = lib_fp[cand_idxs]
    c_pop = lib_pop[cand_idxs]
    inter = np.bitwise_count(c_fp & q_fp).sum(axis=1).astype(np.float32)
    denom = np.maximum(1.0, float(q_pop) + c_pop.astype(np.float32) - inter)
    return inter / denom


def _eval_panel_retrieval(
    panel_name: str,
    bags: pl.DataFrame,
    q_store: SpectrumStore,
    model: torch.nn.Module,
    lib_idx: dict,
    flash_donors: dict[int, tuple[list[str], list[float]]],
    device: torch.device,
    *,
    max_peaks: int = 96,
    exclude_own_key_for_c1: bool = False,
    swapguard: bool = False,
) -> dict:
    """Head-to-head Recall@25 evaluation of SpecEmbed-ANN vs FlashEntropySearch vs Union on one panel."""
    adducts = (q_store.path / "adducts.txt").read_text().splitlines()
    add_off_lut, add_pol_lut = adduct_neutral_offset_lut(adducts)

    n_q = bags.height
    bag_ids = bags["bag_id"].to_list()
    truth_keys = bags["truth_key"].to_list()
    truth_smis = bags["truth_smiles"].to_list()
    masses = bags["mass"].to_numpy().astype(np.float64)
    spectra_lists = bags["spectra"].to_list()

    if swapguard:
        # Permute spectra across queries by shift +137
        spectra_lists = [spectra_lists[(i + 137) % n_q] for i in range(n_q)]

    # Flatten query scans & track per-query slice flags (has [M+Na]+, negative-only)
    q_rows_flat: list[int] = []
    q_bidx_flat: list[int] = []
    q_has_na = np.zeros(n_q, dtype=np.bool_)
    q_is_neg = np.zeros(n_q, dtype=np.bool_)
    q_libs: list[set[str]] = []

    q_adducts = q_store.meta["adduct"].to_list()
    q_modes = q_store.meta["mode"].to_list()
    q_lib_col = q_store.meta["lib"].to_list() if "lib" in q_store.meta.columns else [None] * len(q_store)

    for i, sl in enumerate(spectra_lists):
        modes_i = set()
        libs_i = set()
        for r in sl:
            r_i = int(r)
            q_rows_flat.append(r_i)
            q_bidx_flat.append(i)
            if q_adducts[r_i] == "[M+Na]+":
                q_has_na[i] = True
            modes_i.add(q_modes[r_i])
            if q_lib_col[r_i]:
                libs_i.add(str(q_lib_col[r_i]))
        if "negative" in modes_i and "positive" not in modes_i:
            q_is_neg[i] = True
        q_libs.append(libs_i)

    z_q_scans, g_q_scans = _encode_store_rows(
        model,
        q_store,
        np.asarray(q_rows_flat, dtype=np.int64),
        add_off_lut,
        add_pol_lut,
        device,
        max_peaks=max_peaks,
    )
    z_q = pool_bag_embeddings(
        z_q_scans.to(device, dtype=torch.float32),
        g_q_scans.to(device),
        torch.tensor(q_bidx_flat, device=device, dtype=torch.long),
        n_bags=n_q,
    ).to(torch.float16)

    # Retrieve top-64 from SpecEmbed-ANN so after excluding same-lib/own-mol if needed we still have >=32
    se_idx, se_sims = search_specembed_ann(z_q, lib_idx["z"], top_k=64)

    q_fp, q_pop = _lookup_morgan_packed(truth_smis, ROOT)
    lib_keys = lib_idx["keys"]
    k2i = lib_idx["key_to_idx"]
    lib_fp = lib_idx["fp"]
    lib_pop = lib_idx["pop"]

    # Build filtered SpecEmbed top-32 and Union top-25 per query
    se_keys_list: list[list[str]] = []
    se_sims_list: list[list[float]] = []
    fl_keys_list: list[list[str]] = []
    fl_sims_list: list[list[float]] = []

    for i in range(n_q):
        bid = int(bag_ids[i])
        tk = truth_keys[i]
        sk: list[str] = []
        ss: list[float] = []
        for idx_l, s_val in zip(se_idx[i].tolist(), se_sims[i].tolist(), strict=True):
            lk = lib_keys[idx_l]
            if exclude_own_key_for_c1 and lk == tk:
                continue
            sk.append(lk)
            ss.append(float(s_val))
            if len(sk) >= 32:
                break
        se_keys_list.append(sk)
        se_sims_list.append(ss)

        fk, fs = flash_donors.get(bid, ([], []))
        if exclude_own_key_for_c1:
            pairs_f = [(k, s) for k, s in zip(fk, fs, strict=True) if k != tk]
            fk = [k for k, _ in pairs_f]
            fs = [s for _, s in pairs_f]
        fl_keys_list.append(fk[:25])
        fl_sims_list.append(fs[:25])

    union_keys_list = merge_union_rankings(
        se_keys_list, se_sims_list, fl_keys_list, fl_sims_list, se_top=32, fl_top=16, out_top=25
    )

    # Identify cross-polarity-only C1 queries (query is neg-only, library key has pos-only, or vice versa)
    q_xpol_slice = np.zeros(n_q, dtype=np.bool_)
    for i in range(n_q):
        if q_is_neg[i]:
            q_xpol_slice[i] = True

    slices = {
        "all": np.ones(n_q, dtype=np.bool_),
        "heavy_gt500": masses > 500.0,
        "xadd_MNa": q_has_na,
        "xpol_neg": q_xpol_slice,
    }

    def _score_method(keys_per_q: list[list[str]], sims_per_q: list[list[float]] | None = None) -> dict:
        c1_hit = np.zeros(n_q, dtype=np.bool_)
        t85_hit = np.zeros(n_q, dtype=np.bool_)
        t70_hit = np.zeros(n_q, dtype=np.bool_)
        top1_ge85 = np.zeros(n_q, dtype=np.bool_)
        for i in range(n_q):
            ks = keys_per_q[i][:25]
            tk = truth_keys[i]
            if tk in ks:
                c1_hit[i] = True
            c_idxs = [k2i[k] for k in ks if k in k2i]
            if c_idxs:
                tans = _tanimoto_to_list(q_fp[i], int(q_pop[i]), c_idxs, lib_fp, lib_pop)
                m_tan = float(tans.max()) if len(tans) else 0.0
                if m_tan >= 0.85 or c1_hit[i]:
                    t85_hit[i] = True
                if m_tan >= 0.70 or c1_hit[i]:
                    t70_hit[i] = True
            if sims_per_q is not None and sims_per_q[i]:
                top1_ge85[i] = sims_per_q[i][0] >= 0.85

        res = {}
        for sname, mask in slices.items():
            cnt = int(mask.sum())
            if cnt == 0:
                res[sname] = {"n": 0, "c1_r25": 0.0, "t85_r25": 0.0, "t70_r25": 0.0}
                continue
            res[sname] = {
                "n": cnt,
                "c1_r25": round(100.0 * float(c1_hit[mask].mean()), 2),
                "t85_r25": round(100.0 * float(t85_hit[mask].mean()), 2),
                "t70_r25": round(100.0 * float(t70_hit[mask].mean()), 2),
            }
        if sims_per_q is not None:
            res["top1_sim_ge85_pct"] = round(100.0 * float(top1_ge85.mean()), 2)
        return res

    return {
        "panel": panel_name,
        "n_queries": n_q,
        "flash": _score_method(fl_keys_list, fl_sims_list),
        "specembed": _score_method(se_keys_list, se_sims_list),
        "union": _score_method(union_keys_list),
    }


def _score_test_c1_peakformer_gpu(device: torch.device) -> list[dict]:
    """Run fast GPU C1PeakFormer hit-count check on 400q competition/test for corpus vs library_gnps (Part 1)."""
    ck = torch.load(RUNS / "c1_matcher/peakformer_v1/best.pt", map_location="cpu", weights_only=False)
    pf_cfg = C1PeakFormerConfig(**ck["cfg"])
    pf_model = C1PeakFormer(pf_cfg).to(device)
    pf_model.load_state_dict(ck["state_dict"], strict=True)
    pf_model.eval()

    test_q = pl.read_parquet(DATA / "test/queries.parquet")
    test_store = SpectrumStore(DATA / "test/spectra_store")
    qmeta = test_store.meta.with_row_index("query_row").select(
        pl.col("query_row").cast(pl.Int64),
        pl.col("mode").alias("q_mode"),
        pl.col("adduct").cast(pl.String).alias("q_adduct"),
        pl.col("precursor_mz").cast(pl.Float64).alias("q_prec"),
    )
    q_df = (
        test_q.select(pl.col("mol_id").cast(pl.Int64).alias("bag_id"), "spectra")
        .explode("spectra", empty_as_null=False)
        .rename({"spectra": "query_row"})
        .with_columns(pl.col("query_row").cast(pl.Int64))
        .join(qmeta, on="query_row", how="left")
        .filter(pl.col("q_prec").is_finite() & (pl.col("q_prec") > 0.0))
    )

    out = []
    for ref_name, store_p, struct_p in [
        ("corpus_268k", DATA / "corpus/spectra_store", DATA / "corpus/structures.parquet"),
        ("library_gnps_404k", DATA / "library_gnps/spectra_store", DATA / "library_gnps/structures.parquet"),
    ]:
        rstore = SpectrumStore(store_p)
        rstruct = pl.read_parquet(struct_p, columns=["mol_id", "key"]).filter(
            pl.col("key").is_not_null() & (pl.col("key").str.len_bytes() == 14)
        )
        rmeta = (
            rstore.meta.with_row_index("lib_row")
            .with_columns(pl.col("lib_row").cast(pl.Int64), pl.col("mol_id").cast(pl.Int64))
            .filter(
                pl.col("high_res").fill_null(False)
                & (pl.col("n_peaks") >= 2)
                & (pl.col("adduct_id") >= 0)
                & pl.col("precursor_mz").is_finite()
                & (pl.col("precursor_mz") > 0.0)
            )
            .join(rstruct, on="mol_id", how="inner")
            .select("key", pl.col("mode").alias("r_mode"), pl.col("adduct").cast(pl.String).alias("r_adduct"), "lib_row", pl.col("precursor_mz").cast(pl.Float64).alias("r_prec"))
        )
        ad_offsets = _adduct_neutral_offsets(pl.concat([q_df["q_adduct"], rmeta["r_adduct"]]))
        q_v = q_df.with_columns(
            q_neu=pl.col("q_prec") + pl.col("q_adduct").replace_strict(ad_offsets, default=None, return_dtype=pl.Float64)
        ).filter(pl.col("q_neu").is_not_null())
        r_v = rmeta.with_columns(
            r_neu=pl.col("r_prec") + pl.col("r_adduct").replace_strict(ad_offsets, default=None, return_dtype=pl.Float64)
        ).filter(pl.col("r_neu").is_not_null()).sort("r_neu")

        r_neu = r_v["r_neu"].to_numpy()
        r_lrow = r_v["lib_row"].to_numpy()
        r_key = r_v["key"].to_numpy()
        r_mode = r_v["r_mode"].to_numpy()

        q_bag = q_v["bag_id"].to_numpy()
        q_row = q_v["query_row"].to_numpy()
        q_neu = q_v["q_neu"].to_numpy()
        q_mode = q_v["q_mode"].to_numpy()

        # Tight 0.005 Da (~10 ppm) neutral-mass window for fast exact C1PeakFormer audit on 400q test
        tol = 0.005
        los = np.searchsorted(r_neu, q_neu - tol, side="left")
        his = np.searchsorted(r_neu, q_neu + tol, side="right")

        for xpol in (False, True):
            bs, qs, ls, ks = [], [], [], []
            for i in range(len(q_neu)):
                lo, hi = int(los[i]), int(his[i])
                if hi <= lo:
                    continue
                sl_l = r_lrow[lo:hi]
                sl_k = r_key[lo:hi]
                if not xpol:
                    ok = r_mode[lo:hi] == q_mode[i]
                    sl_l = sl_l[ok]
                    sl_k = sl_k[ok]
                if len(sl_l) == 0:
                    continue
                bs.append(np.full(len(sl_l), q_bag[i], dtype=np.int64))
                qs.append(np.full(len(sl_l), q_row[i], dtype=np.int64))
                ls.append(sl_l)
                ks.append(sl_k)
            pairs = pl.DataFrame(
                {
                    "bag_id": np.concatenate(bs) if bs else np.zeros(0, dtype=np.int64),
                    "key": np.concatenate(ks) if ks else np.array([], dtype=object),
                    "query_row": np.concatenate(qs) if qs else np.zeros(0, dtype=np.int64),
                    "lib_row": np.concatenate(ls) if ls else np.zeros(0, dtype=np.int64),
                }
            ).unique()
            ckeys = pairs.select("bag_id", "key").unique().sort(["bag_id", "key"]).with_row_index("row").with_columns(
                pl.col("row").cast(pl.Int64)
            )
            pairs = pairs.join(ckeys, on=["bag_id", "key"], how="inner").select("bag_id", "row", "key", "query_row", "lib_row")
            t0 = time.monotonic()
            sc = score_candidate_pairs_peakformer(pairs, test_store, rstore, pf_model, device, m_max=DEFAULT_M_MAX)
            dt = time.monotonic() - t0
            h80 = sc.filter((pl.col("c1_prob") >= 0.80) & (pl.col("c1_max_n_matched") >= 2))
            h90 = sc.filter((pl.col("c1_prob") >= 0.90) & (pl.col("c1_max_n_matched") >= 2))
            h95 = sc.filter((pl.col("c1_prob") >= 0.95) & (pl.col("c1_max_n_matched") >= 2))
            rec = {
                "ref": ref_name,
                "allow_cross_polarity": xpol,
                "tol_da": tol,
                "n_cand_bags": int(ckeys["bag_id"].n_unique()),
                "n_cand_keys": int(ckeys.height),
                "n_pairs": int(pairs.height),
                "pf_hits_p80_bags": int(h80["bag_id"].n_unique()),
                "pf_hits_p90_bags": int(h90["bag_id"].n_unique()),
                "pf_hits_p95_bags": int(h95["bag_id"].n_unique()),
                "pf_score_s": round(dt, 2),
            }
            out.append(rec)
            print(
                f"  [test_pf] {ref_name:18s} xpol={str(xpol):5s} | cand_bags={rec['n_cand_bags']}/400 pairs={rec['n_pairs']:,} | "
                f"PF p>=0.80: {rec['pf_hits_p80_bags']}/400 | p>=0.90: {rec['pf_hits_p90_bags']}/400 | p>=0.95: {rec['pf_hits_p95_bags']}/400 ({dt:.1f}s)",
                flush=True,
            )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--b-anchor", type=int, default=256)
    ap.add_argument("--b-hard", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ckpt-dir", type=Path, default=RUNS / "analogs/specembed_ann_v1")
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/specembed_ann_v1_20261201")
    args = ap.parse_args()

    t_all = time.monotonic()
    n_threads = max(1, min(4, grant()))
    torch.set_num_threads(n_threads)
    os.environ["NUMBA_NUM_THREADS"] = str(n_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[specembed_ann_v1] device={device} threads={n_threads} steps={args.steps}", flush=True)

    # 1. Load V4-clean training data + mine ANY-MASS structural analogs on GPU (~3s)
    train_data = _V4TrainData(ROOT)
    if device.type == "cuda":
        train_data.mine_anymass_analogs_gpu(device, k=16, min_tan=0.50)

    # 2. Build model & compile
    cfg = SpecEmbedConfig()
    model = SpecEmbedEncoder(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] SpecEmbedEncoder n_params={n_params:,}", flush=True)

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    compiled = torch.compile(model) if device.type == "cuda" else model
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, fused=(device.type == "cuda"))
    warmup = min(300, args.steps // 10)
    bit_masks = (torch.ones(64, device=device, dtype=torch.int64) << torch.arange(64, device=device, dtype=torch.int64))

    # 3. Train loop
    t_tr = time.monotonic()
    log_every = max(500, args.steps // 16)
    acc = {"loss": 0.0, "nce": 0.0, "reg": 0.0, "kl": 0.0}
    n_acc = 0

    for step in range(1, args.steps + 1):
        if step <= warmup:
            lr_now = args.lr * (step / max(1, warmup))
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        batch = train_data.sample_batch(rng, b_anchor=args.b_anchor, b_hard=args.b_hard, max_peaks=cfg.max_peaks)
        p_mz = torch.from_numpy(batch["p_mz"]).to(device, non_blocking=True)
        p_nl = torch.from_numpy(batch["p_nl"]).to(device, non_blocking=True)
        p_int = torch.from_numpy(batch["p_int"]).to(device, non_blocking=True)
        p_mask = torch.from_numpy(batch["p_mask"]).to(device, non_blocking=True)
        pmz = torch.from_numpy(batch["pmz"]).to(device, non_blocking=True)
        neu = torch.from_numpy(batch["neutral_mass"]).to(device, non_blocking=True)
        add_id = torch.from_numpy(batch["adduct_id"]).to(device, non_blocking=True)
        pol_id = torch.from_numpy(batch["polarity_id"]).to(device, non_blocking=True)
        mol_id = torch.from_numpy(batch["mol_id"]).to(device, non_blocking=True)
        fp_u64 = torch.from_numpy(batch["fp"].view(np.int64)).to(device, non_blocking=True)
        pop = torch.from_numpy(batch["pop"]).to(device, non_blocking=True)

        tan = _gpu_tanimoto_matrix(fp_u64, pop, mol_id, bit_masks)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            z, _ = compiled(p_mz, p_nl, p_int, p_mask, pmz, neu, add_id, pol_id)
            loss, stats = _compute_loss(z, model.logit_scale, tan, mol_id, args.b_anchor)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        # EMA update
        ema_decay = 0.995 if step > warmup else 0.98
        with torch.no_grad():
            for ep, mp in zip(ema.parameters(), model.parameters(), strict=True):
                ep.lerp_(mp, 1.0 - ema_decay)

        for k in acc:
            acc[k] += stats[k]
        n_acc += 1
        if step % log_every == 0 or step == args.steps:
            dt = time.monotonic() - t_tr
            ms = 1000.0 * dt / step
            print(
                f"  step {step:5d}/{args.steps} ({ms:5.1f} ms/step) | lr={lr_now:.2e} | "
                f"loss={acc['loss']/n_acc:.4f} nce={acc['nce']/n_acc:.4f} reg={acc['reg']/n_acc:.4f} kl={acc['kl']/n_acc:.4f} scale={stats['scale']:.1f}",
                flush=True,
            )
            acc = {k: 0.0 for k in acc}
            n_acc = 0

    train_s = time.monotonic() - t_tr
    train_peak_gib = float(torch.cuda.max_memory_allocated(device)) / (1024**3) if device.type == "cuda" else 0.0
    ckpt_path = args.ckpt_dir / "best.pt"
    torch.save(
        {
            "cfg": cfg.to_dict(),
            "state_dict": {k: v.cpu().clone() for k, v in ema.state_dict().items()},
            "n_params": n_params,
            "steps": args.steps,
            "train_s": round(train_s, 2),
        },
        ckpt_path,
    )
    print(f"[train] done in {train_s:.1f}s | peak_vram={train_peak_gib:.2f} GiB | saved {ckpt_path}", flush=True)

    # Free training state before library encoding + eval
    del train_data, opt, compiled, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    eval_model = torch.compile(ema) if device.type == "cuda" else ema

    # 4. Encode FULL corpus (268k) and library_gnps (404k), excluding ONLY W1's exact 6,759 query spectra
    # (training was strictly V4-embargoed against all 77k blocked keys & 477k copy scans; at eval time the reference
    # library must retain all legal non-self library structures just like FlashEntropySearch!)
    w1_all_bags = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/w1/bags.parquet", columns=["spectra"])
    w1_own_rows = np.unique(w1_all_bags["spectra"].explode().drop_nulls().to_numpy().astype(np.int64))
    print(f"[eval_lib] excluding {len(w1_own_rows):,} exact W1 query scan rows from reference indexes", flush=True)

    corp_store = SpectrumStore(DATA / "corpus/spectra_store")
    corp_struct = pl.read_parquet(DATA / "corpus/structures.parquet", columns=["mol_id", "key", "smiles"])
    lib_corp = _build_library_index(eval_model, corp_store, corp_struct, device, max_peaks=cfg.max_peaks, exclude_rows=w1_own_rows)

    gnps_store = SpectrumStore(DATA / "library_gnps/spectra_store")
    gnps_struct = pl.read_parquet(DATA / "library_gnps/structures.parquet", columns=["mol_id", "key", "smiles"])
    lib_gnps = _build_library_index(eval_model, gnps_store, gnps_struct, device, max_peaks=cfg.max_peaks, exclude_rows=w1_own_rows)

    # 5. Measure GPU retrieval latency: 400 competition test queries vs 404k library embeddings
    test_q = pl.read_parquet(DATA / "test/queries.parquet")
    test_store = SpectrumStore(DATA / "test/spectra_store")
    t_add = (test_store.path / "adducts.txt").read_text().splitlines()
    t_off, t_pol = adduct_neutral_offset_lut(t_add)
    t_rows, t_bidx = [], []
    for i, sl in enumerate(test_q["spectra"].to_list()):
        for r in sl:
            t_rows.append(int(r))
            t_bidx.append(i)
    z_ts, g_ts = _encode_store_rows(eval_model, test_store, np.asarray(t_rows, dtype=np.int64), t_off, t_pol, device, max_peaks=cfg.max_peaks)
    z_test = pool_bag_embeddings(
        z_ts.to(device, dtype=torch.float32),
        g_ts.to(device),
        torch.tensor(t_bidx, device=device, dtype=torch.long),
        n_bags=test_q.height,
    ).to(torch.float16)

    # Warmup + 50 timed GPU retrievals (400q vs 404k)
    z_lib_t = lib_gnps["z"].T.contiguous()
    for _ in range(5):
        _ = torch.topk(torch.matmul(z_test, z_lib_t), k=32, dim=-1)
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(50):
        t0 = time.perf_counter()
        vals, idx = torch.topk(torch.matmul(z_test, z_lib_t), k=32, dim=-1)
        torch.cuda.synchronize()
        times_ms.append(1000.0 * (time.perf_counter() - t0))
    lat_med_ms = float(np.median(times_ms))
    lat_p95_ms = float(np.percentile(times_ms, 95))
    print(f"[latency] 400q vs {lib_gnps['z'].shape[0]:,} library_gnps embeddings: median={lat_med_ms:.2f} ms, p95={lat_p95_ms:.2f} ms", flush=True)

    # 6. Load precomputed V4-clean FlashEntropySearch donors for H1, NP500, W1
    def _load_donors_by_bag(path: Path) -> dict[int, tuple[list[str], list[float]]]:
        df = pl.read_parquet(path, columns=["bag_id", "key", "sim", "rank"]).sort(["bag_id", "rank"])
        out: dict[int, tuple[list[str], list[float]]] = {}
        for bid, grp in df.group_by("bag_id", maintain_order=True):
            out[int(bid[0])] = (grp["key"].to_list(), [float(x) for x in grp["sim"].to_list()])
        return out

    h1_bags = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet").filter(pl.col("variant") == "primary")
    h1_qstore = SpectrumStore(DATA / "tmp/lead/h1e2e/run/tree/data/test/spectra_store")
    h1_flash = _load_donors_by_bag(DATA / "tmp/iso_rag_20261125/wide-donors/h1-k128-input/donors.parquet")

    np_bags = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet").filter(pl.col("variant") == "primary")
    np_qstore = SpectrumStore(DATA / "bench/np-series/input-v1/input/spectra_store")
    np_flash = _load_donors_by_bag(DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input/donors.parquet")

    from scripts.w1_autopsy.inputs import load as load_w1_pack

    w1_pack = load_w1_pack(DATA, include_v3=False)
    strict_bids = w1_pack.queries.filter("guarded").select("bag_id")
    w1_bags = pl.read_parquet(DATA / "tmp/iso_unified_20261124/eval/w1/bags.parquet").join(strict_bids, on="bag_id", how="semi")
    # Attach truth_smiles (and mass if absent) to w1_bags from splits/queries.parquet
    w1_q_cols = ["key", "smiles"] + ([] if "mass" in w1_bags.columns else ["mass"])
    w1_q_smi = pl.read_parquet(DATA / "splits/queries.parquet", columns=w1_q_cols).unique("key")
    w1_bags = w1_bags.join(w1_q_smi.rename({"key": "truth_key", "smiles": "truth_smiles"}), on="truth_key", how="left")

    # W1 FlashEntropySearch donors from data/eval/analogs.parquet mapped to bag_id & key
    m2k = dict(zip(corp_struct["mol_id"].to_list(), corp_struct["key"].to_list(), strict=True))
    w1_qid_to_bid = dict(zip(w1_bags["qid"].to_list(), w1_bags["bag_id"].to_list(), strict=True))
    w1_ana = pl.read_parquet(DATA / "eval/analogs.parquet").sort(["qid", "sim"], descending=[False, True])
    w1_flash: dict[int, tuple[list[str], list[float]]] = {}
    for qid_t, grp in w1_ana.group_by("qid", maintain_order=True):
        bid = w1_qid_to_bid.get(int(qid_t[0]))
        if bid is None:
            continue
        ks = [m2k[m] for m in grp["mol_id"].to_list() if m in m2k]
        ss = [float(s) for m, s in zip(grp["mol_id"].to_list(), grp["sim"].to_list(), strict=True) if m in m2k]
        w1_flash[bid] = (ks[:25], ss[:25])

    print("\n=== Head-to-Head Benchmark: SpecEmbed-ANN v1 vs FlashEntropySearch vs Union ===", flush=True)
    bench = {}
    for pname, pbags, pqstore, pflash, excl_own in [
        ("H1_154q_corpus268k", h1_bags, h1_qstore, h1_flash, False),
        ("NP500_500q_corpus268k", np_bags, np_qstore, np_flash, False),
        ("W1_2736q_corpus268k", w1_bags, corp_store, w1_flash, False),
    ]:
        r = _eval_panel_retrieval(pname, pbags, pqstore, eval_model, lib_corp, pflash, device, max_peaks=cfg.max_peaks, exclude_own_key_for_c1=excl_own)
        bench[pname] = r
        print(f"\n[{pname}]", flush=True)
        for sname in ("all", "heavy_gt500", "xadd_MNa", "xpol_neg"):
            rf = r["flash"][sname]
            rs = r["specembed"][sname]
            ru = r["union"][sname]
            print(
                f"  {sname:12s} (n={rf['n']:4d}) | "
                f"Flash: C1={rf['c1_r25']:5.2f}% T85={rf['t85_r25']:5.2f}% T70={rf['t70_r25']:5.2f}% | "
                f"SpecEmbed: C1={rs['c1_r25']:5.2f}% T85={rs['t85_r25']:5.2f}% T70={rs['t70_r25']:5.2f}% | "
                f"Union: C1={ru['c1_r25']:5.2f}% T85={ru['t85_r25']:5.2f}% T70={ru['t70_r25']:5.2f}%",
                flush=True,
            )

    # Also evaluate SpecEmbed-ANN on 404k library_gnps!
    for pname, pbags, pqstore, pflash in [
        ("H1_154q_gnps404k", h1_bags, h1_qstore, h1_flash),
        ("NP500_500q_gnps404k", np_bags, np_qstore, np_flash),
        ("W1_2736q_gnps404k", w1_bags, corp_store, w1_flash),
    ]:
        r = _eval_panel_retrieval(pname, pbags, pqstore, eval_model, lib_gnps, pflash, device, max_peaks=cfg.max_peaks)
        bench[pname] = r
        rs = r["specembed"]["all"]
        ru = r["union"]["all"]
        print(
            f"  [{pname}] SpecEmbed: C1={rs['c1_r25']:5.2f}% T85={rs['t85_r25']:5.2f}% T70={rs['t70_r25']:5.2f}% | "
            f"Union: C1={ru['c1_r25']:5.2f}% T85={ru['t85_r25']:5.2f}% T70={ru['t70_r25']:5.2f}%",
            flush=True,
        )

    # 7. SwapGuard permuted-spectrum control on W1 (2,736q)
    sg = _eval_panel_retrieval("W1_SwapGuard", w1_bags, corp_store, eval_model, lib_corp, w1_flash, device, max_peaks=cfg.max_peaks, swapguard=True)
    bench["W1_SwapGuard"] = sg
    print(
        f"\n[SwapGuard W1 2736q] SpecEmbed permuted: C1={sg['specembed']['all']['c1_r25']:.2f}% "
        f"T85={sg['specembed']['all']['t85_r25']:.2f}% T70={sg['specembed']['all']['t70_r25']:.2f}%",
        flush=True,
    )

    # 8. Part 1 competition/test C1PeakFormer hit count on GPU
    print("\n=== Part 1 GPU C1PeakFormer hits on competition/test.parquet (400q) ===", flush=True)
    test_pf = _score_test_c1_peakformer_gpu(device)

    report = {
        "n_params": n_params,
        "steps": args.steps,
        "train_s": round(train_s, 2),
        "train_peak_vram_gib": round(train_peak_gib, 2),
        "latency_400q_vs_404k_ms": {"median": round(lat_med_ms, 2), "p95": round(lat_p95_ms, 2)},
        "benchmark": bench,
        "test_c1_peakformer": test_pf,
        "total_wall_s": round(time.monotonic() - t_all, 2),
    }
    out_path = args.out_dir / "part2_specembed_ann_v1.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved full Part 2 report to {out_path} (total wall={report['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
