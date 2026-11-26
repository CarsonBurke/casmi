"""Build the leak-free carrier-class peak store, clean training neighbor table, and query-level eval analog
tables for Stage 2 `writer-analog` (CPU only, run via `cpujob --mem 6G --threads 4 --vram 0`).

Zero unseen-spectra leakage:
- `clean_lib` excludes ALL keys in `holdout_z_np500.parquet` (`structure + twin + prior_variant`), ALL `eval`/`s1`
  query keys in `wpack2`, and ALL `H1` (CASMI 2022) truth keys.
- Carrier-class merged peak store (`pos_H`, `pos_Na`, `pos_K`, `neg_H`, top-64 ions per `(mol, carrier)`) is built
  strictly from `ROLE_TRAIN` spectra of `clean_lib` molecules in `wpack2_p128`.
- Evaluation panels (`s1`, `eval`, `clean_z`, `np500`, `h1`) NEVER touch `nb.npy`: they run exact query-level hybrid
  fragment + neutral-loss cosine using ONLY each query's actual exposed `<= 9` spectra against `clean_lib`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange, set_num_threads

from casmi import usage
from casmi.aligned.analog_store import N_CARRIERS, TOL_DA_MIN, TOL_PPM, adduct_carrier_table
from casmi.aligned.holdout import NOVEL_Z, Holdout
from casmi.aligned.holdout import queries as holdout_queries
from casmi.aligned.pack import ROLE_TRAIN, WriterPack, key_ids
from casmi.chem import ELEMENT_MASSES, morgan_cache, pack_morgan, tanimoto
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "data/aligned/neighbours"
NP500_DIR = ROOT / "data/tmp/verifier_20261122/np500"
NP500_SPECTRA = ROOT / "data/bench/np-series/input-v1/input/spectra_store"
H1_DIR = ROOT / "data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1"
CORPUS_SPECTRA = ROOT / "data/corpus/spectra_store"

MAX_CC_PEAKS = 64
BIN_DA = 0.01
MAX_BIN = 250000  # up to 2500 Da at 0.01 Da bins


@njit(cache=True, nogil=True)
def _merge_cc_peaks(mzs: np.ndarray, ws: np.ndarray, cap: int) -> tuple[np.ndarray, np.ndarray]:
    """Merge sorted/unsorted peaks within `max(15 ppm, 5 mDa)`, keep top `cap` by max weight, sorted by m/z."""
    n = len(mzs)
    if n == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    order = np.argsort(mzs)
    cl_mz = np.empty(n, np.float32)
    cl_w = np.empty(n, np.float32)
    n_cl = 0
    anchor = -1.0
    for idx in range(n):
        j = order[idx]
        mz = float(mzs[j])
        w = float(ws[j])
        tol = max(TOL_PPM * 1e-6 * anchor, TOL_DA_MIN) if anchor > 0.0 else 0.0
        if n_cl == 0 or (mz - anchor) > tol:
            cl_mz[n_cl] = mz
            cl_w[n_cl] = w
            anchor = mz
            n_cl += 1
        elif w > cl_w[n_cl - 1]:
            cl_mz[n_cl - 1] = mz
            cl_w[n_cl - 1] = w
    if n_cl > cap:
        top = np.argsort(-cl_w[:n_cl])[:cap]
        top = np.sort(top)
        return cl_mz[top].copy(), cl_w[top].copy()
    return cl_mz[:n_cl].copy(), cl_w[:n_cl].copy()


@njit(cache=True, nogil=True)
def _build_cc_chunk(
    mols: np.ndarray,
    mol_sp_off: np.ndarray,
    mol_sp_rows: np.ndarray,
    s_adduct: np.ndarray,
    adduct_carrier: np.ndarray,
    peak_off: np.ndarray,
    p_mz: np.ndarray,
    p_w: np.ndarray,
    cap: int,
):
    n_mols = len(mols)
    counts = np.zeros(n_mols * N_CARRIERS, np.int64)
    # Two-pass per chunk: first collect merged peaks into flat lists via pre-allocated max buffer.
    max_total = n_mols * N_CARRIERS * cap
    out_mz = np.empty(max_total, np.float32)
    out_w = np.empty(max_total, np.float32)
    pos = 0
    for ii in range(n_mols):
        m = int(mols[ii])
        sa, sb = int(mol_sp_off[m]), int(mol_sp_off[m + 1])
        for cc in range(N_CARRIERS):
            # Count raw peaks in this (mol, carrier)
            cnt = 0
            for si in range(sa, sb):
                r = int(mol_sp_rows[si])
                ad = int(s_adduct[r])
                if ad >= 0 and int(adduct_carrier[ad]) == cc:
                    cnt += int(peak_off[r + 1] - peak_off[r])
            if cnt == 0:
                continue
            buf_mz = np.empty(cnt, np.float32)
            buf_w = np.empty(cnt, np.float32)
            k = 0
            for si in range(sa, sb):
                r = int(mol_sp_rows[si])
                ad = int(s_adduct[r])
                if ad >= 0 and int(adduct_carrier[ad]) == cc:
                    pa, pb = int(peak_off[r]), int(peak_off[r + 1])
                    for p in range(pa, pb):
                        buf_mz[k] = p_mz[p]
                        buf_w[k] = p_w[p]
                        k += 1
            mm, mw = _merge_cc_peaks(buf_mz, buf_w, cap)
            n_keep = len(mm)
            counts[ii * N_CARRIERS + cc] = n_keep
            out_mz[pos : pos + n_keep] = mm
            out_w[pos : pos + n_keep] = mw
            pos += n_keep
    return counts, out_mz[:pos].copy(), out_w[:pos].copy()


@njit(cache=True, nogil=True)
def _build_inverted(off: np.ndarray, keys: np.ndarray, ws: np.ndarray, keep_mol: np.ndarray):
    """Build 0.01 Da binned inverted index over `keep_mol` molecules."""
    n_mols = len(keep_mol)
    counts = np.zeros(MAX_BIN, np.int64)
    for m in range(n_mols):
        if not keep_mol[m]:
            continue
        a, b = int(off[m]), int(off[m + 1])
        for p in range(a, b):
            bi = int(float(keys[p]) / BIN_DA + 0.5)
            if 0 <= bi < MAX_BIN:
                counts[bi] += 1
    bin_off = np.empty(MAX_BIN + 1, np.int64)
    bin_off[0] = 0
    for i in range(MAX_BIN):
        bin_off[i + 1] = bin_off[i] + counts[i]
    total = int(bin_off[MAX_BIN])
    post_mol = np.empty(total, np.int32)
    post_mz = np.empty(total, np.float32)
    post_w = np.empty(total, np.float32)
    cur = bin_off[:-1].copy()
    for m in range(n_mols):
        if not keep_mol[m]:
            continue
        a, b = int(off[m]), int(off[m + 1])
        for p in range(a, b):
            mz = float(keys[p])
            bi = int(mz / BIN_DA + 0.5)
            if 0 <= bi < MAX_BIN:
                idx = cur[bi]
                post_mol[idx] = m
                post_mz[idx] = mz
                post_w[idx] = ws[p]
                cur[bi] = idx + 1
    return bin_off, post_mol, post_mz, post_w


@njit(parallel=True, cache=True, nogil=True)
def _query_hybrid_batch(
    q_f_off: np.ndarray, q_f_mz: np.ndarray, q_f_w: np.ndarray, q_f_norm: np.ndarray,
    q_l_off: np.ndarray, q_l_mz: np.ndarray, q_l_w: np.ndarray, q_l_norm: np.ndarray,
    f_bin_off: np.ndarray, f_mol: np.ndarray, f_mz: np.ndarray, f_w: np.ndarray,
    l_bin_off: np.ndarray, l_mol: np.ndarray, l_mz: np.ndarray, l_w: np.ndarray,
    lib_norm: np.ndarray,  # (N_mols, 2) = [frag_norm, loss_norm]
    m_key: np.ndarray,
    q_excl_key: np.ndarray,  # (N_q,) uint64 (0 = none)
    m_e180: np.ndarray,
    drop_e180: bool,
    k_top: int,
):
    """Exact 0.01 Da fragment + neutral-loss cosine query against clean library inverted index."""
    nq = len(q_f_norm)
    n_mols = len(m_key)
    out_mol = np.full((nq, k_top), -1, np.int32)
    out_sim = np.zeros((nq, k_top, 2), np.float32)
    tol = BIN_DA
    for qi in prange(nq):
        f_acc = np.zeros(n_mols, np.float32)
        l_acc = np.zeros(n_mols, np.float32)
        touched = np.empty(n_mols, np.int32)
        seen = np.zeros(n_mols, np.uint8)
        n_t = 0
        # Fragments
        fn = float(q_f_norm[qi])
        if fn > 0.0:
            fa, fb = int(q_f_off[qi]), int(q_f_off[qi + 1])
            for p in range(fa, fb):
                mz = float(q_f_mz[p])
                w = float(q_f_w[p])
                b0 = int(mz / BIN_DA + 0.5)
                for bi in range(max(0, b0 - 1), min(MAX_BIN, b0 + 2)):
                    pa, pb = int(f_bin_off[bi]), int(f_bin_off[bi + 1])
                    for idx in range(pa, pb):
                        if abs(float(f_mz[idx]) - mz) <= tol:
                            m = int(f_mol[idx])
                            f_acc[m] += w * float(f_w[idx])
                            if seen[m] == 0:
                                seen[m] = 1
                                touched[n_t] = m
                                n_t += 1
        # Neutral losses
        ln = float(q_l_norm[qi])
        if ln > 0.0:
            la, lb = int(q_l_off[qi]), int(q_l_off[qi + 1])
            for p in range(la, lb):
                mz = float(q_l_mz[p])
                w = float(q_l_w[p])
                b0 = int(mz / BIN_DA + 0.5)
                for bi in range(max(0, b0 - 1), min(MAX_BIN, b0 + 2)):
                    pa, pb = int(l_bin_off[bi]), int(l_bin_off[bi + 1])
                    for idx in range(pa, pb):
                        if abs(float(l_mz[idx]) - mz) <= tol:
                            m = int(l_mol[idx])
                            l_acc[m] += w * float(l_w[idx])
                            if seen[m] == 0:
                                seen[m] = 1
                                touched[n_t] = m
                                n_t += 1
        if n_t == 0:
            continue
        ek = q_excl_key[qi]
        # Score touched molecules & keep top k_top
        top_m = np.full(k_top, -1, np.int32)
        top_s = np.full(k_top, -1.0, np.float32)
        top_f = np.zeros(k_top, np.float32)
        top_l = np.zeros(k_top, np.float32)
        min_pos = 0
        min_val = -1.0
        for ti in range(n_t):
            m = int(touched[ti])
            if ek != 0 and m_key[m] == ek:
                continue
            if drop_e180 and m_e180[m]:
                continue
            sf = f_acc[m] / (fn * float(lib_norm[m, 0])) if (fn > 0.0 and lib_norm[m, 0] > 0.0) else 0.0
            sl = l_acc[m] / (ln * float(lib_norm[m, 1])) if (ln > 0.0 and lib_norm[m, 1] > 0.0) else 0.0
            if sf > 1.0:
                sf = 1.0
            if sl > 1.0:
                sl = 1.0
            sc = sf + sl
            if sc > min_val and sc > 0.0:
                top_m[min_pos] = m
                top_s[min_pos] = sc
                top_f[min_pos] = sf
                top_l[min_pos] = sl
                # Recompute min slot
                min_pos = 0
                min_val = top_s[0]
                for k in range(1, k_top):
                    if top_s[k] < min_val:
                        min_val = top_s[k]
                        min_pos = k
        order = np.argsort(-top_s)
        for k in range(k_top):
            oi = order[k]
            if top_m[oi] >= 0:
                out_mol[qi, k] = top_m[oi]
                out_sim[qi, k, 0] = top_f[oi]
                out_sim[qi, k, 1] = top_l[oi]
    return out_mol, out_sim


def _pack_query_spectra_for_hybrid(spectra_list: list[tuple[np.ndarray, np.ndarray, float]]):
    """Merge each query's exposed spectra into fragment and neutral-loss (mz, sqrt(w)) vectors (matching neighbours)."""
    f_mzs, f_ws, f_off, f_norm = [], [], [0], []
    l_mzs, l_ws, l_off, l_norm = [], [], [0], []
    for scans in spectra_list:
        if not scans:
            f_off.append(f_off[-1])
            l_off.append(l_off[-1])
            f_norm.append(0.0)
            l_norm.append(0.0)
            continue
        fm_all, fw_all, lm_all, lw_all = [], [], [], []
        for mz, w, pmz in scans:
            ok = (mz > 10.0) & (mz < pmz - 1.6) & (w > 0)
            if not ok.any():
                continue
            m = mz[ok].astype(np.float32)
            ww = w[ok].astype(np.float32)
            ww = ww / max(float(ww.max()), 1e-12)
            ww = np.sqrt(ww)  # matches neighbours sqrt-weight cosine
            fm_all.append(m)
            fw_all.append(ww)
            lm_all.append((pmz - m).astype(np.float32))
            lw_all.append(ww)
        if fm_all:
            fm, fw = _merge_cc_peaks(np.concatenate(fm_all), np.concatenate(fw_all), 96)
            lm, lw = _merge_cc_peaks(np.concatenate(lm_all), np.concatenate(lw_all), 96)
            f_mzs.append(fm)
            f_ws.append(fw)
            f_norm.append(float(np.linalg.norm(fw)))
            l_mzs.append(lm)
            l_ws.append(lw)
            l_norm.append(float(np.linalg.norm(lw)))
            f_off.append(f_off[-1] + len(fm))
            l_off.append(l_off[-1] + len(lm))
        else:
            f_off.append(f_off[-1])
            l_off.append(l_off[-1])
            f_norm.append(0.0)
            l_norm.append(0.0)
    empty = np.empty(0, np.float32)
    return (
        np.array(f_off, np.int64), np.concatenate(f_mzs) if f_mzs else empty, np.concatenate(f_ws) if f_ws else empty, np.array(f_norm, np.float32),
        np.array(l_off, np.int64), np.concatenate(l_mzs) if l_mzs else empty, np.concatenate(l_ws) if l_ws else empty, np.array(l_norm, np.float32),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", type=Path, default=ROOT / "data/tmp/writer_lossless_20261123/wpack2_p128")
    ap.add_argument("--holdout", type=Path, default=ROOT / "data/tmp/writer_lossless_20261123/holdout_z_np500.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "data/tmp/writer_analog_20261124/analog_store")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    t0 = time.monotonic()
    set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        pack = WriterPack(args.pack, args.holdout)
        n_mols = len(pack.molecules)
        m_key = np.load(args.pack / "m_key.npy")
        m_e180 = pack.molecules["e180"].to_numpy().astype(bool)
        m_mass = (pack.m_formula.astype(np.float64) @ np.asarray(ELEMENT_MASSES, np.float64)).astype(np.float64)
        # Canonical spelling length of each molecule (0 if none)
        has_sp = pack.molecules["spellings"].to_numpy() > 0
        m_canon_len = np.zeros(n_mols, np.int16)
        m_idx = np.flatnonzero(has_sp)
        sp0 = pack.m_sp[m_idx]
        m_canon_len[m_idx] = (pack.sp_off[sp0 + 1] - pack.sp_off[sp0]).astype(np.int16)

        # Adduct carrier classes from SpectrumStore vocab
        st_corpus = SpectrumStore(CORPUS_SPECTRA)
        adduct_carrier = adduct_carrier_table(st_corpus.adducts.names)

        # Strict forbidden key set: holdout.prior (structure + twin + prior_variant) U eval U s1 U H1
        h = Holdout.read(args.holdout)
        ev_keys = key_ids(pack.molecules.filter(pl.col("mol_id").is_in(pack.queries["mol_id"].to_list()))["key"])
        h1_tbl = pl.read_parquet(ROOT / "data/tmp/writer_lossless_20261123/cands/h1/table.parquet")
        h1_keys = key_ids(h1_tbl.filter("positive")["ik14"].unique())
        forbidden = np.union1d(np.union1d(h.prior, ev_keys), h1_keys)

        orig_lib = np.load(NB_DIR / "library.npy")
        clean_lib = orig_lib & (~np.isin(m_key, forbidden)) & has_sp & (m_canon_len > 0)
        assert not np.isin(m_key[clean_lib], forbidden).any(), "leakage detected in clean_lib!"
        print(f"[lib] total={n_mols} orig_lib={orig_lib.sum()} forbidden_keys={len(forbidden)} clean_lib={clean_lib.sum()}", flush=True)

        # 1. Build carrier-class merged peak store for clean_lib molecules (ROLE_TRAIN spectra only!)
        t1 = time.monotonic()
        train_sp = np.flatnonzero((pack.s_role == ROLE_TRAIN) & clean_lib[pack.s_mol])
        order_m = np.argsort(pack.s_mol[train_sp], kind="mergesort")
        mol_sp_rows = train_sp[order_m].astype(np.int64)
        mol_counts = np.bincount(pack.s_mol[mol_sp_rows], minlength=n_mols)
        mol_sp_off = np.zeros(n_mols + 1, np.int64)
        np.cumsum(mol_counts, out=mol_sp_off[1:])

        cc_counts = np.zeros(n_mols * N_CARRIERS, np.int64)
        mz_parts, w_parts = [], []
        chunk = 16384
        for a in range(0, n_mols, chunk):
            b = min(a + chunk, n_mols)
            mols_c = np.arange(a, b, dtype=np.int64)
            cnt_c, mz_c, w_c = _build_cc_chunk(
                mols_c, mol_sp_off, mol_sp_rows, pack.s_adduct, adduct_carrier,
                pack.peak_off, pack.p_mz, pack.p_w, MAX_CC_PEAKS,
            )
            cc_counts[a * N_CARRIERS : b * N_CARRIERS] = cnt_c
            mz_parts.append(mz_c)
            w_parts.append(w_c)
        cc_off = np.zeros(n_mols * N_CARRIERS + 1, np.int64)
        np.cumsum(cc_counts, out=cc_off[1:])
        cc_mz = np.concatenate(mz_parts)
        cc_w = np.concatenate(w_parts)
        print(f"[cc_peaks] built {len(cc_mz):,} merged carrier peaks ({len(cc_mz)*8/1e6:.1f} MB) in {time.monotonic()-t1:.1f}s", flush=True)

        # 2. Clean training neighbor table (filter nb.npy strictly to clean_lib & m_key[r] != m_key[m])
        t2 = time.monotonic()
        orig_nb = np.load(NB_DIR / "nb.npy")
        orig_sim = np.load(NB_DIR / "nb_sim.npy")
        train_nb = np.full_like(orig_nb, -1)
        train_sim = np.zeros_like(orig_sim)
        for m in range(n_mols):
            row = orig_nb[m]
            mk_m = m_key[m]
            pos = 0
            for j in range(row.shape[0]):
                r = int(row[j])
                if r >= 0 and clean_lib[r] and m_key[r] != mk_m:
                    train_nb[m, pos] = r
                    train_sim[m, pos] = orig_sim[m, j]
                    pos += 1
        print(f"[train_nb] filtered in {time.monotonic()-t2:.1f}s; ge4 share on clean_lib={(train_nb[clean_lib, 3] >= 0).mean():.4f}", flush=True)

        # Save core arrays
        np.save(args.out / "adduct_carrier.npy", adduct_carrier)
        np.save(args.out / "clean_lib.npy", clean_lib)
        np.save(args.out / "forbidden_keys.npy", forbidden)
        np.save(args.out / "cc_off.npy", cc_off)
        np.save(args.out / "cc_mz.npy", cc_mz)
        np.save(args.out / "cc_w.npy", cc_w)
        np.save(args.out / "train_nb.npy", train_nb)
        np.save(args.out / "train_sim.npy", train_sim)
        np.save(args.out / "m_mass.npy", m_mass)
        np.save(args.out / "m_e180.npy", m_e180)
        np.save(args.out / "m_canon_len.npy", m_canon_len)

        # 3. Build clean inverted index over neighbours/{frag_key,loss_key} strictly on clean_lib for query-level eval!
        t3 = time.monotonic()
        fk = np.load(NB_DIR / "frag_key.npy")
        fo = np.load(NB_DIR / "frag_off.npy")
        fw = np.load(NB_DIR / "frag_w.npy")
        lk = np.load(NB_DIR / "loss_key.npy")
        lo = np.load(NB_DIR / "loss_off.npy")
        lw = np.load(NB_DIR / "loss_w.npy")
        # norm.npy is (N_mols, 2, 2): take combined norm (col 0 = frag, col 1 = loss; max over polarities or L2!)
        # Actually compute exact L2 norm directly from fw/lw so it's 100% consistent with our query vectors!
        lib_norm = np.zeros((n_mols, 2), np.float32)
        for m in np.flatnonzero(clean_lib):
            lib_norm[m, 0] = float(np.linalg.norm(fw[fo[m] : fo[m + 1]]))
            lib_norm[m, 1] = float(np.linalg.norm(lw[lo[m] : lo[m + 1]]))
        f_bo, f_pm, f_pmz, f_pw = _build_inverted(fo, fk, fw, clean_lib)
        l_bo, l_pm, l_pmz, l_pw = _build_inverted(lo, lk, lw, clean_lib)
        print(f"[inv_index] built in {time.monotonic()-t3:.1f}s (frag={len(f_pm):,}, loss={len(l_pm):,})", flush=True)

        eval_dir = args.out / "eval_analogs"
        eval_dir.mkdir(exist_ok=True)
        K_EVAL = 16

        def run_query_panel(name: str, qids: np.ndarray, scans_list: list, excl_keys: np.ndarray, drop_e180: bool = False):
            tp = time.monotonic()
            q_vecs = _pack_query_spectra_for_hybrid(scans_list)
            mols_out, sims_out = _query_hybrid_batch(
                *q_vecs, f_bo, f_pm, f_pmz, f_pw, l_bo, l_pm, l_pmz, l_pw,
                lib_norm, m_key, excl_keys, m_e180, drop_e180, K_EVAL,
            )
            # Double check ZERO forbidden keys returned!
            found = mols_out[mols_out >= 0]
            assert clean_lib[found].all(), f"leak in {name}!"
            if drop_e180:
                assert not m_e180[found].any(), f"e180 leaked in {name}!"
            df = pl.DataFrame({
                "qid": qids.astype(np.int64),
                "nb_mol": mols_out.tolist(),
                "sim_frag": sims_out[:, :, 0].tolist(),
                "sim_loss": sims_out[:, :, 1].tolist(),
            })
            df.write_parquet(eval_dir / f"{name}.parquet")
            top4 = mols_out[:, :4]
            top4_valid = top4[top4 >= 0]
            e180_top4 = float(m_e180[top4_valid].mean()) if len(top4_valid) else 0.0
            ge4 = float((mols_out[:, 3] >= 0).mean()) if len(qids) else 0.0
            med_s1 = float(np.median(sims_out[:, 0].sum(-1))) if len(qids) else 0.0
            print(f"[panel {name:16s}] n={len(qids):4d} ge4={ge4:.3f} med_sim1={med_s1:.3f} e180_top4={e180_top4:.3f} ({time.monotonic()-tp:.1f}s)", flush=True)
            return mols_out, sims_out

        def pack_scans(sp_rows_list: list[np.ndarray]):
            out = []
            for rows in sp_rows_list:
                scans = []
                for r in rows[:9]:
                    a, b = int(pack.peak_off[r]), int(pack.peak_off[r + 1])
                    scans.append((pack.p_mz[a:b], pack.p_w[a:b], float(pack.s_pmz[r])))
                out.append(scans)
            return out

        def ext_scans(store: SpectrumStore, sp_rows_list: list[np.ndarray]):
            out = []
            for rows in sp_rows_list:
                scans = []
                for r in rows[:9]:
                    mz, inten = store.peaks(int(r))
                    scans.append((mz, inten, float(store.precursor_mz[int(r)])))
                out.append(scans)
            return out

        # Panel 1: S1 (clean S1 queries)
        s1_q = pack.queries.filter(set="s1").sort("qid")
        s1_mol = np.searchsorted(pack.molecules["mol_id"].to_numpy(), s1_q["mol_id"].to_numpy())
        run_query_panel("s1", s1_q["qid"].to_numpy(), pack_scans([np.asarray(x, np.int64) for x in s1_q["spectra"].to_list()]), m_key[s1_mol], False)

        # Panel 2: eval (2,750 W1 dev queries) — both mixed and non-e180!
        ev_q = pack.queries.filter(set="eval").sort("qid")
        ev_mol = np.searchsorted(pack.molecules["mol_id"].to_numpy(), ev_q["mol_id"].to_numpy())
        ev_scans = pack_scans([np.asarray(x, np.int64) for x in ev_q["spectra"].to_list()])
        run_query_panel("eval", ev_q["qid"].to_numpy(), ev_scans, m_key[ev_mol], False)
        run_query_panel("eval_noe180", ev_q["qid"].to_numpy(), ev_scans, m_key[ev_mol], True)

        # Panel 3: clean_z (738 novel_z queries, ONLY their exposed <=9 spectra!)
        hq = holdout_queries(pack, NOVEL_Z).filter(pl.col("pool").is_in(["z_np", "z_other"])).sort("qid")
        cz_scans = pack_scans([np.asarray(x, np.int64) for x in hq["spectra"].to_list()])
        cz_ek = m_key[hq["mol"].to_numpy()]
        cz_mixed, _ = run_query_panel("clean_z", hq["qid"].to_numpy(), cz_scans, cz_ek, False)
        cz_no180, _ = run_query_panel("clean_z_noe180", hq["qid"].to_numpy(), cz_scans, cz_ek, True)

        # Panel 4: np500 (500 external NP-series queries)
        np_q = pl.read_parquet(NP500_DIR / "queries.parquet").sort("qid")
        np_t = (
            pl.read_parquet(NP500_DIR / "rows.parquet", columns=["qid", "ik14", "key_truth", "is_true"])
            .filter("is_true")
            .unique("qid")
            .with_columns(key=pl.coalesce("key_truth", "ik14"))
            .select("qid", "key")
        )
        np_q = np_q.join(np_t, on="qid", how="inner").sort("qid")
        np_store = SpectrumStore(NP500_SPECTRA)
        np_scans = ext_scans(np_store, [np.asarray(x, np.int64) for x in np_q["spectra"].to_list()])
        np_ek = key_ids(np_q["key"])
        run_query_panel("np500", np_q["qid"].to_numpy(), np_scans, np_ek, False)
        run_query_panel("np500_noe180", np_q["qid"].to_numpy(), np_scans, np_ek, True)

        # Panel 5: H1 (CASMI 2022)
        h1_q = read_queries(H1_DIR / "input/test/queries.parquet").sort("qid")
        h1_store = SpectrumStore(H1_DIR / "input/test/spectra_store")
        h1_scans = ext_scans(h1_store, [np.asarray(x, np.int64) for x in h1_q["spectra"].to_list()])
        h1_ek = np.zeros(h1_q.height, np.uint64)  # H1 keys already in forbidden_keys!
        run_query_panel("h1", h1_q["qid"].to_numpy(), h1_scans, h1_ek, False)
        run_query_panel("h1_noe180", h1_q["qid"].to_numpy(), h1_scans, h1_ek, True)

        # Quick diagnostic: top-4 max Tanimoto on clean_z (z_np vs z_other) WITH vs WITHOUT e180 suppression!
        # Use anchors/fp.npy (indexed by corpus mol_id!)
        anchor_fp = np.load(ROOT / "data/e2s/isomers/anchors/fp.npy", mmap_mode="r")
        pack_mol_id = pack.molecules["mol_id"].to_numpy()
        cz_diag = {}
        for tag, nb_arr in (("mixed", cz_mixed), ("noe180", cz_no180)):
            cz_diag[tag] = {}
            for pool in ("z_np", "z_other"):
                idx_p = np.flatnonzero((hq["pool"] == pool).to_numpy())
                t_max4 = []
                for i in idx_p:
                    tm = int(hq["mol_id"][int(i)])
                    if tm >= len(anchor_fp):
                        continue
                    fp_t = anchor_fp[tm : tm + 1]
                    nbs = nb_arr[i, :4]
                    nbs = nbs[nbs >= 0]
                    if len(nbs) == 0:
                        t_max4.append(0.0)
                        continue
                    nb_mids = pack_mol_id[nbs]
                    nb_mids = nb_mids[nb_mids < len(anchor_fp)]
                    if len(nb_mids) == 0:
                        t_max4.append(0.0)
                        continue
                    sims = tanimoto(fp_t, anchor_fp[nb_mids])[0]
                    t_max4.append(float(sims.max()))
                arr = np.array(t_max4)
                cz_diag[tag][pool] = {
                    "n": len(arr), "mean_max4_tan": float(arr.mean()),
                    "ge_0.5": float((arr >= 0.5).mean()), "ge_0.6": float((arr >= 0.6).mean()), "ge_0.7": float((arr >= 0.7).mean()),
                }
        print("[clean_z analog Tanimoto diagnostic]", json.dumps(cz_diag, indent=1), flush=True)

        meta = {
            "pack": str(args.pack),
            "holdout": str(args.holdout),
            "holdout_sha256": h.digest,
            "n_mols": n_mols,
            "clean_lib": int(clean_lib.sum()),
            "forbidden_keys": len(forbidden),
            "cc_peaks": int(len(cc_mz)),
            "clean_z_tanimoto": cz_diag,
            "seconds": time.monotonic() - t0,
            "scope": scope.report(),
        }
        (args.out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(f"[done] analog_store written to {args.out} in {meta['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
