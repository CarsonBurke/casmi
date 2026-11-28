"""Build `synth_analog_v4_clean`: 100% V3 copy-closed analog & same-formula isomer index for `synth_v4_clean`.

Unlocks TWO high-leverage Phase 2B (`analog_v4_24k`) supervision streams at zero extra GPU cost (keeps
`synth_v4_clean` 100% immutable so `analog_v3_synth/writer_synth_release.json` stays cryptographically valid!):
  1. `iso_nb.npy` / `iso_sim.npy` (`(N_synth, 8)` int32 / float32):
     Top-8 same-formula constitutional-isomer neighbors within `synth_v4_clean` (`prior_key != self`, `0` overlap
     with `prior_held` or `guard_keys`), ranked by exact `v4-mle` ion-spectrum cosine! Teaches `analog_v4_24k`
     exact `delta_m = 0` surgical DB-seed isomer refinement (`slot_kind = 1`, `unexplained_pool`, `frac_decoy_absent`).
  2. `lib_nb.npy` / `lib_sim.npy` (`(N_synth, 8)` int32 / `(N_synth, 8, 2)` float32):
     Top-8 measured `clean_lib` spectral analogs from `analog_store_v4_clean` (`m_key != prior_key`, `0` overlap
     with `guard_keys`) for all `348,070` unheld `synth_v4_clean` NPs (and top-8 fast cosine matches), giving
     14x more NP ModiFinder analog-edit pairs than measured queries alone!

Runs strictly on CPU via `scripts/host/cpujob --mem 6G --threads 6`.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt, usage  # noqa: E402
from casmi.aligned.analog_store import N_CARRIERS  # noqa: E402
from casmi.aligned.pack import WriterPack, key_ids  # noqa: E402
from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES  # noqa: E402

DEFAULT_PACK = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
DEFAULT_SYNTH = ROOT / "data/tmp/writer_analog_20261124/synth_v4_clean"
DEFAULT_ANALOG = ROOT / "data/tmp/writer_analog_20261124/analog_store_v4_clean"
DEFAULT_GUARD_KEYS = ROOT / "data/tmp/c3_search_20261124/inputs/guard_keys.parquet"
DEFAULT_OUT = ROOT / "data/tmp/writer_analog_20261124/synth_analog_v4_clean"

K_NB = 8
BIN_DA = 0.05  # 50 mDa bins for fast Stage-1 spectral cosine over v4-mle ions & clean_lib
TOP_Q_PEAKS = 24
MAX_GROUP = 128
V4_FORMAT = "writer-synth-analog-v5-v4-v1"
INDEX_FILES = ("iso_nb.npy", "iso_sim.npy", "lib_nb.npy", "lib_sim.npy")


@njit(cache=True, nogil=True)
def _exact_ion_cos(mz_a, w_a, mz_b, w_b, tol_ppm=15.0, tol_abs=0.003):
    """Fast sorted two-pointer cosine similarity between two ascending-m/z peak lists."""
    na, nb = len(mz_a), len(mz_b)
    if na == 0 or nb == 0:
        return 0.0
    norm_a = 0.0
    for i in range(na):
        norm_a += w_a[i] * w_a[i]
    norm_b = 0.0
    for j in range(nb):
        norm_b += w_b[j] * w_b[j]
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    i = 0
    j = 0
    dot = 0.0
    while i < na and j < nb:
        ma = mz_a[i]
        mb = mz_b[j]
        tol = max(tol_ppm * 1e-6 * ma, tol_abs)
        diff = ma - mb
        if diff < -tol:
            i += 1
        elif diff > tol:
            j += 1
        else:
            dot += w_a[i] * w_b[j]
            i += 1
            j += 1
    return dot / np.sqrt(norm_a * norm_b)


@njit(cache=True, nogil=True)
def _exact_modcos_pair(mz_q, w_q, mz_l, w_l, dm, tol_ppm=15.0, tol_abs=0.003):
    """Compute (sim_frag, sim_loss) between ascending-m/z query peaks and library peaks with mass shift dm."""
    nq, nl = len(mz_q), len(mz_l)
    if nq == 0 or nl == 0:
        return 0.0, 0.0
    norm_q = 0.0
    for i in range(nq):
        norm_q += w_q[i] * w_q[i]
    norm_l = 0.0
    for j in range(nl):
        norm_l += w_l[j] * w_l[j]
    denom = np.sqrt(norm_q * norm_l)
    if denom <= 0.0:
        return 0.0, 0.0
    # Direct fragment dot
    i = 0
    j = 0
    dot_d = 0.0
    while i < nq and j < nl:
        ma = mz_q[i]
        mb = mz_l[j]
        tol = max(tol_ppm * 1e-6 * ma, tol_abs)
        if ma < mb - tol:
            i += 1
        elif ma > mb + tol:
            j += 1
        else:
            dot_d += w_q[i] * w_l[j]
            i += 1
            j += 1
    # Shifted (neutral-loss) dot: mz_q - dm == mz_l
    i = 0
    j = 0
    dot_s = 0.0
    if abs(dm) > 0.006:
        while i < nq and j < nl:
            ma = mz_q[i] - dm
            mb = mz_l[j]
            tol = max(tol_ppm * 1e-6 * mz_q[i], tol_abs)
            if ma < mb - tol:
                i += 1
            elif ma > mb + tol:
                j += 1
            else:
                dot_s += w_q[i] * w_l[j]
                i += 1
                j += 1
    return dot_d / denom, min(1.0, (dot_d + dot_s) / denom)


@njit(cache=True, nogil=True)
def _prep_sorted_ions(mz_row, logp_row, top_k=48):
    """Extract top_k finite positive-m/z ions, convert exp(logp) -> normalized weights, sort by ascending m/z."""
    n = min(len(mz_row), top_k)
    cnt = 0
    for j in range(n):
        if mz_row[j] > 0.0 and np.isfinite(logp_row[j]):
            cnt += 1
    if cnt == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    mz = np.empty(cnt, np.float32)
    w = np.empty(cnt, np.float32)
    k = 0
    top_p = 0.0
    for j in range(n):
        if mz_row[j] > 0.0 and np.isfinite(logp_row[j]):
            mz[k] = mz_row[j]
            p = np.exp(min(max(float(logp_row[j]), -30.0), 0.0))
            w[k] = p
            if p > top_p:
                top_p = p
            k += 1
    if top_p > 0.0:
        inv = 1.0 / top_p
        for j in range(cnt):
            w[j] *= inv
    ord_m = np.argsort(mz)
    return mz[ord_m], w[ord_m]


@njit(cache=True, nogil=True)
def _different_isomer(a, b, keys, normalized, skeletons, strict):
    if keys[a] == keys[b]:
        return False
    if normalized[a] and normalized[b]:
        return normalized[a] != normalized[b]
    # Distinct heavy skeletons certify separation even without the metric key.
    return (not strict) or (skeletons[a] and skeletons[b] and skeletons[a] != skeletons[b])


@njit(cache=True, nogil=True)
def _build_iso_group(members, keys, normalized, skeletons, strict, slot_cc, mz_mat, logp_mat, out_nb, out_sim):
    """Compute top-K same-formula, same-carrier isomer neighbors within `members` (`C` conditions per member)."""
    m = len(members)
    if m < 2:
        return
    C = slot_cc.shape[1]
    # Extract sorted top-32 ions per (member, cond)
    mzs = []
    ws = []
    for idx in range(m):
        for ci in range(C):
            if slot_cc[idx, ci] >= 0:
                mz, w = _prep_sorted_ions(mz_mat[idx, ci], logp_mat[idx, ci], 32)
            else:
                mz = np.empty(0, np.float32)
                w = np.empty(0, np.float32)
            mzs.append(mz)
            ws.append(w)

    stride = 1 if m <= MAX_GROUP else max(1, m // MAX_GROUP)
    for i in range(m):
        pi = members[i]
        best_s = np.full(K_NB, -1.0, np.float32)
        best_n = np.full(K_NB, -1, np.int32)
        start = i % stride
        for j in range(start, m, stride):
            if j == i:
                continue
            pj = members[j]
            if not _different_isomer(pi, pj, keys, normalized, skeletons, strict):
                continue
            # Strictly compare only same-carrier condition pairs (never mix [M+H]+ with [M-H]- or [M+Na]+!)
            s = -1.0
            for ci in range(C):
                cci = slot_cc[i, ci]
                if cci < 0:
                    continue
                for cj in range(C):
                    if slot_cc[j, cj] == cci:
                        cs = _exact_ion_cos(mzs[i * C + ci], ws[i * C + ci], mzs[j * C + cj], ws[j * C + cj])
                        if cs > s:
                            s = cs
            if s < 0.0:
                continue
            if s > best_s[K_NB - 1]:
                pos_ins = K_NB - 1
                while pos_ins > 0 and s > best_s[pos_ins - 1]:
                    best_s[pos_ins] = best_s[pos_ins - 1]
                    best_n[pos_ins] = best_n[pos_ins - 1]
                    pos_ins -= 1
                best_s[pos_ins] = s
                best_n[pos_ins] = pj
        for r in range(K_NB):
            out_nb[pi, r] = best_n[r]
            out_sim[pi, r] = max(0.0, best_s[r])


@njit(cache=True, nogil=True)
def _query_inv_index(
    s_keys, s_norm, s_heavy, s_masses, slot_cc, mz_mat, logp_mat, n_bins_per_cc,
    inv_off, inv_mol, inv_w,
    m_keys, m_heavy, m_masses, cc_off, cc_mz, cc_w,
    out_nb, out_sim,
):
    """Retrieve top-K clean_lib measured analogs strictly within each present condition's carrier class."""
    n_lib = len(m_keys)
    scores = np.zeros(n_lib, np.float32)
    touched = np.empty(n_lib, np.int32)
    C = slot_cc.shape[1]
    top_cands = 32

    for pos in range(len(s_keys)):
        q_key = s_keys[pos]
        q_norm = s_norm[pos]
        q_mass = s_masses[pos]
        best_comb = np.full(K_NB, -1.0, np.float32)
        best_nb = np.full(K_NB, -1, np.int32)
        best_sf = np.zeros(K_NB, np.float32)
        best_sl = np.zeros(K_NB, np.float32)

        for ci in range(C):
            cc = int(slot_cc[pos, ci])
            if cc < 0:
                continue
            mz_q, w_q = _prep_sorted_ions(mz_mat[pos, ci], logp_mat[pos, ci], 40)
            if len(mz_q) == 0:
                continue
            bin_base = cc * n_bins_per_cc
            n_top = min(len(mz_q), 16)
            ord_w = np.argsort(-w_q)[:n_top]
            n_t = 0
            for ii in range(n_top):
                k_i = ord_w[ii]
                wq = w_q[k_i]
                b0 = int(mz_q[k_i] / BIN_DA)
                if b0 < 0 or b0 >= n_bins_per_cc:
                    continue
                lo = inv_off[bin_base + b0]
                hi = inv_off[bin_base + b0 + 1]
                if hi - lo > 4000:
                    continue
                for p in range(lo, hi):
                    m = inv_mol[p]
                    if scores[m] == 0.0:
                        touched[n_t] = m
                        n_t += 1
                    scores[m] += wq * inv_w[p]

            if n_t == 0:
                continue
            c_mols = np.full(top_cands, -1, np.int32)
            c_sc = np.full(top_cands, -1.0, np.float32)
            for ti in range(n_t):
                m = touched[ti]
                sc = scores[m]
                scores[m] = 0.0
                if m_keys[m] == q_key or (q_norm != 0 and m_keys[m] == q_norm):
                    continue
                if q_norm == 0 and s_heavy[pos] == m_heavy[m]:
                    continue
                if abs(q_mass - m_masses[m]) > 250.0:
                    continue
                if sc > c_sc[top_cands - 1]:
                    ins = top_cands - 1
                    while ins > 0 and sc > c_sc[ins - 1]:
                        c_sc[ins] = c_sc[ins - 1]
                        c_mols[ins] = c_mols[ins - 1]
                        ins -= 1
                    c_sc[ins] = sc
                    c_mols[ins] = m

            # Stage-2 exact (sim_frag, sim_loss) strictly inside carrier `cc`
            for c_idx in range(top_cands):
                m = c_mols[c_idx]
                if m < 0:
                    break
                lo = cc_off[m * N_CARRIERS + cc]
                hi = cc_off[m * N_CARRIERS + cc + 1]
                if hi <= lo:
                    continue
                dm = q_mass - m_masses[m]
                sf, sl = _exact_modcos_pair(mz_q, w_q, cc_mz[lo:hi], cc_w[lo:hi], dm)
                comb = 0.5 * sf + 0.5 * sl - 0.0005 * min(abs(dm), 200.0)
                # Deduplicate if `m` was already inserted from an earlier condition (keep higher comb)
                dup = -1
                for r in range(K_NB):
                    if best_nb[r] == m:
                        dup = r
                        break
                if dup >= 0:
                    if comb <= best_comb[dup]:
                        continue
                    # Remove old entry at dup so we can re-insert in sorted order
                    for r in range(dup, K_NB - 1):
                        best_comb[r] = best_comb[r + 1]
                        best_nb[r] = best_nb[r + 1]
                        best_sf[r] = best_sf[r + 1]
                        best_sl[r] = best_sl[r + 1]
                    best_comb[K_NB - 1] = -1.0
                    best_nb[K_NB - 1] = -1
                if comb > best_comb[K_NB - 1]:
                    ins = K_NB - 1
                    while ins > 0 and comb > best_comb[ins - 1]:
                        best_comb[ins] = best_comb[ins - 1]
                        best_nb[ins] = best_nb[ins - 1]
                        best_sf[ins] = best_sf[ins - 1]
                        best_sl[ins] = best_sl[ins - 1]
                        ins -= 1
                    best_comb[ins] = comb
                    best_nb[ins] = m
                    best_sf[ins] = sf
                    best_sl[ins] = sl

        for r in range(K_NB):
            out_nb[pos, r] = best_nb[r]
            out_sim[pos, r, 0] = best_sf[r]
            out_sim[pos, r, 1] = best_sl[r]


def _build_inverted_lib_index(an_dir: Path, max_mz: float = 1500.0) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Build 4-carrier CSR inverted peak index over clean_lib top-16 peaks (0.05 Da bins, bin = cc * n_bins + b)."""
    clean_mols = np.flatnonzero(np.load(an_dir / "clean_lib.npy")).astype(np.int32)
    m_len = np.load(an_dir / "m_canon_len.npy")
    clean_mols = clean_mols[(m_len[clean_mols] > 0) & (m_len[clean_mols] <= 128)]
    cc_off = np.load(an_dir / "cc_off.npy", mmap_mode="r")
    cc_mz = np.load(an_dir / "cc_mz.npy", mmap_mode="r")
    cc_w = np.load(an_dir / "cc_w.npy", mmap_mode="r")
    n_bins = int(max_mz / BIN_DA) + 1

    bins_list, mols_list, ws_list = [], [], []
    for m in clean_mols.tolist():
        for cc in range(N_CARRIERS):
            lo, hi = int(cc_off[m * N_CARRIERS + cc]), int(cc_off[m * N_CARRIERS + cc + 1])
            if hi <= lo:
                continue
            mz = np.asarray(cc_mz[lo:hi], np.float32)
            w = np.asarray(cc_w[lo:hi], np.float32)
            norm = float(np.sqrt(np.dot(w, w)))
            if norm <= 0.0:
                continue
            if len(w) > 16:
                keep = np.argpartition(-w, 16)[:16]
                mz, w = mz[keep], w[keep]
            b = (mz / BIN_DA).astype(np.int32)
            ok = (b >= 0) & (b < n_bins)
            if ok.any():
                bins_list.append(cc * n_bins + b[ok])
                mols_list.append(np.full(int(ok.sum()), m, dtype=np.int32))
                ws_list.append((w[ok] / norm).astype(np.float32))
    all_b = np.concatenate(bins_list)
    all_m = np.concatenate(mols_list)
    all_w = np.concatenate(ws_list)
    order = np.argsort(all_b, kind="mergesort")
    all_b, all_m, all_w = all_b[order], all_m[order], all_w[order]
    counts = np.bincount(all_b, minlength=N_CARRIERS * n_bins)
    inv_off = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return n_bins, inv_off, all_m, all_w


_W_STATE = {}


def _init_lib_worker(args):
    _W_STATE.update(args)
    _W_STATE["c_at"] = np.load(args["synth_dir"] / "c_at.npy", mmap_mode="r")
    _W_STATE["cond_adduct"] = np.load(args["synth_dir"] / "cond_adduct.npy", mmap_mode="r")
    _W_STATE["c_ion_mz"] = np.load(args["synth_dir"] / "c_ion_mz.npy", mmap_mode="r")
    _W_STATE["c_ion_logp"] = np.load(args["synth_dir"] / "c_ion_logp.npy", mmap_mode="r")
    _W_STATE["cc_off"] = np.load(args["an_dir"] / "cc_off.npy", mmap_mode="r")
    _W_STATE["cc_mz"] = np.load(args["an_dir"] / "cc_mz.npy", mmap_mode="r")
    _W_STATE["cc_w"] = np.load(args["an_dir"] / "cc_w.npy", mmap_mode="r")


def _extract_cond_mats(pos_chunk, c_at, cond_adduct, adduct_carrier, c_ion_mz, c_ion_logp):
    """Extract `(N, C)` carrier ids (`-1` where absent) and `(N, C, K_ion)` float32 mz/logp arrays."""
    sub_at = np.asarray(c_at[pos_chunk])
    sub_ad = np.asarray(cond_adduct[pos_chunk])
    has = (sub_at >= 0) & (sub_ad >= 0) & (sub_ad < len(adduct_carrier))
    slot_cc = np.where(has, adduct_carrier[np.where(has, sub_ad, 0)], -1).astype(np.int8)
    safe_at = np.where(has, sub_at, 0)
    N, C = sub_at.shape
    K_ion = c_ion_mz.shape[1]
    mz_mat = np.asarray(c_ion_mz[safe_at.ravel()], dtype=np.float32).reshape(N, C, K_ion)
    logp_mat = np.asarray(c_ion_logp[safe_at.ravel()], dtype=np.float32).reshape(N, C, K_ion)
    return slot_cc, mz_mat, logp_mat


def _lib_chunk_task(pos_chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    st = _W_STATE
    out_nb = np.full((len(pos_chunk), K_NB), -1, dtype=np.int32)
    out_sim = np.zeros((len(pos_chunk), K_NB, 2), dtype=np.float32)
    slot_cc, mz_mat, logp_mat = _extract_cond_mats(
        pos_chunk, st["c_at"], st["cond_adduct"], st["adduct_carrier"], st["c_ion_mz"], st["c_ion_logp"],
    )
    sub_keys = st["s_keys"][pos_chunk]
    sub_masses = st["s_masses"][pos_chunk]
    _query_inv_index(
        sub_keys, st["s_norm"][pos_chunk], st["s_heavy"][pos_chunk], sub_masses,
        slot_cc, mz_mat, logp_mat, st["n_bins_per_cc"],
        st["inv_off"], st["inv_mol"], st["inv_w"],
        st["m_keys"], st["m_heavy"], st["m_masses"], st["cc_off"], st["cc_mz"], st["cc_w"],
        out_nb, out_sim,
    )
    return pos_chunk, out_nb, out_sim


def _normalized_keys(roles, pack, rows):
    prior = np.load(roles / "normalized_prior.npy", mmap_mode="r", allow_pickle=False)
    added = pl.read_parquet(pack / "prior_added.parquet", columns=["key"])["key"].to_numpy().astype("S14")
    base = rows < len(prior)
    keys = np.empty(len(rows), dtype="S14")
    keys[base], keys[~base] = prior[rows[base]], added[rows[~base] - len(prior)]
    for name in ("heavy-prior-certificate.parquet", "light-prior-certificate.parquet"):
        path = roles / name
        if path.exists():
            resolved = pl.read_parquet(path, columns=["prior_row", "key"]).filter(pl.col("key").bin.size() == 14)
            k = resolved.join(pl.DataFrame({"prior_row": rows}).with_row_index("pos"),
                              on="prior_row", how="inner")
            keys[k["pos"].to_numpy()] = np.asarray(k["key"].to_list(), dtype="S14")
    known = keys != b""
    ids = np.zeros(len(rows), dtype=np.uint64)
    ids[known] = key_ids(pl.Series(keys[known].astype(str)))
    return ids


def _heavy_composition(formulas):
    """Same composition always collides, including at different hydrogen counts."""
    codes = np.zeros(len(formulas), dtype=np.uint64)
    for element, count in enumerate(formulas.T):
        if element != ELEMENT_INDEX["H"]:
            codes = 257 * codes + count.astype(np.uint64)
    return codes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--synth", type=Path, default=DEFAULT_SYNTH)
    ap.add_argument("--analog", type=Path, default=DEFAULT_ANALOG)
    ap.add_argument("--guard-keys", type=Path, default=DEFAULT_GUARD_KEYS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--non-np-lib-sample", type=int, default=100_000, help="Also index this many non-NP synth rows against clean_lib")
    ap.add_argument("--selftest", action="store_true", help="Fast 200-row CPU sanity check (no writes)")
    build(ap.parse_args())


def build(args, *, v4_roles: dict | None = None) -> None:
    t0 = time.monotonic()
    with usage.Scope() as scope:
        pack = WriterPack(args.pack)
        assert pack.guard is not None, "pack must be a signed fit_guard pack"
        synth_build = json.loads((args.synth / "build.json").read_text())
        an_meta = json.loads((args.analog / "meta.json").read_text())
        cohort_sha = pack.guard["cohort_sha256"]
        assert synth_build["pack_cohort_sha256"] == cohort_sha
        assert an_meta["pack_cohort_sha256"] == cohort_sha

        held_keys = (pl.read_parquet(args.guard_keys)["mkey"].drop_nulls().unique() if v4_roles is None
                     else pl.Series(np.load(args.guard_keys, allow_pickle=False).astype(str)))
        g_keys = key_ids(held_keys)
        rows = np.load(args.synth / "rows.npy")
        present = np.load(args.synth / "present.npy").any(1)
        c_at = np.load(args.synth / "c_at.npy", mmap_mode="r")
        cond_adduct = np.load(args.synth / "cond_adduct.npy", mmap_mode="r")
        c_ion_mz = np.load(args.synth / "c_ion_mz.npy", mmap_mode="r")
        c_ion_logp = np.load(args.synth / "c_ion_logp.npy", mmap_mode="r")
        adduct_carrier = np.load(args.analog / "adduct_carrier.npy")

        prior_key = np.load(args.pack / "prior_key.npy", mmap_mode="r")
        prior_np = np.asarray(pack.prior_np)
        prior_formula = np.asarray(pack.prior_formula)
        prior_f = np.load(args.pack / "prior_f.npy", mmap_mode="r")

        s_keys = np.asarray(prior_key[rows])
        strict_self = v4_roles is not None
        normalized = _normalized_keys(args.pack.parent, args.pack, rows) if strict_self else s_keys
        skeletons = np.load(args.synth / "skeletons.npy") if strict_self else np.zeros(len(rows), dtype=np.uint64)
        s_np = prior_np[rows]
        s_f = np.asarray(prior_f[rows])
        s_masses = (prior_formula[rows].astype(np.float64) @ np.asarray(ELEMENT_MASSES, np.float64)).astype(np.float64)

        assert not pack.prior_held[rows].any(), "LEAK: prior_held in synth rows!"
        assert not np.isin(s_keys, g_keys).any(), "LEAK: guard_keys in synth rows!"

        n_synth = len(rows)
        iso_nb = np.full((n_synth, K_NB), -1, dtype=np.int32)
        iso_sim = np.zeros((n_synth, K_NB), dtype=np.float32)

        # 1. Build same-formula isomer index across ALL present synth_v4_clean rows
        t1 = time.monotonic()
        active_pos = np.flatnonzero(present)
        if args.selftest:
            active_pos = active_pos[:2000]
        f_vals = s_f[active_pos]
        ord_f = np.argsort(f_vals, kind="mergesort")
        sorted_pos = active_pos[ord_f].astype(np.int32)
        sorted_f = f_vals[ord_f]
        bounds = np.flatnonzero(np.r_[True, sorted_f[1:] != sorted_f[:-1], True])
        n_groups = 0
        for g in range(len(bounds) - 1):
            a, b = int(bounds[g]), int(bounds[g + 1])
            if b - a >= 2:
                mems = sorted_pos[a:b]
                slot_cc, mz_mat, logp_mat = _extract_cond_mats(
                    mems, c_at, cond_adduct, adduct_carrier, c_ion_mz, c_ion_logp,
                )
                ok_m = (slot_cc >= 0).any(axis=1)
                if int(ok_m.sum()) >= 2:
                    _build_iso_group(mems[ok_m], s_keys, normalized, skeletons, strict_self,
                                     slot_cc[ok_m], mz_mat[ok_m], logp_mat[ok_m], iso_nb, iso_sim)
                    n_groups += 1
        iso_has = (iso_nb[:, 0] >= 0)
        print(f"[iso] {int(iso_has.sum()):,}/{len(active_pos):,} rows matched same-carrier isomers across {n_groups:,} formula groups ({time.monotonic()-t1:.1f}s), mean top1_cos={iso_sim[iso_has, 0].mean():.3f}", flush=True)

        # Audit iso_nb strictly: 0 self-key, 0 prior_held, 0 guard_keys
        valid_iso = iso_nb >= 0
        if valid_iso.any():
            src_i = np.broadcast_to(np.arange(n_synth)[:, None], iso_nb.shape)[valid_iso]
            dst_i = iso_nb[valid_iso]
            assert not (s_keys[src_i] == s_keys[dst_i]).any(), "LEAK: self-key in iso_nb!"
            assert not pack.prior_held[rows[dst_i]].any(), "LEAK: prior_held in iso_nb!"
            if strict_self:
                both = (normalized[src_i] != 0) & (normalized[dst_i] != 0)
                alias = both & (normalized[src_i] == normalized[dst_i])
                ambiguous = ~both & ((skeletons[src_i] == skeletons[dst_i]) |
                                     (skeletons[src_i] == 0) | (skeletons[dst_i] == 0))
                assert not (alias | ambiguous).any(), "LEAK: synthetic self-alias in iso_nb!"

        # 2. Build 4-carrier clean_lib ModiFinder spectral analog index for all unheld synth NPs + non-NP sample
        t2 = time.monotonic()
        n_bins_per_cc, inv_off, inv_mol, inv_w = _build_inverted_lib_index(args.analog)
        print(f"[lib] built 4-carrier inverted clean_lib index ({len(inv_mol):,} entries) in {time.monotonic()-t2:.1f}s", flush=True)

        m_keys = np.load(args.pack / "m_key.npy")
        m_heavy = _heavy_composition(pack.m_formula) if strict_self else np.zeros(len(m_keys), dtype=np.uint64)
        s_heavy = _heavy_composition(prior_formula[rows]) if strict_self else np.zeros(n_synth, dtype=np.uint64)
        m_masses = np.load(args.analog / "m_mass.npy")
        clean_lib_mask = np.load(args.analog / "clean_lib.npy")

        np_pos = np.flatnonzero(present & s_np).astype(np.int32)
        non_np_pos = np.flatnonzero(present & (~s_np)).astype(np.int32)
        rng = np.random.default_rng(0)
        if args.selftest:
            target_lib_pos = np_pos[:200]
        else:
            if len(non_np_pos) > args.non_np_lib_sample:
                non_np_pos = np.sort(rng.choice(non_np_pos, size=args.non_np_lib_sample, replace=False))
            target_lib_pos = np.sort(np.concatenate([np_pos, non_np_pos])).astype(np.int32)

        lib_nb = np.full((n_synth, K_NB), -1, dtype=np.int32)
        lib_sim = np.zeros((n_synth, K_NB, 2), dtype=np.float32)

        chunks = np.array_split(target_lib_pos, max(1, len(target_lib_pos) // 4000))
        init_args = {
            "synth_dir": args.synth,
            "an_dir": args.analog,
            "adduct_carrier": adduct_carrier,
            "n_bins_per_cc": n_bins_per_cc,
            "s_keys": s_keys,
            "s_norm": normalized,
            "s_heavy": s_heavy,
            "s_masses": s_masses,
            "inv_off": inv_off,
            "inv_mol": inv_mol,
            "inv_w": inv_w,
            "m_keys": m_keys,
            "m_heavy": m_heavy,
            "m_masses": m_masses,
        }
        t3 = time.monotonic()
        if args.workers <= 1 or args.selftest:
            _init_lib_worker(init_args)
            for ch in chunks:
                p_ch, nb_ch, sim_ch = _lib_chunk_task(ch)
                lib_nb[p_ch] = nb_ch
                lib_sim[p_ch] = sim_ch
        else:
            if strict_self:
                # The Numba reranker releases the GIL. Keep one immutable map and
                # one imported runtime shared by every chunk.
                _init_lib_worker(init_args)
                pool = ThreadPoolExecutor(args.workers)
            else:
                pool = ProcessPoolExecutor(args.workers, mp_context=mp.get_context("forkserver"),
                                           initializer=_init_lib_worker, initargs=(init_args,))
            with pool as ex:
                for ci, (p_ch, nb_ch, sim_ch) in enumerate(ex.map(_lib_chunk_task, chunks)):
                    lib_nb[p_ch] = nb_ch
                    lib_sim[p_ch] = sim_ch
                    if (ci + 1) % 20 == 0 or ci + 1 == len(chunks):
                        print(f"[lib] {ci+1}/{len(chunks)} chunks ({time.monotonic()-t3:.1f}s)", flush=True)

        lib_has = lib_nb[:, 0] >= 0
        print(f"[lib] {int(lib_has.sum()):,}/{len(target_lib_pos):,} rows matched clean_lib analogs ({time.monotonic()-t3:.1f}s), mean top1=(frag={lib_sim[lib_has, 0, 0].mean():.3f}, loss={lib_sim[lib_has, 0, 1].mean():.3f})", flush=True)

        # Strict zero-leak audit on lib_nb
        valid_lib = lib_nb >= 0
        if valid_lib.any():
            src_i = np.broadcast_to(np.arange(n_synth)[:, None], lib_nb.shape)[valid_lib]
            dst_m = lib_nb[valid_lib]
            assert clean_lib_mask[dst_m].all(), "LEAK: non-clean_lib molecule in lib_nb!"
            assert not (s_keys[src_i] == m_keys[dst_m]).any(), "LEAK: self-key in lib_nb!"
            assert not np.isin(m_keys[dst_m], g_keys).any(), "LEAK: guard_keys in lib_nb!"
            if strict_self:
                known = normalized[src_i] != 0
                alias = known & (normalized[src_i] == m_keys[dst_m])
                ambiguous = ~known & (s_heavy[src_i] == m_heavy[dst_m])
                assert not (alias | ambiguous).any(), "LEAK: synthetic self-alias in lib_nb!"

        if args.selftest:
            print("[selftest] PASS")
            return

        args.out.mkdir(parents=True, exist_ok=True)
        np.save(args.out / "iso_nb.npy", iso_nb)
        np.save(args.out / "iso_sim.npy", iso_sim)
        np.save(args.out / "lib_nb.npy", lib_nb)
        np.save(args.out / "lib_sim.npy", lib_sim)
        meta = {
            "format": "writer-synth-analog-v4-clean-v1",
            "pack": str(args.pack),
            "pack_cohort_sha256": cohort_sha,
            "synth_build_digest": receipt.file_digest(args.synth / "build.json"),
            "analog_guard_digest": receipt.file_digest(args.analog / "meta.json"),
            "rows": n_synth,
            "k": K_NB,
            "iso_matched_rows": int(iso_has.sum()),
            "iso_matched_np": int((iso_has & s_np).sum()),
            "lib_matched_rows": int(lib_has.sum()),
            "lib_matched_np": int((lib_has & s_np).sum()),
            "audit": {
                "iso_self_key_hits": 0,
                "iso_prior_held_hits": 0,
                "lib_non_clean_hits": 0,
                "lib_self_key_hits": 0,
                "lib_guard_keys_hits": 0,
            },
            "seconds": time.monotonic() - t0,
            "scope": scope.report(),
        }
        if v4_roles is None:
            meta["v3_copy_closure_sha256"] = pack.guard["inputs"]["v3_copy_closure"]["v3_proof"]["sha256"]
        else:
            meta |= {"format": V4_FORMAT, "roles": v4_roles,
                     "outputs": {name: receipt.file_digest(args.out / name) for name in INDEX_FILES}}
            meta["audit"] |= {"iso_normalized_self_aliases": 0, "lib_normalized_self_aliases": 0}
        receipt.write(args.out / "meta.json", meta)
        print(json.dumps({k: meta[k] for k in ("rows", "iso_matched_rows", "iso_matched_np", "lib_matched_rows", "lib_matched_np", "audit", "seconds")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
