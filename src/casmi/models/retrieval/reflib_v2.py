"""The reference library (`reflib_v2/`, scripts/data/build_reflib_v2.py) as evidence: C1 library-match features,
offline C1 injection, and reference spectra for E's reference channel.

Similarity is v13's (`casmi.eval.library`): weighted entropy similarity on all peaks, greedy one-to-one matching at
max(.01 Da, 10 ppm), a full variant and a fragment variant (peaks below precursor - 1.6 Da). Per candidate metric key,
over its visible same-polarity reference spectra: `c1_sim_max`, `c1_sim_mean` (mean over query scans of the best
match), `c1_frag_max`, `c1_lib_n`, `c1_n_matched` (matched peaks of the best pair), `c1_isomer_density` (visible
library keys within 5 ppm), and `c1_log_lr`: a calibrated log likelihood ratio, P(features | answer) /
P(features | decoy), of the spectral evidence alone (`calib_design`, scripts/data/fit_reflib_v2_calibration.py),
0 where the candidate has no visible reference spectrum: absence from the library is prior information.

Masks. On the board a query's own measurement is never in the library, so offline queries must not see it in any
form (`eval_exclusions`): its own source rows; every spectrum of the answer's metric key in the query's polarity with
full or fragment similarity >= `MIRROR_SIM` to a query scan (v13's mirror rule, plus the fragment variant so a
re-deposit with the precursor peak stripped is caught); and copies of a query scan filed under any structure (public
libraries re-deposit each other's records, `casmi.data.mirrors`): a spectrum of the query's polarity with precursor
within `COPY_PREC` Da, full similarity >= `COPY_SIM` and >= `COPY_MIN_PEAKS` matched peaks. C2/C3 queries withhold their structure entirely
(`withhold_structure`). Decoys keep their matches, as on the board. Serving passes no exclusions.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit, prange

from casmi.chem import TEST_ADDUCTS, parse_adduct
from casmi.spectral import _centroid, _weighted

MIRROR_SIM = 0.95
COPY_SIM = 0.99
COPY_MIN_PEAKS = 4  # below this a copy can't be told from an independent acquisition (casmi.data.mirrors N_MIN)
COPY_PREC = 1.5  # Da: some libraries store a recomputed precursor for a copied record (casmi.data.mirrors)
COPY_ADDUCT_TOL = 0.05  # Da: tolerance for cross-adduct duplicate detection (e.g., [M+H]+ vs [M+Na]+)
FRAG_MARGIN = 1.6
TOL_DA = 0.01
TOL_PPM = 10.0
BIN = 100.0
DENSITY_PPM = 5.0
LIB_N_BUCKETS = (1, 2, 4, 9)  # lower edges: 1, 2-3, 4-8, 9+
SIM_KNOTS = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)
_MMAP_MIN_BYTES = 1 << 24

# Canonical single-molecule carrier adducts (Rule 9: derived automatically from chem.TEST_ADDUCTS + acetate).
_CANONICAL_COPY_ADDUCTS: tuple[str, ...] = (*TEST_ADDUCTS, "[M+C2H4O2-H]-")


def canonical_adduct_shift_deltas(adduct_names: tuple[str, ...] = _CANONICAL_COPY_ADDUCTS) -> tuple[np.ndarray, np.ndarray]:
    """Derive all distinct same-polarity pairwise ``|delta_mass_a - delta_mass_b| > COPY_PREC`` automatically.

    Covers both positive mode (e.g. Na-H, K-H, NH4-H, H2O losses) and negative mode (e.g. Cl, formate,
    acetate, H2O loss) strictly from ``casmi.chem.parse_adduct`` without hardcoded mass tables.
    """
    pos_m: list[float] = []
    neg_m: list[float] = []
    for name in adduct_names:
        ad = parse_adduct(name)
        if ad is None or ad.n_mol != 1 or abs(ad.charge) != 1:
            continue
        if ad.charge > 0:
            pos_m.append(float(ad.delta_mass))
        else:
            neg_m.append(float(ad.delta_mass))

    def _pairwise(masses: list[float]) -> np.ndarray:
        raw: list[float] = []
        for i in range(len(masses)):
            for j in range(i + 1, len(masses)):
                d = abs(masses[i] - masses[j])
                if d > float(COPY_PREC):
                    raw.append(d)
        if not raw:
            return np.zeros(0, dtype=np.float64)
        raw.sort()
        uniq = [raw[0]]
        for d in raw[1:]:
            if d - uniq[-1] > 1e-3:
                uniq.append(d)
        return np.asarray(uniq, dtype=np.float64)

    return _pairwise(pos_m), _pairwise(neg_m)


COPY_ADDUCT_DELTAS_POS, COPY_ADDUCT_DELTAS_NEG = canonical_adduct_shift_deltas()


# --- similarity kernels (v13 `entropy_similarity`, split so each spectrum is prepared once) -----------------------

@njit(cache=True)
def _prep(mz, intensity, cut):
    """Peaks below `cut`, centroided at TOL_DA / 2 and entropy-weighted, as `entropy_similarity` prepares them."""
    k = mz < cut
    m = mz[k].astype(np.float64)
    y = intensity[k].astype(np.float64)
    if len(m) == 0 or y.sum() <= 0:
        return np.zeros(0), np.zeros(0)
    m, y = _centroid(m, y, TOL_DA * 0.5)
    return m, _weighted(y)


@njit(cache=True)
def _match(ma, pa, mb, pb):
    """Entropy similarity of two prepared spectra and the number of matched peaks (greedy by intensity product)."""
    na, nb = len(ma), len(mb)
    if na == 0 or nb == 0:
        return 0.0, 0
    cap = na * 4 + 16
    ia = np.empty(cap, np.int64)
    ib = np.empty(cap, np.int64)
    sc = np.empty(cap)
    n = 0
    j0 = 0
    for i in range(na):
        tol = max(TOL_DA, TOL_PPM * ma[i] * 1e-6)
        while j0 < nb and mb[j0] < ma[i] - tol:
            j0 += 1
        j = j0
        while j < nb and mb[j] <= ma[i] + tol:
            if n == cap:
                ia = np.concatenate((ia, np.empty(cap, np.int64)))
                ib = np.concatenate((ib, np.empty(cap, np.int64)))
                sc = np.concatenate((sc, np.empty(cap)))
                cap *= 2
            ia[n] = i
            ib[n] = j
            sc[n] = pa[i] * pb[j]
            n += 1
            j += 1
    order = np.argsort(-sc[:n])
    ua = np.zeros(na, np.bool_)
    ub = np.zeros(nb, np.bool_)
    sim = 0.0
    nm = 0
    for t in order:
        i, j = ia[t], ib[t]
        if ua[i] or ub[j]:
            continue
        ua[i] = True
        ub[j] = True
        x, y = pa[i], pb[j]
        if x > 0 and y > 0:
            sim += (x + y) * np.log(x + y) - x * np.log(x) - y * np.log(y)
            nm += 1
    return max(0.0, min(1.0, sim / np.log(4.0))), nm


@njit(parallel=True, cache=True)
def _ref_sims(refs, roff, pq, qf_off, qf_mz, qf_p, qg_off, qg_mz, qg_p, r_off, r_mz, r_in, r_pmz, want_frag):
    """Pairs grouped by reference: pairs roff[u]:roff[u+1] compare reference refs[u] with query scans pq[...].
    Each reference is prepared once. Returns full, fragment similarity and matched peaks of the full one."""
    n = len(pq)
    full = np.zeros(n)
    frag = np.zeros(n)
    nm = np.zeros(n, np.int32)
    for u in prange(len(refs)):
        r = refs[u]
        a, b = r_off[r], r_off[r + 1]
        mb, pb = _prep(r_mz[a:b], r_in[a:b], np.inf)
        if want_frag:
            mg, pg = _prep(r_mz[a:b], r_in[a:b], r_pmz[r] - FRAG_MARGIN)
        for t in range(roff[u], roff[u + 1]):
            q = pq[t]
            full[t], nm[t] = _match(qf_mz[qf_off[q]:qf_off[q + 1]], qf_p[qf_off[q]:qf_off[q + 1]], mb, pb)
            if want_frag:
                frag[t], _ = _match(qg_mz[qg_off[q]:qg_off[q + 1]], qg_p[qg_off[q]:qg_off[q + 1]], mg, pg)
    return full, frag, nm


@njit(parallel=True, cache=True)
def _loss_sims(q_mz, q_p, refs, r_off, r_mz, r_in, r_pmz, frag_mz=None, frag_p=None):
    """Neutral-loss similarity, optionally maximized with fragment similarity in the same pass.

    Analog ranking never uses full-spectrum similarity. Keep the two centroiding
    directions separate: reversal after centroiding changes near-tied clusters.
    """
    out = np.zeros(len(refs))
    for t in prange(len(refs)):
        r = refs[t]
        a, b = r_off[r], r_off[r + 1]
        m = r_mz[a:b].astype(np.float64)
        y = r_in[a:b].astype(np.float64)
        k = m < r_pmz[r] - FRAG_MARGIN
        mb, pb = _prep((r_pmz[r] - m[k])[::-1], y[k][::-1], np.inf)
        out[t], _ = _match(q_mz, q_p, mb, pb)
        if frag_mz is not None and frag_p is not None:
            mg, pg = _prep(r_mz[a:b], r_in[a:b], r_pmz[r] - FRAG_MARGIN)
            fr, _ = _match(frag_mz, frag_p, mg, pg)
            out[t] = max(fr, out[t])
    return out


@njit(cache=True)
def _index_scores(q_bins, q_w, bins, off, spec, w, n_spec):
    """Dense shared-peak score sum_q w_q * w_r over references with a peak in bin b - 1, b or b + 1 of a query peak."""
    acc = np.zeros(n_spec, np.float32)
    for i in range(len(q_bins)):
        for d in (-1, 0, 1):
            k = np.searchsorted(bins, q_bins[i] + d)
            if k < len(bins) and bins[k] == q_bins[i] + d:
                for t in range(off[k], off[k + 1]):
                    acc[spec[t]] += q_w[i] * w[t]
    return acc


def build_inverted_index(peak_off: np.ndarray, mz: np.ndarray, it: np.ndarray, pmz: np.ndarray, n_index: int,
                         loss: bool, chunk: int = 100_000) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """CSR over .01 Da bins of the top `n_index` fragment peaks per spectrum (or their neutral losses):
    (bins, bin_off, spec, w) with w the sqrt-intensity, L2-normalised over the indexed peaks of the spectrum."""
    n = len(pmz)
    parts = []
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        a, b = int(peak_off[c0]), int(peak_off[c1])
        lens = np.diff(peak_off[c0:c1 + 1])
        spec = np.repeat(np.arange(c0, c1, dtype=np.int64), lens)
        m = np.asarray(mz[a:b], np.float64)
        y = np.asarray(it[a:b], np.float32)
        frag = m < (pmz[spec] - FRAG_MARGIN)
        o = np.lexsort((np.where(frag, -y, np.inf), spec))
        rank = np.empty(len(o), np.int64)
        rank[o] = np.arange(len(o)) - np.repeat(peak_off[c0:c1] - a, lens)
        keep = frag & (rank < n_index)
        s, m, w = spec[keep], m[keep], np.sqrt(y[keep].astype(np.float64))
        nrm = np.sqrt(np.bincount(s - c0, weights=w * w, minlength=c1 - c0))
        w = w / np.maximum(nrm[s - c0], 1e-12)
        bins = np.rint(((pmz[s] - m) if loss else m) * BIN).astype(np.int64)
        good = bins > 0
        parts.append((bins[good], s[good], w[good]))
    b = np.concatenate([p[0] for p in parts])
    s = np.concatenate([p[1] for p in parts])
    w = np.concatenate([p[2] for p in parts])
    o = np.lexsort((s, b))
    b, s, w = b[o], s[o], w[o]
    bins, start = np.unique(b, return_index=True)
    return bins.astype(np.int32), np.append(start, len(b)).astype(np.int64), s.astype(np.int32), w.astype(np.float32)


def write_reflib(out: Path, **arrays: np.ndarray) -> None:
    """One .npy per array, so `Reflib` can memory-map the large ones."""
    out.mkdir(parents=True, exist_ok=True)
    for k, v in arrays.items():
        np.save(out / f"{k}.npy", np.asarray(v))


# --- calibration design (shared with the fit) ----------------------------------------------------------------------

def lib_n_bucket(lib_n) -> np.ndarray:
    return np.searchsorted(LIB_N_BUCKETS, np.maximum(np.asarray(lib_n), 1), side="right") - 1


def calib_base(lib_n) -> np.ndarray:
    """Baseline columns: one indicator per lib_n bucket after the first (the fit adds the intercept)."""
    b = lib_n_bucket(lib_n)
    return np.stack([(b == i).astype(np.float64) for i in range(1, len(LIB_N_BUCKETS))], 1)


def calib_design(sim_max, frag_max, sim_mean, n_matched, lib_n) -> tuple[np.ndarray, np.ndarray]:
    """Full-model columns and sign constraints (+1: coefficient >= 0, 0: free). Per lib_n bucket, hinge bases on the
    three similarities with non-negative weights: the log-LR is monotone non-decreasing in each similarity within
    every bucket, and its shape may differ with the number of references (a best-of-n match is higher for decoys
    with many references). The bucket indicators are shared with `calib_base`, whose fit is subtracted, so what
    remains is the spectral evidence. Isomer density is not an input: how many rivals a slate has is the slate's
    normalisation, not this candidate's likelihood."""
    b = lib_n_bucket(lib_n)
    cols, sign = [], []
    for i in range(len(LIB_N_BUCKETS)):
        ind = (b == i).astype(np.float64)
        for s in (sim_max, frag_max, sim_mean):
            s = np.asarray(s, np.float64)
            for k in SIM_KNOTS:
                cols.append(ind * np.maximum(s - k, 0.0))
                sign.append(1)
    cols.append(np.log1p(np.asarray(n_matched, np.float64)))
    sign.append(1)
    base = calib_base(lib_n)
    return np.concatenate([np.stack(cols, 1), base], 1), np.asarray(sign + [0] * base.shape[1])


@dataclass
class Scan:
    """One query MS2 scan: m/z, intensity, precursor m/z, polarity."""

    mz: np.ndarray
    intensity: np.ndarray
    precursor_mz: float
    is_neg: bool


@dataclass
class Prepared:
    """Query scans prepared once: full and fragment spectra (flat, by scan), precursor m/z, polarity."""

    f_off: np.ndarray
    f_mz: np.ndarray
    f_p: np.ndarray
    g_off: np.ndarray
    g_mz: np.ndarray
    g_p: np.ndarray
    pmz: np.ndarray
    neg: np.ndarray


def _clean(s: Scan) -> tuple[np.ndarray, np.ndarray]:
    mz = np.asarray(s.mz, np.float64)
    y = np.asarray(s.intensity, np.float64)
    ok = np.isfinite(mz) & np.isfinite(y) & (y > 0)
    o = np.argsort(mz[ok])
    return mz[ok][o], y[ok][o]


def prepare(scans: list[Scan]) -> Prepared:
    f, g = [], []
    for s in scans:
        mz, y = _clean(s)
        f.append(_prep(mz, y, np.inf))
        g.append(_prep(mz, y, s.precursor_mz - FRAG_MARGIN))

    def flat(parts):
        off = np.concatenate(([0], np.cumsum([len(p[0]) for p in parts]))).astype(np.int64)
        cat = lambda i: np.concatenate([p[i] for p in parts]) if parts else np.zeros(0)  # noqa: E731
        return off, cat(0), cat(1)

    return Prepared(*flat(f), *flat(g), np.array([s.precursor_mz for s in scans], np.float64),
                    np.array([s.is_neg for s in scans], bool))


@njit(cache=True)
def _can_match_entropy(masses, weights, order, raw, max_missing):
    """Upper bound using a superset of all possible one-to-one matches.

    For normalized spectra the entropy contribution of (x,y) is at most
    (x+y)/2. Centroiding only selects observed masses. Reusing a raw peak
    and allowing precursor peaks in fragment matches both relax the bound.
    """
    if not len(masses) or not len(raw):
        return False
    missing = 0.0
    for i in order:
        m = masses[i]
        tol = max(TOL_DA, TOL_PPM * m * 1e-6)
        for v in raw:
            if m - tol <= v <= m + tol:
                break
        else:
            missing += weights[i]
            if missing > max_missing:
                return False
    return True


@njit(cache=True)
def _possible_copies(refs, off, mz, f_mz, f_p, g_mz, g_p, min_sim):
    full_order = np.argsort(-f_p)
    frag_order = np.argsort(-g_p)
    keep = np.empty(len(refs), dtype=np.bool_)
    # Include the equality boundary under float64 summation roundoff.
    max_missing = 2.0 * (1.0 - min_sim) + 1e-10
    for j, r in enumerate(refs):
        raw = mz[off[r]:off[r + 1]]
        keep[j] = (_can_match_entropy(f_mz, f_p, full_order, raw, max_missing)
                   or _can_match_entropy(g_mz, g_p, frag_order, raw, max_missing))
    return keep


def is_query_copy_mask(
    reflib: Reflib,
    q: Prepared,
    cand_specs: np.ndarray,
    *,
    scan_idx: int | None = None,
) -> np.ndarray:
    """Shared unified copy predicate called by BOTH ``Reflib.eval_exclusions`` and ``retrieve_top_templates_pure_sim``.

    Flags any candidate reference spectrum ``r`` in ``cand_specs`` that duplicates ANY query scan ``s``
    (or ``scan_idx`` when given) under EITHER:
      1. Same-precursor copy: ``|pmz_ref - pmz_q| <= COPY_PREC (1.5 Da)``, OR
      2. Cross-adduct duplicate: ``min_delta ||pmz_ref - pmz_q| - delta| <= COPY_ADDUCT_TOL (0.05 Da)``
         over all canonical same-polarity adduct mass deltas (derived from ``casmi.chem.parse_adduct``),
    AND ``max(full_sim, frag_sim) >= COPY_SIM (0.99)``
    AND ``n_matched >= min(COPY_MIN_PEAKS, max(1, min(n_q_frag, n_ref_frag)))``.
    """
    r_arr = np.asarray(cand_specs, dtype=np.int64)
    n_c = int(r_arr.size)
    mask = np.zeros(n_c, dtype=np.bool_)
    if n_c == 0 or len(q.pmz) == 0:
        return mask

    r_pmzs = np.asarray(reflib.precursor_mz[r_arr], dtype=np.float64)
    r_negs = np.asarray(reflib.is_neg[r_arr], dtype=np.bool_)
    scan_range = [int(scan_idx)] if scan_idx is not None else list(range(len(q.pmz)))
    n_ref_frag_cache: dict[int, int] = {}

    def _ref_n_frag(spec_id: int) -> int:
        v = n_ref_frag_cache.get(spec_id)
        if v is not None:
            return v
        a, b = int(reflib.peak_off[spec_id]), int(reflib.peak_off[spec_id + 1])
        mg, _ = _prep(reflib.peak_mz[a:b], reflib.peak_in[a:b], float(reflib.precursor_mz[spec_id]) - FRAG_MARGIN)
        v = int(len(mg))
        n_ref_frag_cache[spec_id] = v
        return v

    for s in scan_range:
        neg_s = bool(q.neg[s])
        same_pol = r_negs == neg_s
        if not np.any(same_pol):
            continue
        dpmz = np.abs(r_pmzs - float(q.pmz[s]))
        same_prec = dpmz <= float(COPY_PREC)
        deltas = COPY_ADDUCT_DELTAS_NEG if neg_s else COPY_ADDUCT_DELTAS_POS
        if len(deltas) > 0:
            adduct_shift = np.min(np.abs(dpmz[:, None] - deltas[None, :]), axis=1) <= float(COPY_ADDUCT_TOL)
        else:
            adduct_shift = np.zeros(n_c, dtype=np.bool_)
        elig_idx = np.flatnonzero(same_pol & (same_prec | adduct_shift) & (~mask))
        if elig_idx.size == 0:
            continue
        f = slice(q.f_off[s], q.f_off[s + 1])
        g = slice(q.g_off[s], q.g_off[s + 1])
        possible = _possible_copies(r_arr[elig_idx], reflib.peak_off, reflib.peak_mz,
                                    q.f_mz[f], q.f_p[f], q.g_mz[g], q.g_p[g], float(COPY_SIM))
        elig_idx = elig_idx[possible]
        if not len(elig_idx):
            continue
        sub_r = r_arr[elig_idx]
        full, frag, nm = reflib._sims(q, np.full(len(sub_r), s, dtype=np.int64), sub_r, frag=True)
        sim_max = np.maximum(full, frag)
        high_sim = sim_max >= float(COPY_SIM)
        if not np.any(high_sim):
            continue
        n_q_frag = int(q.g_off[s + 1] - q.g_off[s])
        for loc_i in np.flatnonzero(high_sim).tolist():
            n_r_frag = _ref_n_frag(int(sub_r[loc_i]))
            min_req = min(int(COPY_MIN_PEAKS), max(1, min(n_q_frag, n_r_frag)))
            if int(nm[loc_i]) >= min_req:
                mask[elig_idx[loc_i]] = True
    return mask


class Reflib:
    """`reflib_v2/` loaded for matching. `exclude` arguments are arrays of spectrum indices to ignore."""

    def __init__(self, root: Path | str, calibration: Path | str | None = None):
        root = Path(root)
        for f in sorted(root.glob("*.npy")):
            big = f.stat().st_size >= _MMAP_MIN_BYTES
            setattr(self, f.stem, np.load(f, mmap_mode="r" if big else None))
        self.n_spec = len(self.precursor_mz)
        self.precursor_mz = np.asarray(self.precursor_mz)
        self.is_neg = np.asarray(self.is_neg)
        mk_u, self.mol_mk = np.unique(self.mol_metric_key, return_inverse=True)
        self.mk_keys = mk_u
        self.mk_id = {k: i for i, k in enumerate(mk_u.tolist()) if k}
        n_mk = len(mk_u)
        self.spec_mk = self.mol_mk[np.asarray(self.spec_mol)]
        grp = self.spec_mk.astype(np.int64) * 2 + self.is_neg
        self._grp_order = np.argsort(grp, kind="stable")
        self._grp_off = np.searchsorted(grp[self._grp_order], np.arange(2 * n_mk + 1))
        orig_rows_arr = np.asarray(self.spec_orig_row, dtype=np.int64)
        self._orig_row_order = np.argsort(orig_rows_arr, kind="stable")
        self._orig_row_sorted = orig_rows_arr[self._orig_row_order]
        self.mk_n_spec = np.bincount(self.spec_mk, minlength=n_mk)
        # key mass: a neutral structure's where the key has one (charged forms share the key, off by a proton)
        neutral_last = np.argsort(np.asarray(self.mol_charge) == 0, kind="stable")
        self.mk_mass = np.full(n_mk, np.nan)
        self.mk_mass[self.mol_mk[neutral_last]] = np.asarray(self.mol_neutral_mass)[neutral_last]
        self._mass_order = np.argsort(self.mk_mass)
        self._mass_sorted = self.mk_mass[self._mass_order]
        self.mk_mol = np.empty(n_mk, np.int64)
        self.mk_mol[self.mol_mk[::-1]] = np.arange(len(self.mol_mk))[::-1]  # first structure of each key
        self.mk_embargo = np.zeros(n_mk, bool)  # by key: an embargoed structure embargoes every spelling of it
        self.mk_embargo[self.mol_mk[np.asarray(self.mol_h2_embargo)]] = True
        self.spec_neutral_mass = self.mk_mass[self.spec_mk]
        cal = Path(calibration) if calibration else root / "calibration.json"
        self.calib = json.loads(cal.read_text()) if cal.exists() else None

    # --- lookups ---------------------------------------------------------------------------------------------------

    def key_id(self, mk) -> int | None:
        return self.mk_id.get(mk if isinstance(mk, bytes) else str(mk).encode())

    def spectra_of(self, mk, neg: bool) -> np.ndarray:
        i = self.key_id(mk)
        if i is None:
            return np.zeros(0, np.int64)
        g = 2 * i + int(neg)
        return self._grp_order[self._grp_off[g]:self._grp_off[g + 1]]

    def ref_peaks(self, s: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.peak_off[s], self.peak_off[s + 1]
        return np.asarray(self.peak_mz[a:b]), np.asarray(self.peak_in[a:b])

    def smiles(self, mol: int) -> str:
        return bytes(self.mol_smiles_heap[self.mol_smiles_off[mol]:self.mol_smiles_off[mol + 1]]).decode()

    def keys_near_mass(self, mass: float, ppm: float) -> np.ndarray:
        """Metric-key ids with neutral mass within `ppm` of `mass`."""
        d = mass * ppm * 1e-6
        a, b = np.searchsorted(self._mass_sorted, (mass - d, mass + d))
        return self._mass_order[a:b]

    def hidden_keys(self, exclude: np.ndarray | None) -> np.ndarray:
        """Key ids all of whose spectra are excluded: absent from the library as the query sees it."""
        if exclude is None or not len(exclude):
            return np.zeros(0, np.int64)
        n_ex = np.bincount(self.spec_mk[exclude], minlength=len(self.mk_keys))
        return np.flatnonzero((n_ex > 0) & (n_ex == self.mk_n_spec))

    def isomer_density(self, masses: np.ndarray, exclude: np.ndarray | None = None,
                       ppm: float = DENSITY_PPM) -> np.ndarray:
        """Visible library keys within `ppm` of each neutral mass."""
        m = np.asarray(masses, np.float64)
        d = m * ppm * 1e-6
        n = np.searchsorted(self._mass_sorted, m + d, "right") - np.searchsorted(self._mass_sorted, m - d)
        hid = np.sort(self.mk_mass[self.hidden_keys(exclude)])
        if len(hid):
            n -= np.searchsorted(hid, m + d, "right") - np.searchsorted(hid, m - d)
        return n.astype(np.int64)

    def precursor_window(self, pmz: float, neg: bool, da: float | None = None, ppm: float = TOL_PPM) -> np.ndarray:
        """Spectra of the polarity with precursor within `da` (default max(.01 Da, ppm)) of `pmz`."""
        lo, hi = (int(self.pos_end), self.n_spec) if neg else (0, int(self.pos_end))
        d = max(TOL_DA, pmz * ppm * 1e-6) if da is None else da
        sub = self.precursor_mz[lo:hi]
        return np.arange(lo + np.searchsorted(sub, pmz - d), lo + np.searchsorted(sub, pmz + d, "right"))

    def visible(self, exclude: np.ndarray | None) -> np.ndarray | None:
        if exclude is None or not len(exclude):
            return None
        v = np.ones(self.n_spec, bool)
        v[exclude] = False
        return v

    def _sims(self, q: Prepared, pq: np.ndarray, pr: np.ndarray, frag: bool = True):
        """Similarities of pairs (scan pq[t], reference pr[t]), in the given order."""
        n = len(pq)
        if n == 0:
            return np.zeros(0), np.zeros(0), np.zeros(0, np.int32)
        o = np.argsort(pr, kind="stable")
        refs, start = np.unique(pr[o], return_index=True)
        roff = np.append(start, n).astype(np.int64)
        full, fr, nm = _ref_sims(refs.astype(np.int64), roff, pq[o].astype(np.int64), q.f_off, q.f_mz, q.f_p,
                                 q.g_off, q.g_mz, q.g_p, self.peak_off, self.peak_mz, self.peak_in,
                                 self.precursor_mz, frag)
        inv = np.empty(n, np.int64)
        inv[o] = np.arange(n)
        return full[inv], fr[inv], nm[inv]

    # --- masks -----------------------------------------------------------------------------------------------------

    def fast_structure_exclusions(
        self,
        truth_mk,
        own_rows=(),
        *,
        withhold_structure: bool = True,
    ) -> np.ndarray:
        """O(log N) exact own-scan + truth-structure spectrum exclusions (no 1.5 Da copy scan).

        When combined with post-retrieval copy filtering (`COPY_PREC`, `COPY_SIM`, `COPY_MIN_PEAKS`)
        on top-ranked hits, yields bit-identical top-M templates to `eval_exclusions` at ~100x speed.
        """
        out: list[np.ndarray] = []
        if len(own_rows):
            or_parts = []
            for rv in np.asarray(own_rows, np.int64).tolist():
                lo_r = int(np.searchsorted(self._orig_row_sorted, rv, side="left"))
                hi_r = int(np.searchsorted(self._orig_row_sorted, rv, side="right"))
                if hi_r > lo_r:
                    or_parts.append(self._orig_row_order[lo_r:hi_r])
            if or_parts:
                out.append(np.concatenate(or_parts))
        if withhold_structure:
            truths = [truth_mk] if isinstance(truth_mk, bytes | str) else list(truth_mk)
            tid = np.unique(np.array([i for i in (self.key_id(t) for t in truths) if i is not None], np.int64))
            if len(tid):
                t_parts = [
                    self._grp_order[int(self._grp_off[2 * int(k)]) : int(self._grp_off[2 * int(k) + 2])]
                    for k in tid.tolist()
                ]
                if t_parts:
                    out.append(np.concatenate(t_parts))
        return np.unique(np.concatenate(out)).astype(np.int64) if out else np.zeros(0, np.int64)

    def eval_exclusions(self, scans: list[Scan], truth_mk, own_rows=(), *, withhold_structure: bool = False,
                        truth_libs=(), exclude_libs=(), embargo: bool = False,
                        mirror_sim: float | None = None) -> np.ndarray:
        """Spectrum indices an offline query must not see (module docstring). `truth_mk`: the answer's metric key,
        or several (aliases, e.g. tautomer keys that differ between keyings). `withhold_structure`: every spectrum
        of the answer (C2/C3 queries). `truth_libs`: also the answer's spectra in these libraries (a same-lab
        bound). `exclude_libs`: whole libraries. `embargo`: H2-embargoed keys. `mirror_sim`: optional legacy
        truth-structure mirror cutoff (default ``None``, using unified ``is_query_copy_mask`` so legitimate
        cross-lab C1 replicates in ``[0.95, 0.99)`` are kept)."""
        q = prepare(scans)
        out: list[np.ndarray] = []
        if len(own_rows):
            or_parts = []
            for rv in np.asarray(own_rows, np.int64).tolist():
                lo_r = int(np.searchsorted(self._orig_row_sorted, rv, side="left"))
                hi_r = int(np.searchsorted(self._orig_row_sorted, rv, side="right"))
                if hi_r > lo_r:
                    or_parts.append(self._orig_row_order[lo_r:hi_r])
            if or_parts:
                out.append(np.concatenate(or_parts))
        truths = [truth_mk] if isinstance(truth_mk, bytes | str) else list(truth_mk)
        tid = np.unique(np.array([i for i in (self.key_id(t) for t in truths) if i is not None], np.int64))
        lib_ids = {n: i for i, n in enumerate(self.lib_names.tolist())}
        t_all = np.zeros(0, np.int64)
        if len(tid):
            t_parts = [self._grp_order[int(self._grp_off[2 * int(k)]) : int(self._grp_off[2 * int(k) + 2])] for k in tid.tolist()]
            t_all = np.sort(np.concatenate(t_parts)) if t_parts else np.zeros(0, np.int64)
            if withhold_structure and len(t_all):
                out.append(t_all)
            if len(truth_libs) and len(t_all):
                out.append(t_all[np.isin(self.spec_lib[t_all], [lib_ids[n] for n in truth_libs if n in lib_ids])])
        for s in range(len(q.pmz)):
            # Same-precursor + canonical adduct-shift copy windows under ANY structure, plus optional mirror_sim on truth.
            pmz_s = float(q.pmz[s])
            neg_s = bool(q.neg[s])
            win_parts = [self.precursor_window(pmz_s, neg_s, da=COPY_PREC)]
            deltas = COPY_ADDUCT_DELTAS_NEG if neg_s else COPY_ADDUCT_DELTAS_POS
            for d_mass in deltas.tolist():
                w_hi = self.precursor_window(pmz_s + d_mass, neg_s, da=COPY_ADDUCT_TOL)
                if len(w_hi):
                    win_parts.append(w_hi)
                if pmz_s - d_mass > 0.0:
                    w_lo = self.precursor_window(pmz_s - d_mass, neg_s, da=COPY_ADDUCT_TOL)
                    if len(w_lo):
                        win_parts.append(w_lo)
            mine = t_all[self.is_neg[t_all] == neg_s] if (mirror_sim is not None and len(tid)) else np.zeros(0, np.int64)
            if len(mine):
                win_parts.append(mine)
            cand = np.unique(np.concatenate(win_parts)) if any(len(w) for w in win_parts) else np.zeros(0, np.int64)
            if not len(cand):
                continue
            bad = is_query_copy_mask(self, q, cand, scan_idx=s)
            if mirror_sim is not None and len(mine):
                mine_mask = np.isin(cand, mine) & (~bad)
                if np.any(mine_mask):
                    sub_m = cand[mine_mask]
                    full_m, fr_m, _ = self._sims(q, np.full(len(sub_m), s, dtype=np.int64), sub_m, frag=True)
                    bad[mine_mask] |= np.maximum(full_m, fr_m) >= float(mirror_sim)
            if np.any(bad):
                out.append(cand[bad])
        if len(exclude_libs):
            out.append(np.flatnonzero(np.isin(self.spec_lib, [lib_ids[n] for n in exclude_libs if n in lib_ids])))
        if embargo:
            out.append(np.flatnonzero(self.mk_embargo[self.spec_mk]))
        return np.unique(np.concatenate(out)).astype(np.int64) if out else np.zeros(0, np.int64)

    # --- C1 features -----------------------------------------------------------------------------------------------

    def features(self, scans: list[Scan], cand_mks, cand_masses=None, exclude: np.ndarray | None = None,
                 q: Prepared | None = None) -> dict[str, np.ndarray]:
        """Per candidate metric key: c1_has_lib, c1_lib_n, c1_sim_max, c1_sim_mean, c1_frag_max, c1_n_matched,
        c1_isomer_density, c1_log_lr (NaN without a calibration). `cand_masses` (NaN where unknown) default to the
        library's key masses."""
        q = q or prepare(scans)
        K = len(cand_mks)
        vis = self.visible(exclude)
        negs = np.unique(q.neg)
        pq_l, pr_l, pk_l = [], [], []
        for k, mk in enumerate(cand_mks):
            for neg in negs:
                refs = self.spectra_of(mk, bool(neg))
                if vis is not None and len(refs):
                    refs = refs[vis[refs]]
                qi = np.flatnonzero(q.neg == neg)
                if len(refs) and len(qi):
                    pq_l.append(np.repeat(qi, len(refs)))
                    pr_l.append(np.tile(refs, len(qi)))
                    pk_l.append(np.full(len(refs) * len(qi), k))
        out = {c: np.zeros(K) for c in ("c1_sim_max", "c1_sim_mean", "c1_frag_max")}
        out["c1_lib_n"] = np.zeros(K, np.int64)
        out["c1_n_matched"] = np.zeros(K, np.int64)
        if pq_l:
            pq, pr, pk = np.concatenate(pq_l), np.concatenate(pr_l), np.concatenate(pk_l)
            full, frag, nm = self._sims(q, pq, pr)
            np.maximum.at(out["c1_sim_max"], pk, full)
            np.maximum.at(out["c1_frag_max"], pk, frag)
            S = len(q.pmz)
            best = np.full(K * S, -1.0)
            np.maximum.at(best, pk * S + pq, full)
            best = best.reshape(K, S)
            has = best >= 0
            out["c1_sim_mean"] = np.where(has, best, 0).sum(1) / np.maximum(has.sum(1), 1)
            o = np.lexsort((-full, pk))
            first = np.unique(pk[o], return_index=True)[1]
            out["c1_n_matched"][pk[o][first]] = nm[o][first]
            u = np.unique(np.stack([pk, pr], 1), axis=0)
            out["c1_lib_n"] = np.bincount(u[:, 0], minlength=K)
        out["c1_has_lib"] = out["c1_lib_n"] > 0
        ids = [self.key_id(m) for m in cand_mks]
        lib_mass = np.array([self.mk_mass[i] if i is not None else np.nan for i in ids])
        m = lib_mass if cand_masses is None else np.where(np.isfinite(cand_masses), cand_masses, lib_mass)
        out["c1_isomer_density"] = np.where(np.isfinite(m), self.isomer_density(np.nan_to_num(m), exclude), 0)
        out["c1_log_lr"] = self.log_lr(out)
        return out

    def log_lr(self, f: dict[str, np.ndarray]) -> np.ndarray:
        """Calibrated log likelihood ratio: full-model logit minus the baseline logit (`calib_design`); 0 without
        reference spectra, NaN without a calibration."""
        if self.calib is None:
            return np.full(len(f["c1_has_lib"]), np.nan)
        X, _ = calib_design(f["c1_sim_max"], f["c1_frag_max"], f["c1_sim_mean"], f["c1_n_matched"], f["c1_lib_n"])
        c = self.calib
        z = X @ np.asarray(c["coef"]) + c["intercept"] - (calib_base(f["c1_lib_n"]) @ np.asarray(c["base_coef"])
                                                         + c["base_intercept"])
        return np.where(f["c1_has_lib"], z, 0.0)

    # --- injection -------------------------------------------------------------------------------------------------

    def inject(self, scans: list[Scan], hypotheses, ppm: float = TOL_PPM, exclude: np.ndarray | None = None,
               min_sim: float = 0.0) -> list[dict]:
        """Library structures visible to the query (>= 1 non-excluded spectrum) whose neutral mass is within `ppm`
        of a hypothesis mass, with their C1 features. `hypotheses`: iterable of (hyp_id, neutral_mass). Keyed by
        structure mass, not precursor m/z, so a structure recorded only as another adduct still enters. A key
        matching several hypotheses keeps the first."""
        if not scans:
            return []
        q = prepare(scans)
        hidden = set(self.hidden_keys(exclude).tolist())
        seen: dict[int, object] = {}
        for hyp_id, mass in hypotheses:
            for i in self.keys_near_mass(float(mass), ppm).tolist():
                if i not in hidden:
                    seen.setdefault(i, hyp_id)
        if not seen:
            return []
        ids = np.fromiter(seen, np.int64)
        mks = self.mk_keys[ids]
        f = self.features(scans, mks.tolist(), self.mk_mass[ids], exclude, q)
        rows = []
        for j, i in enumerate(ids.tolist()):
            if f["c1_sim_max"][j] < min_sim:
                continue
            rows.append({"metric_key": mks[j].decode(), "smiles": self.smiles(int(self.mk_mol[i])),
                         "hyp_id": seen[i], "neutral_mass": float(self.mk_mass[i]),
                         **{k: v[j].item() for k, v in f.items()}})
        return rows

    # --- reference spectra for E -----------------------------------------------------------------------------------

    def refs(self, scans: list[Scan], R: int = 8, n_prefilter: int = 256, exclude: np.ndarray | None = None,
             c1_share: float = 0.5, n_index: int = 16) -> list[dict]:
        """Top-R reference spectra for the bag: the best precursor-matched ones (route "c1": same polarity, precursor
        within max(.01 Da, 10 ppm), any structure) and the best analogs (route "analog": any precursor, prefiltered
        by shared fragment / neutral-loss bins, rescored by max(fragment, neutral-loss) entropy similarity), up to
        round(R * c1_share) c1 rows first, the rest analogs, deduplicated. Each row: spec, sim, route, neutral_mass
        (exact, of the reference structure), adduct, mol."""
        refs, _ = search_references(
            self, scans, R=R, c1_share=c1_share, n_prefilter=n_prefilter, n_index=n_index, exclude=exclude,
            templates=False,
        )
        return refs


@dataclass
class _Prefilter:
    quota: np.ndarray
    pure: np.ndarray
    restore_order: Callable[[], np.ndarray] | None = None


def _quota_analogs(analog: dict[int, float], blocked: dict, limit: int,
                   selections: list[_Prefilter]) -> list[tuple[int, float]]:
    """Restore dense first-mention order only when it can affect a returned analog.

    A later scan can improve an earlier spectrum into a tie, without changing
    its insertion order. Check final maxima, including the first omitted row.
    """
    if limit <= 0:
        return []
    ranked = sorted(((r, v) for r, v in analog.items() if r not in blocked), key=lambda t: -t[1])
    tied = {v for i, (_, v) in enumerate(ranked[:limit]) if i + 1 < len(ranked) and ranked[i + 1][1] == v}
    if tied:
        exact = {}
        for sel in selections:
            ids = sel.quota.tolist()
            if sel.restore_order is not None and sum(analog[r] in tied for r in ids) >= 2:
                ids = sel.restore_order().tolist()
            for r in ids:
                if r not in blocked:
                    exact[r] = analog[r]
        ranked = sorted(exact.items(), key=lambda t: -t[1])
    return ranked[:limit]


def _quota_refs(lib: Reflib, R: int, share: float, window: dict[int, float], analog: dict[int, float],
                selections: list[_Prefilter]) -> list[dict]:
    c1_rows = sorted(window.items(), key=lambda t: -t[1])
    n_c1 = min(len(c1_rows), round(R * share))
    cand = {r: (v, "c1") for r, v in c1_rows[:n_c1]}
    for r, v in _quota_analogs(analog, cand, R - len(cand), selections):
        cand[r] = (v, "analog")
    for r, v in c1_rows[n_c1:]:
        if len(cand) >= R:
            break
        cand.setdefault(r, (v, "c1"))
    return [{"spec": r, "sim": v, "route": route, "neutral_mass": float(lib.spec_neutral_mass[r]),
             "adduct": str(lib.adduct_names[lib.spec_adduct[r]]), "mol": int(lib.spec_mol[r])}
            for r, (v, route) in cand.items()]


@dataclass
class TemplateMatches:
    """Bag-local template scores after exclusion and before optional copy filtering."""

    lib: Reflib
    query: Prepared
    best: dict[int, tuple[float, str]]

    def select(self, max_templates: int, *, min_abs_dm: float = 0.0, filter_query_copies: bool = False) -> list[dict]:
        if not self.best or max_templates <= 0:
            return []
        lib, q = self.lib, self.query
        ranked = sorted(self.best.items(), key=lambda t: (-t[1][0], t[0]))
        chunk_size = max(int(max_templates) * 4, 32) if filter_query_copies else len(ranked)
        out = []
        for start in range(0, len(ranked), chunk_size):
            chunk = ranked[start:start + chunk_size]
            copies = set()
            if filter_query_copies:
                ids = np.asarray([r for r, (v, _) in chunk if v > 0], np.int64)
                if len(ids):
                    copies = set(ids[is_query_copy_mask(lib, q, ids)].tolist())
            for r, (v, route) in chunk:
                if v <= 0 or r in copies:
                    continue
                pmz = float(lib.precursor_mz[r])
                if min_abs_dm > 0 and abs(float(q.pmz[0]) - pmz) < min_abs_dm:
                    continue
                out.append({"spec": r, "sim": v, "route": route, "precursor_mz": pmz,
                            "neutral_mass": float(lib.spec_neutral_mass[r]),
                            "adduct": str(lib.adduct_names[lib.spec_adduct[r]]), "mol": int(lib.spec_mol[r])})
                if len(out) >= max_templates:
                    return out
        return out


def _analog_prefilter(lib: Reflib, fragment: np.ndarray, intensity: np.ndarray, pmz: float, neg: bool,
                      exclude: np.ndarray | None, n_index: int, n_prefilter: int, quota: bool, templates: bool) -> _Prefilter:
    """Each selector keeps its historical partition. Dense and positive-only ties can pick different spectra."""
    top = np.argsort(-intensity)[:n_index]
    w = np.sqrt(intensity[top])
    w = (w / max(np.linalg.norm(w), 1e-12)).astype(np.float32)
    fb = np.rint(fragment[top] * BIN).astype(np.int32)
    lb = np.rint((pmz - fragment[top]) * BIN).astype(np.int32)

    def accumulate():
        acc = _index_scores(fb, w, lib.frag_bins, lib.frag_off, lib.frag_spec, lib.frag_w, lib.n_spec)
        acc += _index_scores(lb, w, lib.loss_bins, lib.loss_off, lib.loss_spec, lib.loss_w, lib.n_spec)
        if exclude is not None:
            acc[exclude] = 0
        lo, hi = (int(lib.pos_end), lib.n_spec) if neg else (0, int(lib.pos_end))
        acc[:lo] = 0
        acc[hi:] = 0
        return acc

    acc = accumulate()
    pos = np.flatnonzero(acc > 0)
    k = min(n_prefilter, len(pos))
    empty = np.empty(0, np.int64)
    if k == 0:
        return _Prefilter(empty, empty)
    tied = False
    sparse = pos
    if k < len(pos):
        values = acc[pos]
        subset = np.argpartition(-values, k - 1)[:k]
        sparse = pos[subset]
        if quota:
            cutoff = values[subset[-1]]
            tied = np.count_nonzero(values == cutoff) > np.count_nonzero(values[subset] == cutoff)
    pure = sparse if templates else empty
    if not quota:
        return _Prefilter(empty, pure)
    if tied:
        # Membership may differ, so compute both sets before entropy scoring.
        return _Prefilter(np.argpartition(-acc, k - 1)[:k].copy(), pure)
    # Defer order only. Capture the tiny peak bins and weights via accumulate,
    # never a dense score vector or a reference-sized permutation per scan.
    return _Prefilter(sparse, pure, lambda: np.argpartition(-accumulate(), k - 1)[:k].copy())


def _analog_scores(lib: Reflib, q: Prepared, s: int, gm: np.ndarray, gy: np.ndarray, refs: np.ndarray) -> np.ndarray:
    lm, lp = _prep((q.pmz[s] - gm)[::-1], gy[::-1], np.inf)
    args = (lm, lp, refs, lib.peak_off, lib.peak_mz, lib.peak_in, lib.precursor_mz)
    if type(lib) is Reflib:
        sl = slice(q.g_off[s], q.g_off[s + 1])
        return _loss_sims(*args, q.g_mz[sl], q.g_p[sl])
    # Keep adapter-provided similarity implementations for external libraries.
    _, frag, _ = lib._sims(q, np.full(len(refs), s), refs, frag=True)
    return np.maximum(frag, _loss_sims(*args))


def search_references(lib: Reflib, scans: list[Scan], *, R: int | None = 8, templates: bool = True,
                      n_prefilter: int = 256, exclude: np.ndarray | None = None, c1_share: float = 0.5,
                      n_index: int = 16) -> tuple[list[dict], TemplateMatches | None]:
    """Retrieve quota references and/or pure template matches with one index traversal per scan.

    R=None skips quota retrieval. Both selectors use the same query and exclusions.
    Their C1 metrics, analog prefilter tie behavior, and final ordering are distinct.
    """
    quota = R is not None
    q = prepare(scans)
    pool = TemplateMatches(lib, q, {}) if templates else None
    if not scans or (not quota and not templates):
        return [], pool
    if exclude is not None and len(exclude):
        exclude = np.asarray(exclude)
        # Reflib.refs historically accepted NumPy boolean masks and negative
        # row indices. Preserve those semantics and reject invalid rows even
        # when a scan has no fragment peaks.
        if quota and (exclude.dtype.kind not in "iu" or exclude.min() < 0 or exclude.max() >= lib.n_spec):
            exclude = np.flatnonzero(~lib.visible(exclude))
        else:
            exclude = exclude.astype(np.int64, copy=False)
    else:
        exclude = None
    pairs = []
    for s in range(len(q.pmz)):
        rows = lib.precursor_window(q.pmz[s], bool(q.neg[s]))
        if len(rows):
            pairs.append((np.full(len(rows), s), rows))
    window: dict[int, float] = {}
    analog: dict[int, float] = {}
    selections = []
    if pairs:
        pq, pr = (np.concatenate(v) for v in zip(*pairs, strict=True))
        if exclude is not None and len(exclude):
            visible = ~np.isin(pr, exclude)
            pq, pr = pq[visible], pr[visible]
        if len(pr):
            full, frag, _ = lib._sims(q, pq, pr, frag=templates)
            if quota:
                for r, v in zip(pr.tolist(), full.tolist(), strict=True):
                    if v > window.get(r, -1.0):
                        window[r] = v
            if pool is not None:
                for r, v in zip(pr.tolist(), np.maximum(full, frag).tolist(), strict=True):
                    if v > pool.best.get(r, (-1.0, ""))[0]:
                        pool.best[r] = (v, "c1_isomer")

    for s, scan in enumerate(scans):
        mz, y = _clean(scan)
        fr = mz < scan.precursor_mz - FRAG_MARGIN
        gm, gy = mz[fr], y[fr]
        if not len(gm):
            continue
        sel = _analog_prefilter(lib, gm, gy, q.pmz[s], q.neg[s], exclude, n_index, n_prefilter, quota, templates)
        dense, sparse = sel.quota, sel.pure
        if quota:
            selections.append(sel)
        if not len(dense) and not len(sparse):
            continue
        if dense is not sparse and len(dense) and len(sparse):
            refs, order = np.unique(np.concatenate((dense, sparse)), return_inverse=True)
            scores = _analog_scores(lib, q, s, gm, gy, refs)[order]
            quota_scores, pure_scores = scores[:len(dense)], scores[len(dense):]
        else:
            quota_scores = pure_scores = _analog_scores(lib, q, s, gm, gy, dense if quota else sparse)
        if quota:
            for r, v in zip(dense.tolist(), quota_scores.tolist(), strict=True):
                if v > analog.get(r, -1.0):
                    analog[r] = v
        if pool is not None:
            for r, v in zip(sparse.tolist(), pure_scores.tolist(), strict=True):
                if v > pool.best.get(r, (-1.0, ""))[0]:
                    pool.best[r] = (v, "analog")

    return _quota_refs(lib, R, c1_share, window, analog, selections) if quota else [], pool
