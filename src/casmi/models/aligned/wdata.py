"""The writer's batches, from the pack's arrays alone (`casmi.aligned.pack`): no RDKit, no parsing.

A batch is one flat buffer (`casmi.batchbuf`) of one static shape, a `Bucket`: `queries` structures with measured
spectra, `synth` prior structures with synthesised spectra and `alone` prior structures with their formula only, in
that order, every structure at most `length` tokens. Structure lengths are skewed
(median 44 tokens, 1% over 116), so the shapes are a few length buckets of about equal token mass and a row goes to
the shortest that holds it.

Training (`Batches`): a query is a training molecule (half of the draws from Enveda-180 molecules, half from the
rest: the two populations the selection read weighs equally), 1..`spectra` of its training spectra (the count drawn
from the evaluation queries' distribution), one of its spellings: the canonical one half the time (the prior rows'
spelling and the one reads teacher-force, so a likelihood with spectra and one without differ by the spectra and not
by the spelling), a random one otherwise. The formula-only rows are prior structures of the
same bucket, drawn uniformly within it. Batch n of a stream is a function of the stream's seed and n alone, and its
queries, synthesised rows and formula-only rows are separate draws (`Batches`).

Synthesised rows (`SynthStore`, built by `casmi.aligned.synth`): a prior structure with 1..C of its simulated
acquisitions. The simulator gives each acquisition's ions and their probabilities; what a measured spectrum adds to
that is taken from a measured one, a training spectrum of the same adduct and collision energy and about the same
precursor m/z drawn as the template (`Templates`, `synth_peaks`): as many ions as the template has annotated peaks are
drawn in proportion to their probabilities, take the template's annotated weights in order and its mass errors, and
the template's unannotated peaks below the precursor are added as they are. The peaks are then annotated under the
structure's formula like measured ones. Nothing about the noise is a parameter. Known differences from measured
spectra (review, 2026-11-16): a copied unannotated peak fits the new formula by chance less often than measured
noise does; copied isotope peaks no longer sit beside an ion; every structure gets Enveda-180's noise; structures
outside the templates' precursor range (225-544 m/z) take the nearest templates' style.

Reads (`query_batches`): given queries (pack spectrum rows and a molecule each), their batches in the same shapes; the
formula-only half holds the same structures, so one forward pass reads both the conditional and the formula-only
likelihood.

Peaks kept for a query of k spectra: each spectrum's `peaks // k` heaviest by weight (at most the pack's), in m/z
order.
"""

from __future__ import annotations

import contextlib
import mmap
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numba import njit

from casmi.aligned.analog_store import (
    AnalogStore,
    SynthAnalogStore,
    build_single_synth_cc,
    calc_carrier_cos,
    fill_decoy_absent,
    fill_peak_analog,
)
from casmi.aligned.annotate import ERR_UNIT, annotate_top, annotate_top_iso
from casmi.aligned.holdout import bound_store
from casmi.aligned.pack import PEAKS_LOSSLESS, ROLE_TRAIN, WriterPack
from casmi.aligned.parent_context import MEASURED, SLOTS, ParentFit
from casmi.aligned.retriever_fit import PURPOSE as PMI_FIT_PURPOSE
from casmi.aligned.writer import ABSENT, N_ELEMENTS, WriterConfig, c_feat_dim, context_len
from casmi.batchbuf import layout, views
from casmi.chem import ELEMENT_MASSES
from casmi.inverse.annotate import TOL_PPM


@dataclass(frozen=True)
class Bucket:
    length: int  # tokens, BOS and EOS included
    queries: int
    alone: int
    synth: int = 0

    @property
    def evidence(self) -> int:
        """Rows with spectra: the queries, then the synthesised."""
        return self.queries + self.synth

    @property
    def rows(self) -> int:
        return self.evidence + self.alone

    @property
    def ctx_rows(self) -> int:
        """Active analog context slots: packed 50% queries + 25% distractor synth during training; all queries on read."""
        return (self.queries // 2 + self.synth // 4) if self.synth > 0 else self.queries

    def fields(self, c: WriterConfig) -> dict:
        b, s, t, a = self.evidence, c.spectra, c.peaks, c.alts
        out = {"tokens": (np.uint8, (self.rows, self.length)), "formula": (np.int16, (self.rows, N_ELEMENTS)),
               "source": (np.uint8, (b,)), "s_adduct": (np.int16, (b, s)), "s_ce": (np.float32, (b, s, c.energies)), "s_pmz": (np.float32, (b, s)),
               "p_slot": (np.uint8, (b, t)), "p_mz": (np.float32, (b, t)), "p_w": (np.float32, (b, t)),
               "p_n": (np.uint8, (b, t)), "p_alt": (np.uint8, (b, t, a, N_ELEMENTS)), "p_err": (np.int16, (b, t, a)),
               "p_kind": (np.uint8, (b, t, a))}
        if c.lossless:
            out["p_sw"] = (np.float32, (b, t, s))
        if c.context > 0:
            bc = self.ctx_rows
            la = context_len(self.length)
            out |= {
                "c_idx": (np.int64, (bc,)),
                "p_analog": (np.float32, (bc, t, c.context, 4)),
                "c_tok": (np.uint8, (bc, c.context, la)),
                "c_formula": (np.int16, (bc, c.context, N_ELEMENTS)),
                "c_feat": (np.float32, (bc, c.context, c_feat_dim(c))),
            }
        return out


# About 21k target tokens a batch; a third of them queries'.
BUCKETS = (Bucket(56, 256, 384), Bucket(88, 160, 240), Bucket(162, 88, 128))
# With synthesised rows: the same token mass, evidence rows split evenly between measured and synthesised.
SYNTH_BUCKETS = (Bucket(56, 192, 192, 192), Bucket(88, 120, 120, 120), Bucket(162, 64, 64, 64))
# Heavy-NP synth buckets (`analog_v5b`): decouple Bucket-1/2 heavy-NP synth volume (39.6k unique B2 mols) from
# scarce measured Bucket-1/2 queries (only 1,309 measured B2 mols!) so raising `min_bucket2_p` does not memorize B2.
HEAVY_SYNTH_BUCKETS = (Bucket(56, 192, 192, 192), Bucket(88, 72, 120, 168), Bucket(162, 16, 64, 112))
TEMPLATE_WINDOW = 129  # a template is drawn among this many training spectra nearest in precursor m/z
MAX_ERR = TOL_PPM * 1e-6 / ERR_UNIT  # a transferred mass error stays inside the annotator's relative tolerance


@dataclass(frozen=True)
class Shape:
    """A bucket's buffer layout under a model configuration (`casmi.cuda_graph.Shape`)."""
    bucket: Bucket
    config: WriterConfig
    scan_rows: bool = False

    def layout(self):
        fields = self.bucket.fields(self.config)
        if self.scan_rows:
            fields["scan_rows"] = (np.int32, (self.bucket.evidence, self.config.spectra))
        return layout(fields)

    def views(self, buf):
        return views(buf, self.layout()[0])

    def empty(self, pad: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        buf = np.zeros(self.layout()[1], np.uint8)
        v = self.views(buf)
        v["tokens"][:] = pad
        v["s_adduct"][:] = -1
        v["s_ce"][:] = np.nan
        v["p_slot"][:] = ABSENT
        if self.scan_rows:
            v["scan_rows"][:] = -1
        if "c_tok" in v:
            v["c_tok"][:] = pad
            v["c_idx"][:] = np.arange(len(v["c_idx"]), dtype=np.int64)
        return buf, v


@njit(cache=True, nogil=True)
def fill_query(i, rows, quota, peak_off, P_mz, P_w, P_n, P_alt, P_err, P_kind, S_adduct, S_ce, S_pmz,
               s_adduct, s_ce, s_pmz, p_slot, p_mz, p_w, p_n, p_alt, p_err, p_kind):
    """Batch row i's evidence from pack spectra `rows` (one slot each), `quota` heaviest peaks of each, and the
    first s_ce.shape[2] collision energies of each."""
    t = 0
    for slot in range(len(rows)):
        r = rows[slot]
        s_adduct[i, slot] = S_adduct[r]
        s_ce[i, slot] = S_ce[r, :s_ce.shape[2]]
        s_pmz[i, slot] = S_pmz[r]
        a, b = peak_off[r], peak_off[r + 1]
        keep = np.arange(a, b)
        if b - a > quota:
            keep = a + np.sort(np.argsort(-P_w[a:b], kind="mergesort")[:quota])
        for p in keep:
            p_slot[i, t] = slot
            p_mz[i, t] = P_mz[p]
            p_w[i, t] = P_w[p]
            p_n[i, t] = P_n[p]
            p_alt[i, t] = P_alt[p]
            p_err[i, t] = P_err[p]
            p_kind[i, t] = P_kind[p]
            t += 1


@njit(cache=True, nogil=True)
def synth_peaks(ion_mz, ion_logp, gumbel, t_mz, t_w, t_n, t_err, pmz, out_mz, out_w):
    """A synthesised spectrum's peaks (unordered) into out_*; returns their count. ion_* (K,): a simulated
    acquisition's ions (m/z 0: absent) and log probabilities; gumbel (K,) standard Gumbel draws; t_* the template's
    peaks (m/z, weight, subformulas that fit, nearest subformula's mass error in `ERR_UNIT`).

    Ions are drawn without replacement in proportion to probability (the Gumbel order), one per annotated template
    peak; the i-th drawn takes the i-th heaviest annotated weight and that peak's mass error (a low-m/z template
    peak's can exceed the relative tolerance, which is absolute there: clipped to it). The template's unannotated
    peaks below `pmz` follow unchanged."""
    K = len(ion_mz)
    key = np.full(K, -np.inf)
    for j in range(K):
        if ion_mz[j] > 0:
            key[j] = ion_logp[j] + gumbel[j]
    order = np.argsort(-key)
    real = np.flatnonzero(t_n > 0)
    real = real[np.argsort(-t_w[real], kind="mergesort")]
    n = 0
    for j in range(min(len(real), K)):
        ion = order[j]
        if key[ion] == -np.inf:
            break
        out_mz[n] = ion_mz[ion] * (1.0 + min(max(float(t_err[real[j]]), -MAX_ERR), MAX_ERR) * ERR_UNIT)
        out_w[n] = t_w[real[j]]
        n += 1
    for p in range(len(t_mz)):
        if t_n[p] == 0 and t_mz[p] < pmz:
            out_mz[n] = t_mz[p]
            out_w[n] = t_w[p]
            n += 1
    return n


@njit(cache=True, nogil=True)
def copy_peaks(i, rows, quota, peak_off, P_mz, P_w, S_adduct, S_ce, S_pmz, s_adduct, s_ce, s_pmz, p_slot, p_mz, p_w):
    """Batch row i's acquisitions and peaks from pack spectra `rows` (one slot each), `quota` heaviest peaks of
    each and the first s_ce.shape[2] collision energies, without an annotation (`annotate_row` gives one under any
    formula)."""
    t = 0
    for slot in range(len(rows)):
        r = rows[slot]
        s_adduct[i, slot] = S_adduct[r]
        s_ce[i, slot] = S_ce[r, :s_ce.shape[2]]
        s_pmz[i, slot] = S_pmz[r]
        a, b = peak_off[r], peak_off[r + 1]
        keep = np.arange(a, b)
        if b - a > quota:
            keep = a + np.sort(np.argsort(-P_w[a:b], kind="mergesort")[:quota])
        for p in keep:
            p_slot[i, t] = slot
            p_mz[i, t] = P_mz[p]
            p_w[i, t] = P_w[p]
            t += 1


@njit(cache=True, nogil=True)
def _align_peaks_lossless(i, k, s_adduct, cand_slot, cand_mz, cand_w, cand_src, n_cand,
                          p_slot, p_mz, p_w, p_sw):
    """Merge candidate peaks across scans sharing the EXACT same `s_adduct` within max(10 ppm, 2 mDa), keep the top
    `T` unique ions by persistence-weighted max weight, write (p_slot, p_mz, p_w, p_sw) sorted by (adduct_group, mz),
    and return (kept_count, kept_src)."""
    T = p_slot.shape[1]
    S = p_sw.shape[2]
    kept_src = np.full(T, -1, np.int64)
    if n_cand == 0:
        return 0, kept_src
    # Assign each slot 0..k-1 to an adduct group in order of first appearance.
    grp_adduct = np.empty(k, np.int16)
    grp_size = np.zeros(k, np.int64)
    slot_grp = np.empty(k, np.int64)
    n_grp = 0
    for s in range(k):
        ad = s_adduct[i, s]
        found = -1
        for g in range(n_grp):
            if grp_adduct[g] == ad:
                found = g
                break
        if found < 0:
            found = n_grp
            grp_adduct[n_grp] = ad
            n_grp += 1
        slot_grp[s] = found
        grp_size[found] += 1
    # Sort candidates by (adduct_group, mz) stably.
    keys = np.empty(n_cand, np.float64)
    for j in range(n_cand):
        keys[j] = slot_grp[cand_slot[j]] * 1e6 + cand_mz[j]
    order = np.argsort(keys, kind="mergesort")
    # Linear sweep to build same-adduct ion clusters within max(10 ppm, 2 mDa).
    cl_grp = np.empty(n_cand, np.int64)
    cl_rep_slot = np.empty(n_cand, np.int64)
    cl_rep_mz = np.empty(n_cand, np.float64)
    cl_rep_w = np.empty(n_cand, np.float32)
    cl_rep_src = np.empty(n_cand, np.int64)
    cl_sw = np.zeros((n_cand, S), np.float32)
    n_cl = 0
    cur_grp = -1
    anchor_mz = -1.0
    for idx in range(n_cand):
        j = order[idx]
        sl = cand_slot[j]
        g = slot_grp[sl]
        mz = cand_mz[j]
        w = cand_w[j]
        src = cand_src[j]
        tol = max(10e-6 * anchor_mz, 0.002) if anchor_mz > 0.0 else 0.0
        # Never collapse two resolved peaks from the same scan (preserves Orbitrap doublets and makes k=1 exact identity).
        if n_cl == 0 or g != cur_grp or (mz - anchor_mz) > tol or cl_sw[n_cl - 1, sl] > 0.0:
            c = n_cl
            n_cl += 1
            cur_grp = g
            anchor_mz = mz
            cl_grp[c] = g
            cl_rep_slot[c] = sl
            cl_rep_mz[c] = mz
            cl_rep_w[c] = w
            cl_rep_src[c] = src
            cl_sw[c, sl] = w
        else:
            c = n_cl - 1
            cl_sw[c, sl] = w
            if w > cl_rep_w[c]:
                cl_rep_w[c] = w
                cl_rep_slot[c] = sl
                cl_rep_mz[c] = mz
                cl_rep_src[c] = src
    # Score clusters by adduct-size-normalized persistence-weighted max weight.
    cl_imp = np.empty(n_cl, np.float64)
    for c in range(n_cl):
        n_pres = 0
        for s in range(k):
            if cl_sw[c, s] > 0.0:
                n_pres += 1
        cl_imp[c] = cl_rep_w[c] * (1.0 + 0.15 * (n_pres - 1) / grp_size[cl_grp[c]])
    if n_cl > T:
        keep = np.argsort(-cl_imp, kind="mergesort")[:T]
    else:
        keep = np.arange(n_cl, dtype=np.int64)
    n_out = len(keep)
    # Final sort by (adduct_group, rep_mz) so adduct groups remain contiguous for online annotation.
    out_keys = np.empty(n_out, np.float64)
    for idx in range(n_out):
        c = keep[idx]
        out_keys[idx] = cl_grp[c] * 1e6 + cl_rep_mz[c]
    out_ord = np.argsort(out_keys, kind="mergesort")
    for t in range(n_out):
        c = keep[out_ord[t]]
        p_slot[i, t] = cl_rep_slot[c]
        p_mz[i, t] = cl_rep_mz[c]
        p_w[i, t] = cl_rep_w[c]
        for s in range(k):
            p_sw[i, t, s] = cl_sw[c, s]
        kept_src[t] = cl_rep_src[c]
    return n_out, kept_src


@njit(cache=True, nogil=True)
def _select_slot_peaks(a, b, P_w, P_n, P_kind, cap, w_floor, drop_iso, check_iso):
    """Surviving peak indices in [a, b) after optional isotope dropout, weight floor (keeping at least min(n, 6)
    heaviest peaks), and top-`cap` truncation."""
    n = b - a
    if n == 0:
        return np.empty(0, np.int64)
    surv = np.empty(n, np.int64)
    ns = 0
    for p in range(a, b):
        if check_iso and drop_iso and P_n[p] > 0 and P_kind[p, 0] >= 2:
            continue
        surv[ns] = p
        ns += 1
    if ns == 0:
        return np.empty(0, np.int64)
    w = np.empty(ns, np.float32)
    for j in range(ns):
        w[j] = P_w[surv[j]]
    ord_w = np.argsort(-w, kind="mergesort")
    lim = min(ns, cap)
    min_keep = min(lim, 6)
    out = np.empty(lim, np.int64)
    no = 0
    for idx in range(lim):
        j = ord_w[idx]
        if idx < min_keep or w[j] >= w_floor:
            out[no] = surv[j]
            no += 1
    return out[:no]


@njit(cache=True, nogil=True)
def fill_query_lossless(i, rows, cap_per_slot, w_floor_per_slot, drop_iso,
                        peak_off, P_mz, P_w, P_n, P_alt, P_err, P_kind, S_adduct, S_ce, S_pmz,
                        s_adduct, s_ce, s_pmz, p_slot, p_mz, p_w, p_sw, p_n, p_alt, p_err, p_kind):
    """Lossless batch row i from pre-annotated pack spectra `rows`: same-adduct cross-scan peak alignment with
    breakdown weights `p_sw` and optional training density/isotope dropout."""
    k = len(rows)
    total = 0
    for slot in range(k):
        r = rows[slot]
        s_adduct[i, slot] = S_adduct[r]
        s_ce[i, slot] = S_ce[r, :s_ce.shape[2]]
        s_pmz[i, slot] = S_pmz[r]
        total += min(peak_off[r + 1] - peak_off[r], cap_per_slot[slot])
    cand_slot = np.empty(total, np.int64)
    cand_mz = np.empty(total, np.float64)
    cand_w = np.empty(total, np.float32)
    cand_src = np.empty(total, np.int64)
    n_cand = 0
    for slot in range(k):
        r = rows[slot]
        a, b = peak_off[r], peak_off[r + 1]
        keep = _select_slot_peaks(a, b, P_w, P_n, P_kind, cap_per_slot[slot], w_floor_per_slot[slot], drop_iso, True)
        for idx in range(len(keep)):
            p = keep[idx]
            cand_slot[n_cand] = slot
            cand_mz[n_cand] = P_mz[p]
            cand_w[n_cand] = P_w[p]
            cand_src[n_cand] = p
            n_cand += 1
    n_out, kept_src = _align_peaks_lossless(i, k, s_adduct, cand_slot, cand_mz, cand_w, cand_src, n_cand,
                                            p_slot, p_mz, p_w, p_sw)
    for t in range(n_out):
        p = kept_src[t]
        p_n[i, t] = P_n[p]
        p_alt[i, t] = P_alt[p]
        p_err[i, t] = P_err[p]
        p_kind[i, t] = P_kind[p]


@njit(cache=True, nogil=True)
def copy_peaks_lossless(i, rows, cap_per_slot, w_floor_per_slot,
                        peak_off, P_mz, P_w, S_adduct, S_ce, S_pmz,
                        s_adduct, s_ce, s_pmz, p_slot, p_mz, p_w, p_sw):
    """Lossless unannotated batch row i from pack spectra `rows` (for `Lists` and `score._pack`, annotated online by
    `annotate(..., isotopes=True)`)."""
    k = len(rows)
    total = 0
    for slot in range(k):
        r = rows[slot]
        s_adduct[i, slot] = S_adduct[r]
        s_ce[i, slot] = S_ce[r, :s_ce.shape[2]]
        s_pmz[i, slot] = S_pmz[r]
        total += min(peak_off[r + 1] - peak_off[r], cap_per_slot[slot])
    cand_slot = np.empty(total, np.int64)
    cand_mz = np.empty(total, np.float64)
    cand_w = np.empty(total, np.float32)
    cand_src = np.empty(total, np.int64)
    dummy_n = np.empty(0, np.uint8)
    dummy_k = np.empty((0, 1), np.uint8)
    n_cand = 0
    for slot in range(k):
        r = rows[slot]
        a, b = peak_off[r], peak_off[r + 1]
        keep = _select_slot_peaks(a, b, P_w, dummy_n, dummy_k, cap_per_slot[slot], w_floor_per_slot[slot], False, False)
        for idx in range(len(keep)):
            p = keep[idx]
            cand_slot[n_cand] = slot
            cand_mz[n_cand] = P_mz[p]
            cand_w[n_cand] = P_w[p]
            cand_src[n_cand] = p
            n_cand += 1
    _align_peaks_lossless(i, k, s_adduct, cand_slot, cand_mz, cand_w, cand_src, n_cand, p_slot, p_mz, p_w, p_sw)


@njit(cache=True, nogil=True)
def drop_iso_row(i, p_slot, p_mz, p_w, p_sw, p_n, p_alt, p_err, p_kind):
    """Compact out pure isotope peaks (`p_n > 0` and `p_kind[:, 0] >= 2`) from annotated lossless row `i`."""
    T = p_slot.shape[1]
    w_pos = 0
    for r in range(T):
        if p_slot[i, r] == ABSENT:
            break
        if p_n[i, r] > 0 and p_kind[i, r, 0] >= 2:
            continue
        if w_pos != r:
            p_slot[i, w_pos] = p_slot[i, r]
            p_mz[i, w_pos] = p_mz[i, r]
            p_w[i, w_pos] = p_w[i, r]
            p_sw[i, w_pos] = p_sw[i, r]
            p_n[i, w_pos] = p_n[i, r]
            p_alt[i, w_pos] = p_alt[i, r]
            p_err[i, w_pos] = p_err[i, r]
            p_kind[i, w_pos] = p_kind[i, r]
        w_pos += 1
    for r in range(w_pos, T):
        if p_slot[i, r] == ABSENT:
            break
        p_slot[i, r] = ABSENT
        p_mz[i, r] = 0.0
        p_w[i, r] = 0.0
        p_sw[i, r] = 0.0
        p_n[i, r] = 0
        p_alt[i, r] = 0
        p_err[i, r] = 0
        p_kind[i, r] = 0


@njit(cache=True, nogil=True)
def annotate_peaks(i, a, b, formula, deltas, p_mz, p_n, p_alt, p_err, p_kind, isotopes=False):
    """Annotate batch row i's peaks a..b (one spectrum's or adduct group's) under `formula` (int64 element counts)
    and the ion `deltas` of its adduct, from the m/z the model reads."""
    q = b - a
    if q == 0:
        return
    A, E = p_alt.shape[2], p_alt.shape[3]
    alt, err = np.zeros((q, A, E), np.uint8), np.zeros((q, A), np.int16)
    kind, fit = np.zeros((q, A), np.uint8), np.zeros(q, np.uint8)
    if isotopes:
        annotate_top_iso(formula, p_mz[i, a:b].astype(np.float64), deltas, alt, err, kind, fit)
    else:
        annotate_top(formula, p_mz[i, a:b].astype(np.float64), deltas, alt, err, kind, fit)
    p_n[i, a:b] = fit
    p_alt[i, a:b] = alt
    p_err[i, a:b] = err
    p_kind[i, a:b] = kind


@njit(cache=True, nogil=True)
def annotate_row(i, formula, deltas, s_adduct, p_slot, p_mz, p_n, p_alt, p_err, p_kind, isotopes=False):
    """Annotate all of batch row i's peaks under `formula`: each contiguous run sharing an adduct with its row of
    `deltas` ((adducts, 2))."""
    T = p_slot.shape[1]
    a = 0
    while a < T and p_slot[i, a] != ABSENT:
        ad = s_adduct[i, p_slot[i, a]]
        b = a + 1
        while b < T and p_slot[i, b] != ABSENT and s_adduct[i, p_slot[i, b]] == ad:
            b += 1
        annotate_peaks(i, a, b, formula, deltas[ad], p_mz, p_n, p_alt, p_err, p_kind, isotopes)
        a = b


@njit(cache=True, nogil=True)
def synth_slot(i, slot, t, quota, adduct, ce, pmz, ion_mz, ion_logp, gumbel, t_mz, t_w, t_n, t_err,
               s_adduct, s_ce, s_pmz, p_slot, p_mz, p_w):
    """Batch row i's spectrum slot `slot` from one simulated acquisition (`synth_peaks`; `ce` its collision energies,
    s_ce.shape[2] of them), its `quota` heaviest peaks in m/z order from peak position t on, weights relative to the
    heaviest as a measured spectrum's are, without an annotation. Returns the next free peak position."""
    s_adduct[i, slot] = adduct
    s_ce[i, slot] = ce
    s_pmz[i, slot] = pmz
    mz = np.empty(len(ion_mz) + len(t_mz))
    w = np.empty(len(mz), np.float32)
    n = synth_peaks(ion_mz, ion_logp, gumbel, t_mz, t_w, t_n, t_err, pmz, mz, w)
    keep = np.argsort(-w[:n], kind="mergesort")[:quota]
    keep = keep[np.argsort(mz[keep], kind="mergesort")]
    if len(keep) == 0:
        return t
    top = w[keep].max()
    for j in keep:
        p_slot[i, t] = slot
        p_mz[i, t] = mz[j]
        p_w[i, t] = w[j] / top
        t += 1
    return t


class SynthStore:
    """Simulated acquisitions of the pack's prior rows (`casmi.aligned.synth`), memory-mapped: per row and condition
    the acquisition (`cond_*`; `cond_pmz` the exact ion m/z) and whether it has any ion (`present`); the ions of the
    present ones, K a condition by descending probability (`ion_mz`, `ion_logp`: row `at[row, condition]`);
    `adduct_line` each adduct's ion m/z as a line in the neutral mass."""

    def __init__(self, path: Path):
        self.path = Path(path)
        eligibility = self.path / "eligible.npy"
        self.eligible = np.load(eligibility, mmap_mode="r") if eligibility.exists() else None
        self.rows = np.load(self.path / "rows.npy", mmap_mode="r") if self.eligible is not None else None
        for k in ("cond_adduct", "cond_ce", "cond_pmz", "present", "adduct_line"):
            setattr(self, k, np.load(self.path / f"{k}.npy", mmap_mode="r"))
        self.at = np.load(self.path / "c_at.npy", mmap_mode="r")
        if self.rows is not None and (self.rows.ndim != 1 or self.rows.dtype.kind not in "iu"
                                      or len(self.rows) != len(self.present) or (self.rows[1:] <= self.rows[:-1]).any()
                                      or self.eligible.ndim != 1 or self.eligible.dtype != np.dtype(bool)
                                      or self.present.shape != self.at.shape or self.present.shape != self.cond_adduct.shape):
            raise ValueError("invalid writer synthetic projection")
        for k in ("ion_mz", "ion_logp"):  # random row access; avoid MADV_WILLNEED (6 GB) thrashing tight cgroup caps
            x = np.load(self.path / f"c_{k}.npy", mmap_mode="r")
            if getattr(x, "_mmap", None) is not None:
                x._mmap.madvise(mmap.MADV_RANDOM)
            setattr(self, k, x)

    def position(self, prior_row: int) -> int:
        if self.rows is None:
            return prior_row
        pos = int(np.searchsorted(self.rows, prior_row))
        if pos == len(self.rows) or self.rows[pos] != prior_row:
            raise ValueError(f"synthetic row {prior_row} was not staged for this writer stream")
        return pos

    def energies(self, width: int) -> np.ndarray:
        """(n, C, width) each condition's collision energies: the first alone (`cond_ce`, width 1) or the first
        `width` of all of them (`cond_energies`, memory-mapped)."""
        if width == 1:
            return self.cond_ce[..., None]
        return np.load(self.path / "cond_energies.npy", mmap_mode="r")[..., :width]


class Templates:
    """The training spectra whose peak counts, weights, mass errors and unannotated peaks synthesised spectra take
    (`synth_peaks`): those of Enveda-180 molecules, the instrument the simulated conditions are drawn from. A
    template shares the simulated acquisition's adduct and collision energies (which set a measured spectrum's weight
    profile: the precursor's weight falls from .57 under 25 eV to 0 over 45), the first `energies` of them (1: the
    first alone, which puts stepped 20/40/60 eV templates in 61% of the [M+H]+ "20 eV" stratum), where that stratum
    has `TEMPLATE_WINDOW` spectra, and is drawn among the `TEMPLATE_WINDOW` nearest in precursor m/z.

    `ppm[row]` is a template's precursor error: its measured precursor m/z against its molecule's ion under its
    adduct (`lines`: `casmi.aligned.synth.adduct_lines`), in ppm. A simulated precursor takes it; exact, it would
    tell its structure's formula from every other formula of the mass, as no measured precursor does."""

    def __init__(self, pack: WriterPack, lines: np.ndarray, energies: int = 1, public: bool = False):
        from casmi.chem import ELEMENT_MASSES

        self.public = public
        train_rows = np.flatnonzero((np.asarray(pack.s_role) & ROLE_TRAIN) > 0)
        is_e180 = pack.molecules["e180"].to_numpy()[np.asarray(pack.s_mol)[train_rows]]
        rows = train_rows[is_e180]
        el_m = np.asarray(ELEMENT_MASSES)
        m_f = np.asarray(pack.m_formula, np.float64)
        s_mol = np.asarray(pack.s_mol)
        s_ad = np.asarray(pack.s_adduct)
        s_pmz = np.asarray(pack.s_pmz)
        s_ce = np.asarray(pack.s_ce)

        self.ppm = np.full(len(pack.s_mol), np.nan)
        ppm_rows = train_rows if public else rows
        mass = m_f[s_mol[ppm_rows]] @ el_m
        line = lines[s_ad[ppm_rows]]
        exact = line[:, 0] + line[:, 1] * mass
        self.ppm[ppm_rows] = (s_pmz[ppm_rows] / exact - 1) * 1e6

        def _build_pool(pool_rows: np.ndarray):
            pool_rows = pool_rows[np.argsort(s_pmz[pool_rows], kind="stable")]
            pool_all = (pool_rows, s_pmz[pool_rows])
            keys = np.c_[s_ad[pool_rows], self._level(s_ce[pool_rows, :energies])]
            strata_u, which, size = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
            strata_d = {}
            for k in np.flatnonzero(size >= TEMPLATE_WINDOW):
                members = which == k
                strata_d[self._key(strata_u[k, 0], strata_u[k, 1:])] = (pool_rows[members], pool_all[1][members])
            return pool_all, strata_d

        self.all, self.strata = _build_pool(rows)
        self.by_adduct: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        e_rows, e_masses = self.all
        e_ads = s_ad[e_rows]
        e_u, e_wh, e_sz = np.unique(e_ads, return_inverse=True, return_counts=True)
        for k in np.flatnonzero(e_sz >= TEMPLATE_WINDOW):
            m = e_wh == k
            self.by_adduct[int(e_u[k])] = (e_rows[m], e_masses[m])
        self.pub_all = None
        self.pub_strata: dict = {}
        self.pub_by_adduct: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if public:
            pub_rows = train_rows[~is_e180]
            pub_ok = np.isfinite(self.ppm[pub_rows]) & (np.abs(self.ppm[pub_rows]) <= 25.0)
            pub_rows = pub_rows[pub_ok]
            if len(pub_rows) >= TEMPLATE_WINDOW:
                self.pub_all, self.pub_strata = _build_pool(pub_rows)
                p_rows, p_masses = self.pub_all
                p_ads = s_ad[p_rows]
                ads_u, ad_which, ad_sz = np.unique(p_ads, return_inverse=True, return_counts=True)
                for k in np.flatnonzero(ad_sz >= TEMPLATE_WINDOW):
                    m = ad_which == k
                    self.pub_by_adduct[int(ads_u[k])] = (p_rows[m], p_masses[m])

    @staticmethod
    def _level(ce):
        """Collision energies as a stratum key (none or unknown: -1)."""
        return np.where(np.isfinite(ce), np.round(ce, 1), -1.0)

    @staticmethod
    def _key(adduct, level) -> tuple:
        return int(adduct), *map(float, level)

    def draw(self, adduct: int, ce: np.ndarray, pmz: float, rng: np.random.Generator) -> int:
        """A pack spectrum row of the acquisition's stratum (`ce`: its first `energies` collision energies) with a
        precursor m/z near `pmz`."""
        use_pub = False
        if self.public and self.pub_all is not None:
            p_pub = 0.90 if pmz > 544.0 else 0.50
            use_pub = bool(rng.random() < p_pub)
        key = self._key(adduct, self._level(np.atleast_1d(ce)))
        if use_pub:
            rows, masses = self.pub_strata.get(key) or self.pub_by_adduct.get(int(adduct), self.pub_all)
        else:
            rows, masses = self.strata.get(key) or self.by_adduct.get(int(adduct), self.all)
        window = min(TEMPLATE_WINDOW, len(rows))
        first = min(max(int(np.searchsorted(masses, pmz)) - window // 2, 0), len(rows) - window)
        return int(rows[first + rng.integers(window)])


def draw_synth_conditions(rng: np.random.Generator, counts: np.ndarray, available: np.ndarray) -> np.ndarray:
    count = min(int(rng.choice(len(counts), p=counts)), len(available))
    return np.sort(rng.choice(available, count, replace=False))


def no_aug(k: int, cap: int = PEAKS_LOSSLESS) -> tuple[np.ndarray, np.ndarray, bool]:
    """Deterministic (no dropout) per-slot caps, weight floors, and isotope dropout flag for lossless reads."""
    return np.full(k, cap, np.int64), np.zeros(k, np.float32), False


def draw_aug(rng: np.random.Generator, k: int, cap: int = PEAKS_LOSSLESS, aug_rate: float = 0.5) -> tuple[np.ndarray, np.ndarray, bool]:
    """Training density/floor dropout (log-uniform k in [12, cap] + optional hard cap-30 slice when aug_rate > 0.5
    to protect `top30` density invariance) and independent isotope-peak dropout (p=0.5)."""
    u = rng.random()
    if aug_rate > 0.5 and u < 0.15:
        caps = np.full(k, min(30, cap), np.int64)
        floors = np.zeros(k, np.float32)
    elif u < aug_rate:
        caps = np.rint(np.exp(rng.uniform(np.log(12.0), np.log(float(cap)), size=k))).astype(np.int64)
        floors = np.sqrt(np.exp(rng.uniform(np.log(1e-4), np.log(2e-2), size=k))).astype(np.float32)
    else:
        caps = np.full(k, cap, np.int64)
        floors = np.zeros(k, np.float32)
    drop_iso = bool(rng.random() < 0.5)
    return caps, floors, drop_iso


@njit(cache=True, nogil=True)
def _synth_slot_filter(slot, cap, w_floor, ion_mz, ion_logp, gumbel, t_mz, t_w, t_n, t_err, pmz,
                       cand_slot, cand_mz, cand_w, n_cand):
    """Synthesise one slot's peaks, normalise by max weight, apply cap & weight floor (keeping at least min(n, 6)),
    and append into flat candidate buffers. Returns updated `n_cand`."""
    mz = np.empty(len(ion_mz) + len(t_mz))
    w = np.empty(len(mz), np.float32)
    n = synth_peaks(ion_mz, ion_logp, gumbel, t_mz, t_w, t_n, t_err, pmz, mz, w)
    if n == 0:
        return n_cand
    top = np.float32(0.0)
    for j in range(n):
        if w[j] > top:
            top = w[j]
    if top > 0.0:
        inv = np.float32(1.0) / top
        for j in range(n):
            w[j] *= inv
    ord_w = np.argsort(-w[:n], kind="mergesort")
    lim = min(n, cap)
    min_keep = min(lim, 6)
    for idx in range(lim):
        j = ord_w[idx]
        if idx < min_keep or w[j] >= w_floor:
            cand_slot[n_cand] = slot
            cand_mz[n_cand] = mz[j]
            cand_w[n_cand] = w[j]
            n_cand += 1
    return n_cand


class SynthRows:
    """Synthesised spectra of prior rows as batch rows (the module's "Synthesised rows"): `has` the rows the store
    holds an acquisition of."""

    def __init__(self, path: Path, pack: WriterPack, config: WriterConfig, counts: np.ndarray,
                 public_templates: bool = False):
        self.store, self.pack, self.config, self.counts = SynthStore(path), pack, config, counts
        self.templates = Templates(pack, self.store.adduct_line, config.energies, public=public_templates)
        self.energies = self.store.energies(config.energies)
        eligible = self.store.eligible
        if eligible is None:
            eligible = np.asarray(self.store.present).any(1)
        if len(eligible) != len(pack.prior_off) - 1 or bool(pack.guard) != (self.store.eligible is not None):
            raise ValueError("the synthesised store is of another pack's prior rows or guard")
        self.has = eligible & ~pack.synth_held
        self.ions = self.store.ion_mz.shape[1]

    def plan(self, r: int, rng: np.random.Generator, *, single_scan_p: float = 0.0) -> list[tuple]:
        """Pre-draw one prior row's synthetic slots (adduct, energies, pmz, template, at_idx, gumbel) using the exact
        RNG call sequence of `fill`, so the caller can issue parallel `posix_fadvise` prefetch before touching peaks."""
        store = self.store
        pos = store.position(r)
        conds = np.flatnonzero(store.present[pos])
        if not len(conds):
            raise ValueError("the requested prior row has no synthetic acquisition")
        if single_scan_p > 0.0 and len(conds) > 1 and rng.random() < single_scan_p:
            selected = np.array([conds[int(rng.integers(len(conds)))]], dtype=np.int64)
        else:
            selected = draw_synth_conditions(rng, self.counts, conds)
        slots = []
        for cond in selected:
            at_idx = int(store.at[pos, cond])
            if at_idx < 0:
                raise ValueError("a requested synthetic acquisition was not staged for this writer stream")
            pmz, adduct = float(store.cond_pmz[pos, cond]), int(store.cond_adduct[pos, cond])
            energies = self.energies[pos, cond]
            template = self.templates.draw(adduct, energies, pmz, rng)
            pmz *= 1 + self.templates.ppm[template] * 1e-6  # as measured
            gumbel = rng.gumbel(size=self.ions)
            slots.append((adduct, energies, pmz, template, at_idx, gumbel))
        return slots

    def fill_planned(self, v: dict, i: int, slots: list[tuple], aug_rng: np.random.Generator | None = None,
                     aug_rate: float = 0.5) -> bool:
        """Fill batch row i from pre-drawn `slots` (`plan`); bitwise identical to `fill`."""
        store, pack = self.store, self.pack
        v["source"][i] = 1
        k = len(slots)
        if not self.config.lossless:
            t = 0
            for slot, (adduct, energies, pmz, template, at_idx, gumbel) in enumerate(slots):
                a, z = pack.peak_off[template], pack.peak_off[template + 1]
                t = synth_slot(i, slot, t, self.config.peaks // k, adduct, energies, pmz,
                               store.ion_mz[at_idx], store.ion_logp[at_idx].astype(np.float32),
                               gumbel, pack.p_mz[a:z], pack.p_w[a:z], pack.p_n[a:z], pack.p_err[a:z, 0],
                               *_acquired(v))
            return False
        caps, floors, drop_iso = draw_aug(aug_rng, k, aug_rate=aug_rate) if aug_rng is not None else no_aug(k)
        max_cand = int(caps.sum())
        cand_slot = np.empty(max_cand, np.int64)
        cand_mz = np.empty(max_cand, np.float64)
        cand_w = np.empty(max_cand, np.float32)
        n_cand = 0
        for slot, (adduct, energies, pmz, template, at_idx, gumbel) in enumerate(slots):
            a, z = pack.peak_off[template], pack.peak_off[template + 1]
            v["s_adduct"][i, slot] = adduct
            v["s_ce"][i, slot] = energies
            v["s_pmz"][i, slot] = pmz
            n_cand = _synth_slot_filter(
                slot, int(caps[slot]), np.float32(floors[slot]),
                store.ion_mz[at_idx], store.ion_logp[at_idx].astype(np.float32),
                gumbel, pack.p_mz[a:z], pack.p_w[a:z], pack.p_n[a:z], pack.p_err[a:z, 0], pmz,
                cand_slot, cand_mz, cand_w, n_cand,
            )
        if n_cand:
            cand_src = np.full(n_cand, -1, np.int64)
            _align_peaks_lossless(i, k, v["s_adduct"], cand_slot[:n_cand], cand_mz[:n_cand], cand_w[:n_cand],
                                  cand_src, n_cand, v["p_slot"], v["p_mz"], v["p_w"], v["p_sw"])
        return drop_iso

    def fill(self, v: dict, i: int, r: int, rng: np.random.Generator, aug_rng: np.random.Generator | None = None) -> bool:
        """Batch row i's acquisitions and peaks (unannotated) from 1..C of prior row r's simulated acquisitions, the
        count drawn from `counts`, each precursor with its template's error; the row's `source` is set. Returns
        whether pure isotope peaks should be dropped after annotation (lossless training augmentation)."""
        return self.fill_planned(v, i, self.plan(r, rng), aug_rng)


def _acquired(v: dict) -> tuple:
    return tuple(v[k] for k in ("s_adduct", "s_ce", "s_pmz", "p_slot", "p_mz", "p_w"))


def _acquired_lossless(v: dict) -> tuple:
    return tuple(v[k] for k in ("s_adduct", "s_ce", "s_pmz", "p_slot", "p_mz", "p_w", "p_sw"))


def _targets_lossless(v: dict) -> tuple:
    return tuple(v[k] for k in ("s_adduct", "s_ce", "s_pmz", "p_slot", "p_mz", "p_w", "p_sw", "p_n", "p_alt", "p_err", "p_kind"))


def annotate(v: dict, i: int, formula: np.ndarray, deltas: np.ndarray, isotopes: bool = False) -> None:
    """Annotate batch row i's peaks under `formula` (`annotate_row`); its annotation fields must be zero."""
    annotate_row(i, np.asarray(formula, np.int64), deltas, v["s_adduct"], v["p_slot"], v["p_mz"], v["p_n"], v["p_alt"],
                 v["p_err"], v["p_kind"], isotopes)


def _evidence(pack: WriterPack) -> tuple:
    return (pack.peak_off, pack.p_mz, pack.p_w, pack.p_n, pack.p_alt, pack.p_err, pack.p_kind, pack.s_adduct,
            pack.s_ce, pack.s_pmz)


def _targets(v: dict) -> tuple:
    return tuple(v[k] for k in ("s_adduct", "s_ce", "s_pmz", "p_slot", "p_mz", "p_w", "p_n", "p_alt", "p_err", "p_kind"))


def bucket_of(length: np.ndarray, buckets: tuple[Bucket, ...]) -> np.ndarray:
    """The first bucket holding each length (len(buckets): none does)."""
    return np.searchsorted(np.array([b.length for b in buckets]), length, side="left")


def measured_neutral_mass(adduct: np.ndarray, pmz: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """Use the same precursor-only mass calculation as the native blind FormulaHead."""
    valid = adduct >= 0
    offset, scale = np.moveaxis(lines[adduct.clip(0, len(lines) - 1)], -1, 0)
    neutral = np.maximum((pmz.astype(np.float64) - offset) / np.maximum(scale, .1), 0.)
    return np.where(valid, neutral, 0.).sum(-1) / np.maximum(valid.sum(-1), 1)


def spectra_counts(pack: WriterPack) -> np.ndarray:
    """P(a query has k spectra), k = 0.., from the evaluation queries."""
    n = pack.queries.filter(set="eval")["spectra"].list.len().to_numpy()
    return np.bincount(n[n > 0]) / (n > 0).sum()


def draw_rows(rng: np.random.Generator, rows: np.ndarray, np_rows: np.ndarray, n: int, np_share: float) -> np.ndarray:
    """`n` prior rows: each among `np_rows` (the natural products of `rows`) with probability `np_share`, else among
    all of `rows`, uniformly either way. The competition's truths are mostly natural-product database rows, 1 in 22
    of the prior: the share is how much of the training a run spends on that catalogue."""
    out = rows[rng.integers(len(rows), size=n)]
    if np_share:
        catalogue = rng.random(n) < np_share
        out[catalogue] = np_rows[rng.integers(len(np_rows), size=int(catalogue.sum()))]
    return out


def focus_shares(share: float, bucket_p: np.ndarray, synth: np.ndarray, n_focus: np.ndarray) -> np.ndarray:
    """Per bucket, the share of its synthesised rows `focus_rows` replaces so that every focus row expects the same
    draws whatever its bucket: bucket b gives its focus rows bucket_p[b] * synth[b] * s_b / n_focus[b] draws a batch,
    so s_b is proportional to n_focus[b] / (bucket_p[b] * synth[b]), scaled to `share` in the bucket that needs the
    most (no bucket's share exceeds `share`). A bucket without focus rows replaces none."""
    rate = np.divide(n_focus, bucket_p * synth, out=np.zeros(len(n_focus)), where=(bucket_p * synth) > 0)
    return share * rate / rate.max() if rate.max() > 0 else np.zeros(len(n_focus))


def focus_rows(rng: np.random.Generator, drawn: np.ndarray, focus: np.ndarray, share: float) -> np.ndarray:
    """`drawn` with each row replaced, with probability `share`, by one of `focus` drawn uniformly (none: as drawn).
    Its own generator: the rows not replaced are the stream's without a focus, batch for batch."""
    if not share or not len(focus):
        return drawn
    out = drawn.copy()
    swap = rng.random(len(out)) < share
    out[swap] = focus[rng.integers(len(focus), size=int(swap.sum()))]
    return out


def spelling_draws(m_sp: np.ndarray, canonical: np.ndarray, mols: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The spelling a query of each of `mols` is written in, from two uniform draws a query: its canonical one (its
    first) when the molecule has one and u < .5, else one of its spellings uniformly by v."""
    first, n = m_sp[mols], m_sp[mols + 1] - m_sp[mols]
    return np.where(canonical[mols] & (u < 0.5), first, first + np.minimum((v * n).astype(np.int64), n - 1))


def query_buckets(m_sp: np.ndarray, sp_off: np.ndarray, canonical: np.ndarray, mols: np.ndarray, groups: list[np.ndarray],
                  buckets: tuple[Bucket, ...]) -> np.ndarray:
    """P(a training query's spelling falls in each bucket), exactly, under the draw `Batches` makes (a population of
    `groups` with probability one half each, a molecule uniformly within it, a spelling by `spelling_draws`)."""
    first, n = m_sp[mols], m_sp[mols + 1] - m_sp[mols]
    spellings = np.repeat(first, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    owner = np.repeat(np.arange(len(mols)), n)
    p = (1 - 0.5 * canonical[mols][owner]) / n[owner] + 0.5 * (canonical[mols][owner] & (spellings == first[owner]))
    b = bucket_of(sp_off[spellings + 1] - sp_off[spellings], buckets)
    per_mol = np.zeros((len(mols), len(buckets) + 1))
    np.add.at(per_mol, (owner, b), p)
    return sum(0.5 * per_mol[g].mean(0) for g in groups)[: len(buckets)]


class OwnerEpoch:
    """Random-access measured-owner order for fixed Writer batch shapes.

    A molecule keeps the bucket of its first spelling when it fits. Molecules
    whose first spelling is too long fall back to their shortest fitting bucket.
    Each epoch shuffles the bucket batches and the owners within each bucket.
    Tail padding and the heavy-bucket floor cycle through the shuffled owners.
    """

    def __init__(self, m_sp: np.ndarray, sp_off: np.ndarray, canonical: np.ndarray, mols: np.ndarray,
                 buckets: tuple[Bucket, ...], seed: int, min_bucket2_p: float):
        first = m_sp[mols]
        size = m_sp[mols + 1] - first
        starts = np.cumsum(size) - size
        index = np.repeat(np.arange(len(mols)), size)
        spellings = np.arange(len(index)) + (first - starts)[index]
        by_spelling = bucket_of(sp_off[spellings + 1] - sp_off[spellings], buckets)
        shortest = np.full(len(mols), len(buckets))
        np.minimum.at(shortest, index, by_spelling)
        home = shortest.copy()
        has_spelling = size > 0
        home[has_spelling] = by_spelling[starts[has_spelling]]
        home = np.where(home < len(buckets), home, shortest)

        admitted = (by_spelling == home[index]) & (by_spelling < len(buckets))
        counts = np.bincount(index[admitted], minlength=len(mols))
        self.spellings = spellings[admitted]
        self.offsets = np.r_[0, np.cumsum(counts)]
        supported = np.flatnonzero(counts)
        self.canonical = np.zeros(len(mols), dtype=bool)
        self.canonical[supported] = (canonical[mols[supported]]
                                     & (self.spellings[self.offsets[supported]] == first[supported]))
        self.rows = tuple(np.flatnonzero(home == b) for b in range(len(buckets)))
        self.owners_per_bucket = tuple(map(len, self.rows))
        self.owners = len(supported)
        self.unsupported_owners = len(mols) - self.owners
        if not self.owners:
            raise ValueError("the measured owner roster has no spelling in the Writer buckets")
        self.seed = seed
        self.batch_sizes = np.array([bucket.queries for bucket in buckets])
        if not (self.batch_sizes > 0).all():
            raise ValueError("owner epochs require measured rows in every batch shape")
        n_batches = (np.asarray(self.owners_per_bucket) + self.batch_sizes - 1) // self.batch_sizes
        if min_bucket2_p and len(buckets) >= 3 and n_batches[2]:
            other = int(n_batches.sum() - n_batches[2])
            if other:
                target = int(other * min_bucket2_p / (1 - min_bucket2_p))
                target += target / (other + target) < min_bucket2_p
                n_batches[2] = max(n_batches[2], target)
        self.bucket_steps = tuple(map(int, n_batches))
        self.steps = sum(self.bucket_steps)
        self.visits = int(n_batches @ self.batch_sizes)
        self._geometry = np.repeat(np.arange(len(buckets)), n_batches)
        self._epoch = -1

    def _buckets(self, epoch: int) -> np.ndarray:
        return np.random.default_rng([self.seed, 2, epoch]).permutation(self._geometry)

    def visits_before(self, step: int) -> int:
        """Measured row visits before this absolute batch cursor, including repeated owners."""
        epoch, within = divmod(step, self.steps)
        return epoch * self.visits + int(self.batch_sizes[self._buckets(epoch)[:within]].sum())

    def batch(self, step: int, rng: np.random.Generator) -> tuple[int, np.ndarray, np.ndarray]:
        epoch, within = divmod(step, self.steps)
        if epoch != self._epoch:
            self._epoch = epoch
            self._schedule = self._buckets(epoch)
            self._local = np.empty(self.steps, dtype=np.int64)
            self._owners = tuple(np.random.default_rng([self.seed, 2, epoch, b + 1]).permutation(rows)
                                 for b, rows in enumerate(self.rows))
            for b, count in enumerate(self.bucket_steps):
                self._local[self._schedule == b] = np.arange(count)
        b = int(self._schedule[within])
        width = int(self.batch_sizes[b])
        lo = int(self._local[within]) * width
        owners = self._owners[b]
        selected = owners[np.arange(lo, lo + width) % len(owners)]
        first = self.offsets[selected]
        count = self.offsets[selected + 1] - first
        draw = rng.integers(count)
        draw[self.canonical[selected] & (rng.random(width) < 0.5)] = 0
        return b, selected, self.spellings[first + draw]


class _BatchPrefetcher:
    """Issues parallel `posix_fadvise(POSIX_FADV_WILLNEED)` for a single batch's exact mmap byte slices before the
    Numba fill loop touches them, turning thousands of QD=1 random NVMe page faults into one parallel queue without
    evicting page cache or using extra host RAM."""

    def __init__(self, pack: WriterPack, synth: SynthStore | None = None, analog: AnalogStore | None = None):
        self._fds: dict[str, tuple[int, int, int]] = {}
        if not hasattr(os, "posix_fadvise"):
            return
        for k in ("p_mz", "p_w", "p_n", "p_alt", "p_err", "p_kind"):
            p = pack.path / f"{k}.npy"
            if p.exists():
                arr = getattr(pack, k)
                hdr = p.stat().st_size - arr.nbytes
                self._fds[k] = (os.open(p, os.O_RDONLY), arr.strides[0], hdr)
        if synth is not None:
            for k, attr in (("c_ion_mz", "ion_mz"), ("c_ion_logp", "ion_logp")):
                p = synth.path / f"{k}.npy"
                if p.exists():
                    arr = getattr(synth, attr)
                    hdr = p.stat().st_size - arr.nbytes
                    self._fds[k] = (os.open(p, os.O_RDONLY), arr.strides[0], hdr)
        if analog is not None:
            for k in ("cc_mz", "cc_w", "train_nb", "train_sim"):
                p = analog.path / f"{k}.npy"
                if p.exists():
                    arr = getattr(analog, k)
                    hdr = p.stat().st_size - arr.nbytes
                    self._fds[k] = (os.open(p, os.O_RDONLY), arr.strides[0], hdr)

    def prefetch_train_nb(self, mols: np.ndarray) -> None:
        if not self._fds:
            return
        willneed = os.POSIX_FADV_WILLNEED
        fadvise = os.posix_fadvise
        specs = [self._fds[k] for k in ("train_nb", "train_sim") if k in self._fds]
        for m in mols:
            mi = int(m)
            for fd, stride, hdr in specs:
                fadvise(fd, hdr + mi * stride, stride, willneed)

    def prefetch_analog_mols(self, cc_off: np.ndarray, mols_list: list[np.ndarray]) -> None:
        if not self._fds:
            return
        willneed = os.POSIX_FADV_WILLNEED
        fadvise = os.posix_fadvise
        specs = [self._fds[k] for k in ("cc_mz", "cc_w") if k in self._fds]
        for sel_m in mols_list:
            for rm in sel_m:
                r = int(rm)
                if r < 0:
                    continue
                a, z = int(cc_off[4 * r]), int(cc_off[4 * r + 4])
                n = z - a
                if n > 0:
                    for fd, stride, hdr in specs:
                        fadvise(fd, hdr + a * stride, n * stride, willneed)

    def prefetch_query_scans(self, peak_off: np.ndarray, chosen_list: list[np.ndarray]) -> None:
        if not self._fds:
            return
        willneed = os.POSIX_FADV_WILLNEED
        fadvise = os.posix_fadvise
        specs = [self._fds[k] for k in ("p_mz", "p_w", "p_n", "p_alt", "p_err", "p_kind") if k in self._fds]
        for rows in chosen_list:
            for r in rows:
                a, z = int(peak_off[r]), int(peak_off[r + 1])
                n = z - a
                if n > 0:
                    for fd, stride, hdr in specs:
                        fadvise(fd, hdr + a * stride, n * stride, willneed)

    def prefetch_synth_slots(self, peak_off: np.ndarray, s_plan: list[tuple[int, list[tuple]]]) -> None:
        if not self._fds:
            return
        willneed = os.POSIX_FADV_WILLNEED
        fadvise = os.posix_fadvise
        ion_specs = [self._fds[k] for k in ("c_ion_mz", "c_ion_logp") if k in self._fds]
        tmpl_specs = [self._fds[k] for k in ("p_mz", "p_w", "p_n", "p_err") if k in self._fds]
        for _, slots in s_plan:
            for _, _, _, template, at_idx, _ in slots:
                for fd, stride, hdr in ion_specs:
                    fadvise(fd, hdr + at_idx * stride, stride, willneed)
                a, z = int(peak_off[template]), int(peak_off[template + 1])
                n = z - a
                if n > 0:
                    for fd, stride, hdr in tmpl_specs:
                        fadvise(fd, hdr + a * stride, n * stride, willneed)

    def prefetch_synth_at(self, at_indices: list[int]) -> None:
        if not self._fds or not at_indices:
            return
        willneed = os.POSIX_FADV_WILLNEED
        fadvise = os.posix_fadvise
        ion_specs = [self._fds[k] for k in ("c_ion_mz", "c_ion_logp") if k in self._fds]
        for at_idx in at_indices:
            if at_idx >= 0:
                for fd, stride, hdr in ion_specs:
                    fadvise(fd, hdr + at_idx * stride, stride, willneed)

    def close(self) -> None:
        for fd, _, _ in self._fds.values():
            with contextlib.suppress(OSError):
                os.close(fd)
        self._fds.clear()

    def __del__(self) -> None:
        self.close()


STREAMS = ("bucket", "queries", "synth", "alone", "focus", "aug", "ctx")  # a batch's independent draws (`Batches`)


def fill_analog_slots(
    v: dict[str, np.ndarray],
    ctx_i: int,
    ev_i: int,
    q_mass: float,
    nb_mols: np.ndarray,
    nb_sims: np.ndarray,
    m_sp: np.ndarray,
    sp_off: np.ndarray,
    sp_tok: np.ndarray,
    m_formula: np.ndarray,
    analog: AnalogStore,
    *,
    preserve_slots: bool = False,
    slot_kind: float = 0.0,
) -> None:
    """Populate batch context row `ctx_i` (pointing to evidence row `ev_i`) with up to `K` analogs (`nb_mols`,
    `nb_sims` (K, 2)), skipping any analog whose canonical spelling exceeds the slot's token capacity `L_a`,
    and computing exact carrier-class ModiFinder peak-shift features against `v`'s peaks at `ev_i`.
    `preserve_slots` leaves holes for other parents and for withheld donors."""
    v["c_idx"][ctx_i] = ev_i
    K = v["c_tok"].shape[1]
    la = v["c_tok"].shape[2]
    is_v2 = v["c_feat"].shape[-1] >= 6
    chosen_mols = np.full(K, -1, np.int64)
    chosen_masses = np.zeros(K, np.float64)
    r = 0
    for idx in range(len(nb_mols)):
        if preserve_slots:
            r = idx
        if r >= K:
            break
        m = int(nb_mols[idx])
        if m < 0:
            continue
        sp = int(m_sp[m])
        a, b = int(sp_off[sp]), int(sp_off[sp + 1])
        ln = b - a
        if ln <= 0 or ln > la:
            continue
        v["c_tok"][ctx_i, r, :ln] = sp_tok[a:b]
        v["c_formula"][ctx_i, r] = m_formula[m]
        v["c_feat"][ctx_i, r, 0] = nb_sims[idx, 0]
        v["c_feat"][ctx_i, r, 1] = nb_sims[idx, 1]
        if is_v2:
            v["c_feat"][ctx_i, r, 5] = slot_kind
        chosen_mols[r] = m
        chosen_masses[r] = float(analog.m_mass[m])
        r += 1
    if not (chosen_mols >= 0).any():
        return
    # Count non-absent peaks in evidence row `ev_i`
    q_peaks = int((v["p_slot"][ev_i] != ABSENT).sum())
    if q_peaks <= 0:
        return
    fill_peak_analog(
        ev_i, ctx_i, q_peaks, v["p_slot"], v["p_mz"], v["p_w"], v["s_adduct"],
        analog.adduct_carrier, q_mass, chosen_mols, chosen_masses,
        analog.cc_off, analog.cc_mz, analog.cc_w,
        v["p_analog"], v["c_feat"][:, :, 2:4],
    )
    if is_v2:
        fill_decoy_absent(
            ev_i, ctx_i, q_peaks, v["p_slot"], v["p_mz"], v["s_adduct"],
            analog.adduct_carrier, q_mass, chosen_mols, chosen_masses,
            analog.cc_off, analog.cc_mz, analog.cc_w,
            v["c_feat"][:, :, 4],
        )


def fill_synth_iso_slot(
    v: dict[str, np.ndarray],
    ctx_i: int,
    ev_i: int,
    slot_r: int,
    q_mass: float,
    nb_pos: int,
    synth_store: SynthStore,
    pack: WriterPack,
    prior_off: np.ndarray,
    adduct_carrier: np.ndarray,
    *,
    slot_kind: float = 1.0,
) -> bool:
    """Populate a single context slot `slot_r` in row `ctx_i` with a same-formula `SynthStore` isomer seed `nb_pos`,
    aligning its `v4-mle` simulated fragment peaks against query row `ev_i` (`p_analog`, `sim_cos`, `frac_direct_w`,
    `frac_decoy_absent`, `slot_kind`). Returns True if populated."""
    la = v["c_tok"].shape[2]
    r_nb = int(synth_store.rows[nb_pos]) if synth_store.rows is not None else int(nb_pos)
    a, b = int(prior_off[r_nb]), int(prior_off[r_nb + 1])
    ln = b - a
    if ln <= 0 or ln > la:
        return False
    v["c_idx"][ctx_i] = ev_i
    v["c_tok"][ctx_i, slot_r, :ln] = pack.prior_tok[a:b]
    v["c_formula"][ctx_i, slot_r] = pack.prior_formula[r_nb]
    is_v2 = v["c_feat"].shape[-1] >= 6
    if is_v2:
        v["c_feat"][ctx_i, slot_r, 5] = slot_kind
    q_peaks = int((v["p_slot"][ev_i] != ABSENT).sum())
    if q_peaks <= 0:
        return True
    cc_off, cc_mz, cc_w = build_single_synth_cc(
        synth_store.cond_adduct[nb_pos], synth_store.present[nb_pos], synth_store.at[nb_pos],
        synth_store.ion_mz, synth_store.ion_logp, adduct_carrier,
    )
    if len(cc_mz) == 0:
        return True
    one_mol = np.zeros(1, dtype=np.int64)
    one_mass = np.array([q_mass], dtype=np.float64)
    tmp_pa = np.zeros((1, v["p_analog"].shape[1], 1, 4), dtype=np.float32)
    tmp_fr = np.zeros((1, 1, 2), dtype=np.float32)
    fill_peak_analog(
        ev_i, 0, q_peaks, v["p_slot"], v["p_mz"], v["p_w"], v["s_adduct"],
        adduct_carrier, q_mass, one_mol, one_mass, cc_off, cc_mz, cc_w, tmp_pa, tmp_fr,
    )
    v["p_analog"][ctx_i, :, slot_r, :] = tmp_pa[0, :, 0, :]
    sim_cos = float(calc_carrier_cos(
        ev_i, q_peaks, v["p_slot"], v["p_mz"], v["p_w"], v["s_adduct"], adduct_carrier, 0, cc_off, cc_mz, cc_w,
    ))
    v["c_feat"][ctx_i, slot_r, 0] = sim_cos
    v["c_feat"][ctx_i, slot_r, 1] = sim_cos
    v["c_feat"][ctx_i, slot_r, 2] = tmp_fr[0, 0, 0]
    v["c_feat"][ctx_i, slot_r, 3] = 0.0
    if is_v2:
        tmp_abs = np.zeros((1, 1), dtype=np.float32)
        fill_decoy_absent(
            ev_i, 0, q_peaks, v["p_slot"], v["p_mz"], v["s_adduct"],
            adduct_carrier, q_mass, one_mol, one_mass, cc_off, cc_mz, cc_w, tmp_abs,
        )
        v["c_feat"][ctx_i, slot_r, 4] = tmp_abs[0, 0]
    return True


class Batches(torch.utils.data.IterableDataset):
    """The stream of (bucket index, buffer) training batches from batch `start` on. Batch n is a function of
    (`seed`, n) alone: DataLoader worker w of W makes batches start + w, start + w + W, ..., which the loader's round
    robin returns in order, so the stream is the same under any worker count and a run resumed at batch n continues it
    exactly.

    A batch draws its bucket in proportion to the batches of it that drawn queries fill (`query_buckets` over the
    bucket's query rows: the rate a stream filling every bucket as queries come makes them), then its queries, its synthesised rows and its formula-only rows,
    each from its own generator (`STREAMS`, seeded (seed, 0, n, stream); `Lists` seeds (seed, 1, ...): every key
    has four entries, so no two collide, as keys of different lengths can when one ends in zeros): two recipes that differ in one of them (say
    `np_share`, which draws the prior rows) see the same queries, batch for batch. A query of the drawn bucket is a
    query drawn as the module's "Training" says and kept if its spelling falls in the bucket (rejection: the kept
    ones follow the same distribution restricted to the bucket). The prior rows (synthesised and formula-only) are
    drawn by `draw_rows` with `np_share`; with a `focus` (an .npy of prior rows), each synthesised row is then one of
    the focus rows of its bucket with that bucket's probability (`focus_shares`: `focus_share` in the bucket that
    needs the most, less in the others, so each focus row expects the same draws; `focus_rows`). Under a `holdout`
    (`casmi.aligned.holdout`) the pack is its held-out view: no query, template, prior row or synthesised spectrum of
    a held-out structure is drawn; a relaxed hold-out admits only the store it binds (`holdout.bound_store`).
    With `owner_epochs`, the measured half uses `OwnerEpoch` for complete passes and its count mix comes from
    admitted training scans. Synthetic and formula-only rows keep their independent draws."""

    def __init__(self, path, config: WriterConfig, buckets: tuple[Bucket, ...] = BUCKETS, seed: int = 0,
                 synth: Path | None = None, np_share: float = 0.0, start: int = 0, holdout: Path | None = None,
                 focus: Path | None = None, focus_share: float = 0.0, analog_store: Path | None = None,
                 parents: ParentFit | None = None, synth_analog: Path | None = None,
                 public_templates: bool = False, ce_drop_p: float = 0.0,
                 min_bucket2_p: float = 0.0, single_scan_p: float = 0.0, aug_rate: float = 0.5,
                 all_measured_context: bool = False, owner_epochs: bool = False,
                 analog_adduct_lines: np.ndarray | None = None, scan_rows: bool = False,
                 certified_analogs: bool = False, external_context: bool = False):
        if all_measured_context and (synth is not None or parents is not None or not config.context):
            raise ValueError("full measured analog context requires measured-only native writer batches")
        if (synth is None) != all(b.synth == 0 for b in buckets):
            raise ValueError("synthesised rows need a store, and a store buckets that hold them")
        if (focus is None) != (focus_share == 0) or (focus is not None and synth is None):
            raise ValueError("a focus needs its rows, a share and a synthesised store")
        if config.context > 0 and analog_store is None and not external_context:
            raise ValueError("WriterConfig.context > 0 requires an analog_store path")
        if config.parent_context != (parents is not None):
            raise ValueError("parent-context batches require a paired writer configuration and a sealed parent tape")
        if parents is not None and (config.context != SLOTS or not config.lossless or holdout is not None
                                    or np_share or any(b.synth or b.alone for b in buckets)):
            raise ValueError("paired parent batches use the sealed lossless measured cohort only")
        if owner_epochs and parents is not None:
            raise ValueError("owner epochs use the pack's measured training role")
        if certified_analogs and (synth is not None or parents is not None or not config.context):
            raise ValueError("certified analog batches require measured-only native writer context")
        self.path, self.config, self.buckets, self.seed, self.synth = path, config, buckets, seed, synth
        self.np_share, self.start, self.holdout = np_share, start, holdout
        self.focus, self.focus_share = focus, focus_share
        self.analog_store = Path(analog_store) if analog_store is not None else None
        self.synth_analog = Path(synth_analog) if synth_analog is not None else None
        self.public_templates = bool(public_templates)
        self.ce_drop_p = float(ce_drop_p)
        self.min_bucket2_p = float(min_bucket2_p)
        self.single_scan_p = float(single_scan_p)
        self.aug_rate = float(aug_rate)
        self.parents = parents
        self.all_measured_context = all_measured_context
        self.owner_epochs = owner_epochs
        self.analog_adduct_lines = analog_adduct_lines
        self.scan_rows = scan_rows
        self.certified_analogs = certified_analogs
        self.external_context = bool(external_context)
        self.owner_epoch = None
        bound_store(holdout, synth)
        self._ready = False

    def __getstate__(self) -> dict:
        """What a worker is sent: the arguments, not the arrays a process prepares for itself."""
        keep = ("path", "config", "buckets", "seed", "synth", "np_share", "start", "holdout", "focus",
                "focus_share", "analog_store", "synth_analog", "public_templates", "ce_drop_p",
                "min_bucket2_p", "single_scan_p", "aug_rate", "parents", "all_measured_context", "owner_epochs",
                "analog_adduct_lines", "scan_rows", "certified_analogs", "external_context")
        return {k: self.__dict__[k] for k in keep} | {"_ready": False, "owner_epoch": None}

    def prepare_owner_epoch(self, pack: WriterPack | None = None, mols: np.ndarray | None = None) -> OwnerEpoch:
        """Read the measured roster and static schedule without preparing synthetic loaders."""
        if not self.owner_epochs:
            raise ValueError("the writer batch stream does not use owner epochs")
        if self.owner_epoch is None:
            if pack is None:
                pack = WriterPack(self.path, self.holdout)
            if mols is None:
                mols, _ = pack.train_spectra()
            self.owner_epoch = OwnerEpoch(pack.m_sp, pack.sp_off, pack.molecules["canonical"].to_numpy(),
                                          mols, self.buckets, self.seed, self.min_bucket2_p)
        return self.owner_epoch

    def _prepare(self) -> None:
        """The pack's arrays, once a process (a worker's first batch)."""
        pack, c = WriterPack(self.path, self.holdout), self.config
        self.pack, self.pad = pack, pack.vocab.pad
        self.measured_prior = bool(pack.guard and pack.guard.get("purpose") == PMI_FIT_PURPOSE)
        self.parent_arrays = self.parents.open(pack, self.analog_store) if self.parents is not None else None
        if self.parent_arrays is None:
            self.mols, self.off = pack.train_spectra()
            self.rows = pack.train_rows
            counts = (np.bincount(np.minimum(np.diff(self.off), c.spectra), minlength=c.spectra + 1)
                      if self.measured_prior or self.owner_epochs else spectra_counts(pack)[: c.spectra + 1])
        else:
            self.mols, self.off, self.rows = self.parent_arrays.mols, self.parent_arrays.scan_off, self.parent_arrays.scans
            counts = np.bincount(np.minimum(np.diff(self.off), c.spectra), minlength=c.spectra + 1)
        e180 = pack.molecules["e180"].to_numpy()[self.mols]
        self.groups = [np.flatnonzero(e180), np.flatnonzero(~e180)]
        if (self.parent_arrays is not None or self.measured_prior) and any(not len(g) for g in self.groups):
            only = np.arange(len(self.mols))
            self.groups = [only, only]
        self.counts = counts / counts.sum()
        self.m_sp, self.sp_off, self.sp_tok = np.asarray(pack.m_sp), np.asarray(pack.sp_off), pack.sp_tok
        self.m_formula = np.asarray(pack.m_formula)
        self.canonical = pack.molecules["canonical"].to_numpy()
        self.prior_off = np.asarray(pack.prior_off)
        needs_prior = self.parent_arrays is None and not self.measured_prior and any(
            b.alone or b.synth for b in self.buckets
        )
        if needs_prior:
            prior_bucket = np.where(pack.prior_held, len(self.buckets), bucket_of(np.diff(self.prior_off), self.buckets))
            self.prior_rows = [np.flatnonzero(prior_bucket == b) for b in range(len(self.buckets))]
            is_np = np.asarray(pack.prior_np)
            self.prior_np = [rows[is_np[rows]] for rows in self.prior_rows]
        self.evidence = _evidence(pack)
        self.deltas = np.asarray(pack.adduct_deltas)
        self.analog = AnalogStore(self.analog_store) if (c.context > 0 and self.analog_store is not None) else None
        self.el_mass = np.asarray(ELEMENT_MASSES, np.float64)
        self._prior_key = None
        self._m_key = None
        if self.analog is not None and self.synth is not None:
            pk_path, mk_path = pack.path / "prior_key.npy", pack.path / "m_key.npy"
            if pk_path.exists() and mk_path.exists():
                self._prior_key = np.load(pk_path, mmap_mode="r")
                self._m_key = np.load(mk_path, mmap_mode="r")
        self.synth_an = None
        if self.synth is not None:
            self.synth_source = SynthRows(self.synth, pack, c, self.counts, public_templates=self.public_templates)
            if c.context > 0 and self.synth_analog is not None:
                expected_sha = pack.guard["cohort_sha256"] if pack.guard else None
                self.synth_an = SynthAnalogStore(self.synth_analog, expected_cohort_sha=expected_sha)
                n_synth_rows = len(self.synth_source.store.present)
                if len(self.synth_an.iso_nb) != n_synth_rows or len(self.synth_an.lib_nb) != n_synth_rows:
                    raise ValueError(
                        f"synth/synth_analog row count mismatch: {n_synth_rows} vs "
                        f"iso={len(self.synth_an.iso_nb)} lib={len(self.synth_an.lib_nb)}"
                    )
                sb_dig = self.synth_an.meta.get("synth_build_digest")
                sb_path = self.synth / "build.json"
                if sb_dig and sb_path.exists():
                    from casmi import receipt
                    if sb_dig != receipt.file_digest(sb_path):
                        raise ValueError(
                            f"synth_analog {self.synth_analog} was not built from synth store {self.synth}!"
                        )
            self.synth_rows = [rows[self.synth_source.has[rows]] for rows in self.prior_rows]
            self.synth_np = [rows[is_np[rows]] for rows in self.synth_rows]
            assert all(len(rows) for rows in self.synth_rows), "a bucket without a synthesised structure"
            assert not self.np_share or all(len(rows) for rows in self.synth_np), "a bucket without a synthesised natural product"
            focus = np.unique(np.load(self.focus)) if self.focus is not None else np.zeros(0, np.int64)
            assert self.synth_source.has[focus].all(), "a focus row without synthesised spectra under the pack's hold-out"
            self.synth_focus = [np.intersect1d(rows, focus) for rows in self.synth_rows]
        assert not (needs_prior and self.np_share) or all(len(rows) for rows in self.prior_np), "a bucket without a natural product"
        if not self.owner_epochs or self.measured_prior:
            self.query_p = query_buckets(self.m_sp, self.sp_off, self.canonical, self.mols, self.groups, self.buckets)
        if self.owner_epochs:
            epoch = self.prepare_owner_epoch(pack, self.mols)
            self.bucket_p = np.asarray(epoch.bucket_steps) / epoch.steps
        else:
            share = self.query_p / np.array([b.queries for b in self.buckets])
            if (self.parent_arrays is not None or self.measured_prior) and not (share > 0).any():
                raise ValueError("the guarded parent fit has no queries within the writer length buckets")
            self.bucket_p = share / share.sum()
            if (self.min_bucket2_p > 0.0 and len(self.bucket_p) >= 3
                    and self.query_p[2] > 0.0 and self.bucket_p[2] < self.min_bucket2_p):
                # Floor Bucket-2 (>=550 Da heavy NPs) & Bucket-1 exposure without starving Bucket-0
                p2 = float(self.min_bucket2_p)
                p1 = max(float(self.bucket_p[1]), min(0.25, 1.0 - p2 - 0.50))
                p0 = max(0.05, 1.0 - p1 - p2)
                bp = np.array([p0, p1, p2], dtype=np.float64)
                self.bucket_p = bp / bp.sum()
        if self.synth is not None:
            n_focus = np.array([len(rows) for rows in self.synth_focus])
            self.focus_p = focus_shares(self.focus_share, self.bucket_p, np.array([b.synth for b in self.buckets]), n_focus)
        self.shapes = [Shape(b, c, self.scan_rows) for b in self.buckets]
        self._prefetch = _BatchPrefetcher(pack, self.synth_source.store if self.synth is not None else None, self.analog)
        self._ready = True

    def _queries(self, rng: np.random.Generator, b: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        """`n` queries whose spelling falls in bucket b: their indices into `mols` and their spellings."""
        js, spellings = [], []
        kept = 0
        while kept < n:
            m = max(64, int(1.25 * (n - kept) / self.query_p[b]))
            other = rng.random(m) < 0.5
            within = [g[rng.integers(len(g), size=m)] for g in self.groups]
            j = np.where(other, within[1], within[0])
            sp = spelling_draws(self.m_sp, self.canonical, self.mols[j], rng.random(m), rng.random(m))
            ok = bucket_of(self.sp_off[sp + 1] - self.sp_off[sp], self.buckets) == b
            js.append(j[ok])
            spellings.append(sp[ok])
            kept += int(ok.sum())
        return np.concatenate(js)[:n], np.concatenate(spellings)[:n]

    def batch(self, n: int) -> tuple[int, torch.Tensor]:
        """Batch n of the stream."""
        if not self._ready:
            self._prepare()
        c, pack = self.config, self.pack
        rng = {name: np.random.default_rng([self.seed, 0, n, i]) for i, name in enumerate(STREAMS)}
        q = rng["queries"]
        if self.owner_epoch is not None:
            b, js, spellings = self.owner_epoch.batch(n, q)
        else:
            b = int(rng["bucket"].choice(len(self.buckets), p=self.bucket_p))
            js, spellings = self._queries(q, b, self.buckets[b].queries)
        bucket = self.buckets[b]
        self._last_query_mols = self.mols[js]
        buf, v = self.shapes[b].empty(self.pad)
        aug = rng["aug"]
        q_chosen = []
        for j in js:
            own = self.rows[self.off[j]:self.off[j + 1]]
            if self.single_scan_p > 0.0 and len(own) > 1 and q.random() < self.single_scan_p:
                k = 1
            else:
                k = min(int(q.choice(len(self.counts), p=self.counts)), len(own))
            q_chosen.append(np.sort(q.choice(own, k, replace=False)))
        self._prefetch.prefetch_query_scans(pack.peak_off, q_chosen)
        s_plan: list[tuple[int, list[tuple]]] = []
        if bucket.synth:
            s = rng["synth"]
            drawn = draw_rows(s, self.synth_rows[b], self.synth_np[b], bucket.synth, self.np_share)
            s_single_p = min(1.0, 1.25 * self.single_scan_p) if self.single_scan_p > 0.0 else 0.0
            for r in focus_rows(rng["focus"], drawn, self.synth_focus[b], self.focus_p[b]):
                s_plan.append((int(r), self.synth_source.plan(int(r), s, single_scan_p=s_single_p)))
            self._prefetch.prefetch_synth_slots(pack.peak_off, s_plan)
        for i, (j, spelling, chosen) in enumerate(zip(js, spellings, q_chosen, strict=True)):
            mol = self.mols[j]
            tok = self.sp_tok[self.sp_off[spelling]:self.sp_off[spelling + 1]]
            v["tokens"][i, :len(tok)] = tok
            v["formula"][i] = self.m_formula[mol]
            if self.scan_rows:
                v["scan_rows"][i, :len(chosen)] = chosen
            if c.lossless:
                caps, floors, drop_iso = draw_aug(aug, len(chosen), aug_rate=self.aug_rate)
                fill_query_lossless(i, chosen, caps, floors, drop_iso, *self.evidence, *_targets_lossless(v))
            else:
                fill_query(i, chosen, c.peaks // len(chosen), *self.evidence, *_targets(v))
        if self.parent_arrays is not None:
            parents = self.parent_arrays
            plan = [parents.draw(int(m), rng["ctx"]) for m in self.mols[js]]
            measured = [np.where(kind == MEASURED, indices, -1) for indices, kind in plan]
            an = self.analog
            self._prefetch.prefetch_analog_mols(an.cc_off, measured)
            no_similarity = np.zeros((SLOTS, 2), np.float32)
            for i, (m, (indices, kind), donors) in enumerate(zip(self.mols[js], plan, measured, strict=True)):
                fill_analog_slots(v, i, i, float(an.m_mass[m]), donors, no_similarity, self.m_sp, self.sp_off,
                                  self.sp_tok, self.m_formula, an, preserve_slots=True)
                parents.fill_database(v, i, indices, kind)
        elif c.context > 0 and self.analog is not None:
            ctx_rng = rng["ctx"]
            an = self.analog
            la = v["c_tok"].shape[2]
            q_act = bucket.queries if self.all_measured_context else bucket.queries // 2
            self._prefetch.prefetch_train_nb(self.mols[js[:q_act]])
            q_an_plan: list[tuple[int, float, np.ndarray, np.ndarray]] = []
            masses = (measured_neutral_mass(v["s_adduct"][:q_act], v["s_pmz"][:q_act], self.analog_adduct_lines)
                      if self.analog_adduct_lines is not None else an.m_mass[self.mols[js[:q_act]]])
            for i in range(q_act):
                mol = int(self.mols[js[i]])
                k_draw = int(ctx_rng.integers(1, c.context + 1))
                u_sk = ctx_rng.random()
                skip = 0 if u_sk < 0.70 else (1 if u_sk < 0.90 else 2)
                row_nb = an.train_nb[mol]
                row_sim = an.train_sim[mol]
                prefer_non_e180 = bool(an.m_e180[mol] and ctx_rng.random() < 0.25)
                cand_m, cand_s = [], []
                for idx in range(skip, len(row_nb)):
                    rm = int(row_nb[idx])
                    if rm < 0:
                        break
                    if an.m_canon_len[rm] <= 0 or an.m_canon_len[rm] > la:
                        continue
                    if prefer_non_e180 and an.m_e180[rm]:
                        continue
                    cand_m.append(rm)
                    cand_s.append(row_sim[idx])
                    if len(cand_m) >= k_draw:
                        break
                # Backfill with clean distractors (20% per-slot distractor swap: half uniform, half near-mass +-30 Da
                # hard negatives so the reliability gate learns to reject near-mass false-positive analogs)
                q_mass = float(masses[i])
                sel_m = np.full(k_draw, -1, np.int64)
                sel_s = np.zeros((k_draw, 2), np.float32)
                if self.certified_analogs:
                    sel_m[:len(cand_m)] = cand_m
                    sel_s[:len(cand_s)] = np.asarray(cand_s).reshape(-1, 2)
                    q_an_plan.append((i, q_mass, sel_m, sel_s))
                    continue
                for r_i in range(k_draw):
                    if r_i < len(cand_m) and ctx_rng.random() >= 0.20:
                        sel_m[r_i] = cand_m[r_i]
                        sel_s[r_i] = cand_s[r_i]
                    else:
                        if ctx_rng.random() < 0.50:
                            lo = int(np.searchsorted(an.clean_mass_sorted, q_mass - 30.0))
                            hi = int(np.searchsorted(an.clean_mass_sorted, q_mass + 30.0))
                            rm = int(an.clean_mols_by_mass[ctx_rng.integers(lo, hi)]) if hi > lo else int(an.clean_mols[ctx_rng.integers(len(an.clean_mols))])
                        else:
                            rm = int(an.clean_mols[ctx_rng.integers(len(an.clean_mols))])
                        if rm != mol and an.m_canon_len[rm] <= la:
                            sel_m[r_i] = rm
                q_an_plan.append((i, q_mass, sel_m, sel_s))
            self._prefetch.prefetch_analog_mols(an.cc_off, [x[2] for x in q_an_plan])
            for i, q_mass, sel_m, sel_s in q_an_plan:
                fill_analog_slots(v, i, i, q_mass, sel_m, sel_s,
                                  self.m_sp, self.sp_off, self.sp_tok, self.m_formula, an)
        at = bucket.queries
        if bucket.synth:
            for i, (r, slots) in enumerate(s_plan, at):
                tok = pack.prior_tok[self.prior_off[r]:self.prior_off[r + 1]]
                v["tokens"][i, :len(tok)] = tok
                v["formula"][i] = pack.prior_formula[r]
                drop_iso = self.synth_source.fill_planned(v, i, slots, aug if c.lossless else None, aug_rate=self.aug_rate)
                annotate(v, i, pack.prior_formula[r], self.deltas, isotopes=c.lossless)
                if c.lossless and drop_iso:
                    drop_iso_row(i, v["p_slot"], v["p_mz"], v["p_w"], v["p_sw"], v["p_n"], v["p_alt"], v["p_err"], v["p_kind"])
            if c.context > 0 and self.analog is not None:
                ctx_rng = rng["ctx"]
                an = self.analog
                san = self.synth_an
                la = v["c_tok"].shape[2]
                q_act = bucket.queries // 2
                s_act = bucket.synth // 4
                masses = (measured_neutral_mass(v["s_adduct"][at:at + s_act], v["s_pmz"][at:at + s_act],
                                                self.analog_adduct_lines)
                          if self.analog_adduct_lines is not None else None)

                def _draw_clean_distractor(r_prior: int, q_mass: float) -> int:
                    if ctx_rng.random() < 0.50:
                        lo = int(np.searchsorted(an.clean_mass_sorted, q_mass - 30.0))
                        hi = int(np.searchsorted(an.clean_mass_sorted, q_mass + 30.0))
                        rm = int(an.clean_mols_by_mass[ctx_rng.integers(lo, hi)]) if hi > lo else int(an.clean_mols[ctx_rng.integers(len(an.clean_mols))])
                    else:
                        rm = int(an.clean_mols[ctx_rng.integers(len(an.clean_mols))])
                    same_self = (
                        self._prior_key is not None
                        and self._m_key is not None
                        and self._prior_key[r_prior] == self._m_key[rm]
                    )
                    if not same_self and 0 < an.m_canon_len[rm] <= la:
                        return rm
                    return -1

                s_an_plan: list[tuple[int, int, float, np.ndarray, np.ndarray, bool, float]] = []
                s_iso_plan: list[tuple[int, int, float, list[tuple[int, int]]]] = []
                for j_s in range(s_act):
                    ev_i = at + j_s
                    ctx_i = q_act + j_s
                    v["c_idx"][ctx_i] = ev_i
                    r = s_plan[j_s][0]
                    q_mass = float(masses[j_s] if masses is not None else
                                   pack.prior_formula[r].astype(np.float64) @ self.el_mass)
                    if san is None:
                        k_draw = int(ctx_rng.integers(1, min(3, c.context + 1)))
                        sel_m = np.full(k_draw, -1, np.int64)
                        sel_s = np.zeros((k_draw, 2), np.float32)
                        for r_i in range(k_draw):
                            sel_m[r_i] = _draw_clean_distractor(r, q_mass)
                        s_an_plan.append((ctx_i, ev_i, q_mass, sel_m, sel_s, False, 0.0))
                        continue

                    pos = self.synth_source.store.position(r)
                    u_mode = ctx_rng.random()
                    has_lib = int(san.lib_nb[pos, 0]) >= 0
                    has_iso = int(san.iso_nb[pos, 0]) >= 0

                    if u_mode < 0.35 and has_lib:
                        # 35%: real clean_lib ModiFinder measured analogs (slot_kind = 0)
                        k_draw = int(ctx_rng.integers(1, c.context + 1))
                        skip = 0 if ctx_rng.random() < 0.75 else 1
                        row_nb = san.lib_nb[pos]
                        row_sim = san.lib_sim[pos]
                        cand_m, cand_s = [], []
                        for idx in range(skip, len(row_nb)):
                            rm = int(row_nb[idx])
                            if rm < 0:
                                break
                            if 0 < an.m_canon_len[rm] <= la:
                                cand_m.append(rm)
                                cand_s.append(row_sim[idx])
                                if len(cand_m) >= k_draw:
                                    break
                        sel_m = np.full(k_draw, -1, np.int64)
                        sel_s = np.zeros((k_draw, 2), np.float32)
                        for r_i in range(k_draw):
                            if r_i < len(cand_m) and ctx_rng.random() >= 0.20:
                                sel_m[r_i] = cand_m[r_i]
                                sel_s[r_i] = cand_s[r_i]
                            else:
                                sel_m[r_i] = _draw_clean_distractor(r, q_mass)
                        s_an_plan.append((ctx_i, ev_i, q_mass, sel_m, sel_s, False, 0.0))
                    elif u_mode < 0.70 and has_iso:
                        # 35%: same-formula isomer DB seeds (slot_kind = 1): half focused hybrid [DB1, L1..], half multi-seed [DB1..k]
                        k_draw = int(ctx_rng.integers(1, c.context + 1))
                        u_sk = ctx_rng.random()
                        skip = 0 if u_sk < 0.70 else (1 if u_sk < 0.90 else 2)
                        row_iso = san.iso_nb[pos]
                        iso_cands = [int(row_iso[idx]) for idx in range(skip, len(row_iso)) if int(row_iso[idx]) >= 0]
                        if not iso_cands:
                            iso_cands = [int(row_iso[0])]
                        hybrid = bool(has_lib and k_draw >= 2 and ctx_rng.random() < 0.50)
                        if hybrid:
                            # Slot 0: focused isomer DB seed (kind=1); slots 1..k_draw-1: clean_lib measured analogs (kind=0)
                            s_iso_plan.append((ctx_i, ev_i, q_mass, [(0, iso_cands[0])]))
                            sel_m = np.full(c.context, -1, np.int64)
                            sel_s = np.zeros((c.context, 2), np.float32)
                            row_lib = san.lib_nb[pos]
                            row_lsim = san.lib_sim[pos]
                            lib_cands, lib_sims = [], []
                            for idx in range(len(row_lib)):
                                rm = int(row_lib[idx])
                                if rm < 0:
                                    break
                                if 0 < an.m_canon_len[rm] <= la:
                                    lib_cands.append(rm)
                                    lib_sims.append(row_lsim[idx])
                                    if len(lib_cands) >= k_draw - 1:
                                        break
                            for r_i in range(1, k_draw):
                                ci = r_i - 1
                                if ci < len(lib_cands) and ctx_rng.random() >= 0.20:
                                    sel_m[r_i] = lib_cands[ci]
                                    sel_s[r_i] = lib_sims[ci]
                                else:
                                    sel_m[r_i] = _draw_clean_distractor(r, q_mass)
                            s_an_plan.append((ctx_i, ev_i, q_mass, sel_m, sel_s, True, 0.0))
                        else:
                            # Multi-seed [DB1..DBk] (kind=1) with 20% per-slot distractor swap
                            iso_slots: list[tuple[int, int]] = []
                            dist_m = np.full(c.context, -1, np.int64)
                            dist_s = np.zeros((c.context, 2), np.float32)
                            has_dist = False
                            for r_i in range(k_draw):
                                if r_i < len(iso_cands) and ctx_rng.random() >= 0.20:
                                    iso_slots.append((r_i, iso_cands[r_i]))
                                else:
                                    dm = _draw_clean_distractor(r, q_mass)
                                    if dm >= 0:
                                        dist_m[r_i] = dm
                                        has_dist = True
                            if iso_slots:
                                s_iso_plan.append((ctx_i, ev_i, q_mass, iso_slots))
                            if has_dist:
                                s_an_plan.append((ctx_i, ev_i, q_mass, dist_m, dist_s, True, 1.0))
                    else:
                        # 30% (or fallback): pure hard-negative distractors (random slot_kind 0/1 so both gates reject noise!)
                        k_draw = int(ctx_rng.integers(1, min(3, c.context + 1)))
                        sel_m = np.full(k_draw, -1, np.int64)
                        sel_s = np.zeros((k_draw, 2), np.float32)
                        for r_i in range(k_draw):
                            sel_m[r_i] = _draw_clean_distractor(r, q_mass)
                        sk = 1.0 if (c.context_v2 and ctx_rng.random() < 0.50) else 0.0
                        s_an_plan.append((ctx_i, ev_i, q_mass, sel_m, sel_s, False, sk))

                self._prefetch.prefetch_analog_mols(an.cc_off, [x[3] for x in s_an_plan])
                if s_iso_plan:
                    s_store = self.synth_source.store
                    iso_ats = [
                        int(a)
                        for _, _, _, iso_slots in s_iso_plan
                        for _, nb_pos in iso_slots
                        for a in s_store.at[nb_pos]
                        if int(a) >= 0
                    ]
                    self._prefetch.prefetch_synth_at(iso_ats)
                for ctx_i, ev_i, q_mass, sel_m, sel_s, pres, sk in s_an_plan:
                    fill_analog_slots(v, ctx_i, ev_i, q_mass, sel_m, sel_s,
                                      self.m_sp, self.sp_off, self.sp_tok, self.m_formula, an,
                                      preserve_slots=pres, slot_kind=sk)
                for ctx_i, ev_i, q_mass, iso_slots in s_iso_plan:
                    for slot_r, nb_pos in iso_slots:
                        fill_synth_iso_slot(
                            v, ctx_i, ev_i, slot_r, q_mass, nb_pos,
                            self.synth_source.store, pack, self.prior_off, an.adduct_carrier, slot_kind=1.0,
                        )
            at += bucket.synth
        if self.ce_drop_p > 0.0:
            drop_ce = aug.random(bucket.evidence) < self.ce_drop_p
            if drop_ce.any():
                v["s_ce"][drop_ce] = np.nan
        if bucket.alone and self.measured_prior:
            owners, spellings = self._queries(rng["alone"], b, bucket.alone)
            for i, (j, spelling) in enumerate(zip(owners, spellings, strict=True), at):
                tok = self.sp_tok[self.sp_off[spelling]:self.sp_off[spelling + 1]]
                v["tokens"][i, :len(tok)] = tok
                v["formula"][i] = self.m_formula[self.mols[j]]
        elif bucket.alone:
            for i, r in enumerate(draw_rows(rng["alone"], self.prior_rows[b], self.prior_np[b], bucket.alone, self.np_share), at):
                tok = pack.prior_tok[self.prior_off[r]:self.prior_off[r + 1]]
                v["tokens"][i, :len(tok)] = tok
                v["formula"][i] = pack.prior_formula[r]
        return b, torch.from_numpy(buf)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        w, workers = (0, 1) if info is None else (info.id, info.num_workers)
        n = self.start + w
        while True:
            yield self.batch(n)
            n += workers


@dataclass(frozen=True)
class ListBucket:
    """A batch of `lists` candidate lists: each `cands` structures of one formula and at most `length` tokens, the
    first the truth, read against the list's spectra (one memory row a list)."""
    length: int
    lists: int
    cands: int = 20

    @property
    def rows(self) -> int:
        return self.lists * self.cands

    def fields(self, c: WriterConfig) -> dict:
        return Bucket(self.length, self.lists, 0).fields(c) | {
            "tokens": (np.uint8, (self.lists, self.cands, self.length)), "turn": (np.float32, (self.lists,)),
            "order": (np.uint8, (self.lists, c.board))}


# The empty-board reading of every candidate (no gradient) is about a training batch's forward pass.
LIST_BUCKETS = (ListBucket(56, 48), ListBucket(88, 30), ListBucket(162, 14))


class Lists(torch.utils.data.IterableDataset):
    """An endless stream of (bucket index, buffer) batches of candidate lists (`ListBucket`) for the guessing game
    (`casmi.aligned.writer.Guess`).

    A list's truth is a training molecule with 1..`spectra` of its training spectra (drawn as `Batches` draws a
    query) or, with a store and probability `synth_share`, a prior structure with synthesised spectra (`draw_rows`
    with `np_share`). Its rivals
    are prior structures of its formula, drawn uniformly. Every structure is its canonical spelling (a truth spelled
    otherwise would be told by its spelling), and none is the truth: rivals with the truth's key or spelling are left
    out. A list goes to the shortest bucket that holds its longest structure; one without a rival is not drawn.
    `turn` is the uniform draw `Guess` picks the turn with and `order` the board's slot shuffle.

    Each worker draws its own stream, seeded (`seed`, `start`, worker): unlike `Batches`, a run resumed at `start`
    draws a new stream rather than continuing its own, and the stream depends on the worker count. Under a `holdout`
    no truth, rival or synthesised spectrum of a held-out structure is drawn (`Batches`)."""

    def __init__(self, path, config: WriterConfig, buckets: tuple[ListBucket, ...] = LIST_BUCKETS, seed: int = 0,
                 synth: Path | None = None, synth_share: float = 0.5, np_share: float = 0.0, start: int = 0,
                 holdout: Path | None = None):
        self.path, self.config, self.buckets, self.seed, self.start = path, config, buckets, seed, start
        self.synth, self.synth_share, self.np_share, self.holdout = synth, synth_share, np_share, holdout
        if synth is not None:
            bound_store(holdout, synth)

    def __iter__(self):
        from casmi.aligned.pack import FormulaIndex

        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, 1, self.start, 0 if info is None else info.id])
        pack, index, c = WriterPack(self.path, self.holdout), FormulaIndex(self.path), self.config
        pad = pack.vocab.pad
        mols, off = pack.train_spectra()
        rows = pack.train_rows
        canonical = pack.molecules["canonical"].to_numpy()[mols]
        e180 = pack.molecules["e180"].to_numpy()[mols]
        groups = [np.flatnonzero(e180 & canonical), np.flatnonzero(~e180 & canonical)]
        counts = spectra_counts(pack)[: c.spectra + 1]
        counts = counts / counts.sum()
        m_sp, sp_off, sp_tok = np.asarray(pack.m_sp), np.asarray(pack.sp_off), pack.sp_tok
        m_formula, prior_off = np.asarray(pack.m_formula), np.asarray(pack.prior_off)
        deltas = np.asarray(pack.adduct_deltas)
        f_start = np.asarray(index.start)
        acquired = (pack.peak_off, pack.p_mz, pack.p_w, pack.s_adduct, pack.s_ce, pack.s_pmz)
        if self.synth is not None:
            synth = SynthRows(self.synth, pack, c, counts)
            synth_rows = np.flatnonzero(synth.has)
            synth_np = synth_rows[np.asarray(pack.prior_np)[synth_rows]]
        shapes = [Shape(b, c) for b in self.buckets]

        def rivals(f: int, key: np.uint64, tok: np.ndarray, room: int) -> np.ndarray:
            """Up to `room` prior rows of formula `f` to rank the truth against."""
            if f < 0:
                return np.zeros(0, np.int64)
            n = f_start[f + 1] - f_start[f]
            same = index.rows[f_start[f] + np.sort(rng.choice(n, min(n, room + 2), replace=False))]  # the truth may hold two
            return np.asarray([r for r in same if index.prior_key[r] != key and not pack.prior_held[r]
                               and not np.array_equal(pack.prior_tok[prior_off[r]:prior_off[r + 1]], tok)][:room], np.int64)

        open_ = [s.empty(pad) for s in shapes]
        filled = [0] * len(shapes)
        cands = self.buckets[0].cands
        assert all(b.cands == cands for b in self.buckets) and cands >= c.board > 0, "a list holds a board"
        while True:
            if self.synth is not None and rng.random() < self.synth_share:
                r = int(draw_rows(rng, synth_rows, synth_np, 1, self.np_share)[0])
                tok, formula = pack.prior_tok[prior_off[r]:prior_off[r + 1]], pack.prior_formula[r]
                f, key, spectra = int(index.prior_f[r]), index.prior_key[r], None
            else:
                g = groups[int(rng.random() < 0.5)]
                j = g[rng.integers(len(g))]
                mol = mols[j]
                tok, formula = sp_tok[sp_off[m_sp[mol]]:sp_off[m_sp[mol] + 1]], m_formula[mol]
                f, key = int(index.m_f[mol]), index.m_key[mol]
                own = rows[off[j]:off[j + 1]]
                k = min(int(rng.choice(len(counts), p=counts)), len(own))
                spectra = np.sort(rng.choice(own, k, replace=False))
            rival = rivals(f, key, np.asarray(tok), cands - 1)
            if len(rival) == 0:
                continue
            lengths = prior_off[rival + 1] - prior_off[rival]
            b = int(bucket_of(np.array([max(len(tok), int(lengths.max()))]), self.buckets)[0])
            buf, v = open_[b]
            i = filled[b]
            v["tokens"][i, 0, :len(tok)] = tok
            for at, (r2, n) in enumerate(zip(rival, lengths, strict=True), 1):
                v["tokens"][i, at, :n] = pack.prior_tok[prior_off[r2]:prior_off[r2] + n]
            if spectra is None:
                drop_iso = synth.fill(v, i, r, rng, rng if c.lossless else None)
            elif c.lossless:
                caps, floors, drop_iso = draw_aug(rng, len(spectra))
                copy_peaks_lossless(i, spectra, caps, floors, *acquired, *_acquired_lossless(v))
            else:
                drop_iso = False
                copy_peaks(i, spectra, c.peaks // len(spectra), *acquired, *_acquired(v))
            v["formula"][i] = formula
            annotate(v, i, formula, deltas, isotopes=c.lossless)
            if c.lossless and drop_iso:
                drop_iso_row(i, v["p_slot"], v["p_mz"], v["p_w"], v["p_sw"], v["p_n"], v["p_alt"], v["p_err"], v["p_kind"])
            v["turn"][i] = rng.random(dtype=np.float32)
            v["order"][i] = rng.permutation(c.board)
            filled[b] += 1
            if filled[b] == self.buckets[b].lists:
                yield b, torch.from_numpy(buf)
                open_[b], filled[b] = shapes[b].empty(pad), 0


def query_batches(pack: WriterPack, config: WriterConfig, spectra: list[np.ndarray], mols: np.ndarray,
                  buckets: tuple[Bucket, ...] = BUCKETS, *,
                  analogs: tuple[AnalogStore, list[tuple[np.ndarray, np.ndarray]]] | None = None,
                  analog_adduct_lines: np.ndarray | None = None,
                  scan_rows: bool = False) -> list[tuple[int, torch.Tensor, np.ndarray]]:
    """Read batches (bucket index, buffer, the queries' positions in the input) of queries given as pack spectrum
    rows and a pack molecule each, the target a molecule's first spelling (its canonical one, where it has one). A query's first `config.spectra` spectra
    are read. If the bucket requests formula-only rows, row i of that part is query i without the spectra.
    Queries without a spectrum or a spelling inside the buckets are left out."""
    pad = pack.vocab.pad
    m_sp, sp_off = np.asarray(pack.m_sp), np.asarray(pack.sp_off)
    m_formula = np.asarray(pack.m_formula)
    first = m_sp[mols]
    spelled = m_sp[mols + 1] > first
    length = np.where(spelled, sp_off[np.minimum(first + 1, len(sp_off) - 1)] - sp_off[np.minimum(first, len(sp_off) - 1)], 1 << 30)
    bucket = bucket_of(length, buckets)
    has = np.array([len(s) > 0 for s in spectra])
    evidence = _evidence(pack)
    el_mass = np.asarray(ELEMENT_MASSES, np.float64)
    out = []
    for b, shape in enumerate(Shape(x, config, scan_rows) for x in buckets):
        assert shape.bucket.synth == 0, "reads hold measured spectra alone"
        q, alone = shape.bucket.queries, shape.bucket.alone
        size = min(q, alone) if alone else q
        todo = np.flatnonzero((bucket == b) & has)
        for start in range(0, len(todo), size):
            part = todo[start:start + size]
            buf, v = shape.empty(pad)
            for i, n in enumerate(part):
                tok = pack.sp_tok[sp_off[first[n]]:sp_off[first[n] + 1]]
                for row in ((i, q + i) if alone else (i,)):
                    v["tokens"][row, :len(tok)] = tok
                    v["formula"][row] = m_formula[mols[n]]
                rows = np.asarray(spectra[n][: config.spectra], np.int64)
                if scan_rows:
                    v["scan_rows"][i, :len(rows)] = rows
                if config.lossless:
                    caps, floors, drop_iso = no_aug(len(rows))
                    fill_query_lossless(i, rows, caps, floors, drop_iso, *evidence, *_targets_lossless(v))
                else:
                    fill_query(i, rows, config.peaks // len(rows), *evidence, *_targets(v))
                if config.context > 0 and analogs is not None:
                    an_store, an_list = analogs
                    nb_m, nb_s = an_list[int(n)]
                    q_mass = float(m_formula[mols[n]].astype(np.float64) @ el_mass if analog_adduct_lines is None else
                                   measured_neutral_mass(v["s_adduct"][i], v["s_pmz"][i], analog_adduct_lines))
                    fill_analog_slots(v, i, i, q_mass, nb_m, nb_s, m_sp, sp_off, pack.sp_tok, m_formula, an_store)
            out.append((b, torch.from_numpy(buf), part))
    return out


def evidence_rows(pack: WriterPack, config: WriterConfig, spectra: list[np.ndarray]) -> dict[str, np.ndarray]:
    """The evidence fields (`casmi.aligned.writer.EVIDENCE`) of queries given as pack spectrum rows, one array row a
    query, for reads that need no target structure. A query's first `config.spectra` spectra are read."""
    shape = Shape(Bucket(2, len(spectra), 0), config)
    _, v = shape.empty(pack.vocab.pad)
    evidence = _evidence(pack)
    for i, rows in enumerate(spectra):
        rows = np.asarray(rows[: config.spectra], np.int64)
        if len(rows):
            if config.lossless:
                caps, floors, drop_iso = no_aug(len(rows))
                fill_query_lossless(i, rows, caps, floors, drop_iso, *evidence, *_targets_lossless(v))
            else:
                fill_query(i, rows, config.peaks // len(rows), *evidence, *_targets(v))
    return {k: x for k, x in v.items() if k not in ("tokens", "formula")}


def hypothesis_rows(pack, config: WriterConfig, spectra: list[np.ndarray],
                    formulas: np.ndarray | None) -> dict[str, np.ndarray]:
    """`evidence_rows` of queries read under a hypothesis each: query i's spectra annotated online under
    `formulas[i]` (element counts), as a list's hypotheses are (`annotate`). Use a null formula array for
    blind FormulaHead input. `pack`: a `WriterPack` or any spectra selected as it selects its own
    (`casmi.aligned.pack.Acquired`)."""
    shape = Shape(Bucket(2, len(spectra), 0), config)
    _, v = shape.empty(pack.vocab.pad)
    acquired = (pack.peak_off, pack.p_mz, pack.p_w, pack.s_adduct, pack.s_ce, pack.s_pmz)
    deltas = np.asarray(pack.adduct_deltas)
    for i, rows in enumerate(spectra):
        rows = np.asarray(rows[: config.spectra], np.int64)
        if len(rows):
            if config.lossless:
                caps, floors, _ = no_aug(len(rows))
                copy_peaks_lossless(i, rows, caps, floors, *acquired, *_acquired_lossless(v))
            else:
                copy_peaks(i, rows, config.peaks // len(rows), *acquired, *_acquired(v))
            if formulas is not None:
                annotate(v, i, formulas[i], deltas, isotopes=config.lossless)
    return {k: x for k, x in v.items() if k not in ("tokens", "formula")}


def train_role_only(pack: WriterPack) -> bool:
    """Whether every spectrum `Batches` can draw is a training spectrum of a training molecule (a check for tests
    and run starts)."""
    mols, _ = pack.train_spectra()
    role = np.asarray(pack.s_role)[pack.train_rows]
    return bool(((role & ROLE_TRAIN) > 0).all() and pack.molecules["train"].to_numpy()[mols].all())
