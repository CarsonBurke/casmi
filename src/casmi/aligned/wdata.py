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

import mmap
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numba import njit

from casmi.aligned.annotate import ERR_UNIT, annotate_top
from casmi.aligned.holdout import bound_store
from casmi.aligned.pack import ROLE_TRAIN, WriterPack
from casmi.aligned.writer import ABSENT, N_ELEMENTS, WriterConfig
from casmi.batchbuf import layout, views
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

    def fields(self, c: WriterConfig) -> dict:
        b, s, t, a = self.evidence, c.spectra, c.peaks, c.alts
        return {"tokens": (np.uint8, (self.rows, self.length)), "formula": (np.int16, (self.rows, N_ELEMENTS)),
                "source": (np.uint8, (b,)), "s_adduct": (np.int16, (b, s)), "s_ce": (np.float32, (b, s, c.energies)), "s_pmz": (np.float32, (b, s)),
                "p_slot": (np.uint8, (b, t)), "p_mz": (np.float32, (b, t)), "p_w": (np.float32, (b, t)),
                "p_n": (np.uint8, (b, t)), "p_alt": (np.uint8, (b, t, a, N_ELEMENTS)), "p_err": (np.int16, (b, t, a)),
                "p_kind": (np.uint8, (b, t, a))}


# About 21k target tokens a batch; a third of them queries'.
BUCKETS = (Bucket(56, 256, 384), Bucket(88, 160, 240), Bucket(162, 88, 128))
# With synthesised rows: the same token mass, evidence rows split evenly between measured and synthesised.
SYNTH_BUCKETS = (Bucket(56, 192, 192, 192), Bucket(88, 120, 120, 120), Bucket(162, 64, 64, 64))
TEMPLATE_WINDOW = 129  # a template is drawn among this many training spectra nearest in precursor m/z
MAX_ERR = TOL_PPM * 1e-6 / ERR_UNIT  # a transferred mass error stays inside the annotator's relative tolerance


@dataclass(frozen=True)
class Shape:
    """A bucket's buffer layout under a model configuration (`casmi.cuda_graph.Shape`)."""
    bucket: Bucket
    config: WriterConfig

    def layout(self):
        return layout(self.bucket.fields(self.config))

    def views(self, buf):
        return views(buf, self.layout()[0])

    def empty(self, pad: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        buf = np.zeros(self.layout()[1], np.uint8)
        v = self.views(buf)
        v["tokens"][:] = pad
        v["s_adduct"][:] = -1
        v["s_ce"][:] = np.nan
        v["p_slot"][:] = ABSENT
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
def annotate_peaks(i, a, b, formula, deltas, p_mz, p_n, p_alt, p_err, p_kind):
    """Annotate batch row i's peaks a..b (one spectrum's) under `formula` (int64 element counts) and the ion
    `deltas` of its adduct, from the m/z the model reads."""
    q = b - a
    if q == 0:
        return
    A, E = p_alt.shape[2], p_alt.shape[3]
    alt, err = np.zeros((q, A, E), np.uint8), np.zeros((q, A), np.int16)
    kind, fit = np.zeros((q, A), np.uint8), np.zeros(q, np.uint8)
    annotate_top(formula, p_mz[i, a:b].astype(np.float64), deltas, alt, err, kind, fit)
    p_n[i, a:b] = fit
    p_alt[i, a:b] = alt
    p_err[i, a:b] = err
    p_kind[i, a:b] = kind


@njit(cache=True, nogil=True)
def annotate_row(i, formula, deltas, s_adduct, p_slot, p_mz, p_n, p_alt, p_err, p_kind):
    """Annotate all of batch row i's peaks under `formula`: each spectrum slot's (a run of `p_slot`) with its
    adduct's row of `deltas` ((adducts, 2))."""
    T = p_slot.shape[1]
    a = 0
    while a < T and p_slot[i, a] != ABSENT:
        b = a
        while b < T and p_slot[i, b] == p_slot[i, a]:
            b += 1
        annotate_peaks(i, a, b, formula, deltas[s_adduct[i, p_slot[i, a]]], p_mz, p_n, p_alt, p_err, p_kind)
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
        for k in ("ion_mz", "ion_logp"):  # the compact view: asked into the page cache whole, once
            x = np.load(self.path / f"c_{k}.npy", mmap_mode="r")
            x._mmap.madvise(mmap.MADV_WILLNEED)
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

    def __init__(self, pack: WriterPack, lines: np.ndarray, energies: int = 1):
        from casmi.chem import ELEMENT_MASSES

        rows = np.flatnonzero((np.asarray(pack.s_role) & ROLE_TRAIN) > 0)
        rows = rows[pack.molecules["e180"].to_numpy()[np.asarray(pack.s_mol)[rows]]]
        mass = np.asarray(pack.m_formula, np.float64)[np.asarray(pack.s_mol)[rows]] @ np.asarray(ELEMENT_MASSES)
        line = lines[np.asarray(pack.s_adduct)[rows]]
        exact = line[:, 0] + line[:, 1] * mass
        self.ppm = np.full(len(pack.s_mol), np.nan)
        self.ppm[rows] = (np.asarray(pack.s_pmz)[rows] / exact - 1) * 1e6
        rows = rows[np.argsort(np.asarray(pack.s_pmz)[rows], kind="stable")]
        self.all = (rows, np.asarray(pack.s_pmz)[rows])
        keys = np.c_[np.asarray(pack.s_adduct)[rows], self._level(np.asarray(pack.s_ce)[rows, :energies])]
        strata, which, size = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        self.strata = {}
        for k in np.flatnonzero(size >= TEMPLATE_WINDOW):
            members = which == k
            self.strata[self._key(strata[k, 0], strata[k, 1:])] = (rows[members], self.all[1][members])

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
        rows, masses = self.strata.get(self._key(adduct, self._level(np.atleast_1d(ce))), self.all)
        window = min(TEMPLATE_WINDOW, len(rows))
        first = min(max(int(np.searchsorted(masses, pmz)) - window // 2, 0), len(rows) - window)
        return int(rows[first + rng.integers(window)])


def draw_synth_conditions(rng: np.random.Generator, counts: np.ndarray, available: np.ndarray) -> np.ndarray:
    count = min(int(rng.choice(len(counts), p=counts)), len(available))
    return np.sort(rng.choice(available, count, replace=False))


class SynthRows:
    """Synthesised spectra of prior rows as batch rows (the module's "Synthesised rows"): `has` the rows the store
    holds an acquisition of."""

    def __init__(self, path: Path, pack: WriterPack, config: WriterConfig, counts: np.ndarray):
        self.store, self.pack, self.config, self.counts = SynthStore(path), pack, config, counts
        self.templates = Templates(pack, self.store.adduct_line, config.energies)
        self.energies = self.store.energies(config.energies)
        eligible = self.store.eligible
        if eligible is None:
            eligible = np.asarray(self.store.present).any(1)
        if len(eligible) != len(pack.prior_off) - 1 or bool(pack.guard) != (self.store.eligible is not None):
            raise ValueError("the synthesised store is of another pack's prior rows or guard")
        self.has = eligible & ~pack.synth_held
        self.ions = self.store.ion_mz.shape[1]

    def fill(self, v: dict, i: int, r: int, rng: np.random.Generator) -> None:
        """Batch row i's acquisitions and peaks (unannotated) from 1..C of prior row r's simulated acquisitions, the
        count drawn from `counts`, each precursor with its template's error; the row's `source` is set."""
        store, pack = self.store, self.pack
        v["source"][i] = 1
        r = store.position(r)
        conds = np.flatnonzero(store.present[r])
        if not len(conds):
            raise ValueError("the requested prior row has no synthetic acquisition")
        selected = draw_synth_conditions(rng, self.counts, conds)
        k = len(selected)
        t = 0
        for slot, cond in enumerate(selected):
            if store.at[r, cond] < 0:
                raise ValueError("a requested synthetic acquisition was not staged for this writer stream")
            pmz, adduct = float(store.cond_pmz[r, cond]), int(store.cond_adduct[r, cond])
            energies = self.energies[r, cond]
            template = self.templates.draw(adduct, energies, pmz, rng)
            pmz *= 1 + self.templates.ppm[template] * 1e-6  # as measured
            a, z = pack.peak_off[template], pack.peak_off[template + 1]
            t = synth_slot(i, slot, t, self.config.peaks // k, adduct, energies, pmz,
                           store.ion_mz[store.at[r, cond]], store.ion_logp[store.at[r, cond]].astype(np.float32),
                           rng.gumbel(size=self.ions), pack.p_mz[a:z], pack.p_w[a:z], pack.p_n[a:z], pack.p_err[a:z, 0],
                           *_acquired(v))


def _acquired(v: dict) -> tuple:
    return tuple(v[k] for k in ("s_adduct", "s_ce", "s_pmz", "p_slot", "p_mz", "p_w"))


def annotate(v: dict, i: int, formula: np.ndarray, deltas: np.ndarray) -> None:
    """Annotate batch row i's peaks under `formula` (`annotate_row`); its annotation fields must be zero."""
    annotate_row(i, np.asarray(formula, np.int64), deltas, v["s_adduct"], v["p_slot"], v["p_mz"], v["p_n"], v["p_alt"],
                 v["p_err"], v["p_kind"])


def _evidence(pack: WriterPack) -> tuple:
    return (pack.peak_off, pack.p_mz, pack.p_w, pack.p_n, pack.p_alt, pack.p_err, pack.p_kind, pack.s_adduct,
            pack.s_ce, pack.s_pmz)


def _targets(v: dict) -> tuple:
    return tuple(v[k] for k in ("s_adduct", "s_ce", "s_pmz", "p_slot", "p_mz", "p_w", "p_n", "p_alt", "p_err", "p_kind"))


def bucket_of(length: np.ndarray, buckets: tuple[Bucket, ...]) -> np.ndarray:
    """The first bucket holding each length (len(buckets): none does)."""
    return np.searchsorted(np.array([b.length for b in buckets]), length, side="left")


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


STREAMS = ("bucket", "queries", "synth", "alone", "focus")  # a batch's independent draws (`Batches`)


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
    a held-out structure is drawn; a relaxed hold-out admits only the store it binds (`holdout.bound_store`)."""

    def __init__(self, path, config: WriterConfig, buckets: tuple[Bucket, ...] = BUCKETS, seed: int = 0,
                 synth: Path | None = None, np_share: float = 0.0, start: int = 0, holdout: Path | None = None,
                 focus: Path | None = None, focus_share: float = 0.0):
        if (synth is None) != all(b.synth == 0 for b in buckets):
            raise ValueError("synthesised rows need a store, and a store buckets that hold them")
        if (focus is None) != (focus_share == 0) or (focus is not None and synth is None):
            raise ValueError("a focus needs its rows, a share and a synthesised store")
        self.path, self.config, self.buckets, self.seed, self.synth = path, config, buckets, seed, synth
        self.np_share, self.start, self.holdout = np_share, start, holdout
        self.focus, self.focus_share = focus, focus_share
        bound_store(holdout, synth)
        self._ready = False

    def __getstate__(self) -> dict:
        """What a worker is sent: the arguments, not the arrays a process prepares for itself."""
        keep = ("path", "config", "buckets", "seed", "synth", "np_share", "start", "holdout", "focus", "focus_share")
        return {k: self.__dict__[k] for k in keep} | {"_ready": False}

    def _prepare(self) -> None:
        """The pack's arrays, once a process (a worker's first batch)."""
        pack, c = WriterPack(self.path, self.holdout), self.config
        self.pack, self.pad = pack, pack.vocab.pad
        self.mols, self.off = pack.train_spectra()
        self.rows = pack.train_rows
        e180 = pack.molecules["e180"].to_numpy()[self.mols]
        self.groups = [np.flatnonzero(e180), np.flatnonzero(~e180)]
        counts = spectra_counts(pack)[: c.spectra + 1]
        self.counts = counts / counts.sum()
        self.m_sp, self.sp_off, self.sp_tok = np.asarray(pack.m_sp), np.asarray(pack.sp_off), pack.sp_tok
        self.m_formula = np.asarray(pack.m_formula)
        self.canonical = pack.molecules["canonical"].to_numpy()
        self.prior_off = np.asarray(pack.prior_off)
        prior_bucket = np.where(pack.prior_held, len(self.buckets), bucket_of(np.diff(self.prior_off), self.buckets))
        self.prior_rows = [np.flatnonzero(prior_bucket == b) for b in range(len(self.buckets))]
        is_np = np.asarray(pack.prior_np)
        self.prior_np = [rows[is_np[rows]] for rows in self.prior_rows]
        self.evidence = _evidence(pack)
        self.deltas = np.asarray(pack.adduct_deltas)
        if self.synth is not None:
            self.synth_source = SynthRows(self.synth, pack, c, self.counts)
            self.synth_rows = [rows[self.synth_source.has[rows]] for rows in self.prior_rows]
            self.synth_np = [rows[is_np[rows]] for rows in self.synth_rows]
            assert all(len(rows) for rows in self.synth_rows), "a bucket without a synthesised structure"
            assert not self.np_share or all(len(rows) for rows in self.synth_np), "a bucket without a synthesised natural product"
            focus = np.unique(np.load(self.focus)) if self.focus is not None else np.zeros(0, np.int64)
            assert self.synth_source.has[focus].all(), "a focus row without synthesised spectra under the pack's hold-out"
            self.synth_focus = [np.intersect1d(rows, focus) for rows in self.synth_rows]
        assert not self.np_share or all(len(rows) for rows in self.prior_np), "a bucket without a natural product"
        self.query_p = query_buckets(self.m_sp, self.sp_off, self.canonical, self.mols, self.groups, self.buckets)
        share = self.query_p / np.array([b.queries for b in self.buckets])
        self.bucket_p = share / share.sum()
        if self.synth is not None:
            n_focus = np.array([len(rows) for rows in self.synth_focus])
            self.focus_p = focus_shares(self.focus_share, self.bucket_p, np.array([b.synth for b in self.buckets]), n_focus)
        self.shapes = [Shape(b, c) for b in self.buckets]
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
        b = int(rng["bucket"].choice(len(self.buckets), p=self.bucket_p))
        bucket = self.buckets[b]
        buf, v = self.shapes[b].empty(self.pad)
        q = rng["queries"]
        for i, (j, spelling) in enumerate(zip(*self._queries(q, b, bucket.queries), strict=True)):
            mol = self.mols[j]
            tok = self.sp_tok[self.sp_off[spelling]:self.sp_off[spelling + 1]]
            own = self.rows[self.off[j]:self.off[j + 1]]
            k = min(int(q.choice(len(self.counts), p=self.counts)), len(own))
            chosen = np.sort(q.choice(own, k, replace=False))
            v["tokens"][i, :len(tok)] = tok
            v["formula"][i] = self.m_formula[mol]
            fill_query(i, chosen, c.peaks // k, *self.evidence, *_targets(v))
        at = bucket.queries
        if bucket.synth:
            s = rng["synth"]
            drawn = draw_rows(s, self.synth_rows[b], self.synth_np[b], bucket.synth, self.np_share)
            for i, r in enumerate(focus_rows(rng["focus"], drawn, self.synth_focus[b], self.focus_p[b]), at):
                tok = pack.prior_tok[self.prior_off[r]:self.prior_off[r + 1]]
                v["tokens"][i, :len(tok)] = tok
                v["formula"][i] = pack.prior_formula[r]
                self.synth_source.fill(v, i, r, s)
                annotate(v, i, pack.prior_formula[r], self.deltas)
            at += bucket.synth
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
                synth.fill(v, i, r, rng)
            else:
                copy_peaks(i, spectra, c.peaks // len(spectra), *acquired, *_acquired(v))
            v["formula"][i] = formula
            annotate(v, i, formula, deltas)
            v["turn"][i] = rng.random(dtype=np.float32)
            v["order"][i] = rng.permutation(c.board)
            filled[b] += 1
            if filled[b] == self.buckets[b].lists:
                yield b, torch.from_numpy(buf)
                open_[b], filled[b] = shapes[b].empty(pad), 0


def query_batches(pack: WriterPack, config: WriterConfig, spectra: list[np.ndarray], mols: np.ndarray,
                  buckets: tuple[Bucket, ...] = BUCKETS) -> list[tuple[int, torch.Tensor, np.ndarray]]:
    """Read batches (bucket index, buffer, the queries' positions in the input) of queries given as pack spectrum
    rows and a pack molecule each, the target a molecule's first spelling (its canonical one, where it has one). A query's first `config.spectra` spectra
    are read. Row i of a batch's formula-only half is its query half's row i without the spectra. Queries without a
    spectrum or a spelling inside the buckets are left out."""
    pad = pack.vocab.pad
    m_sp, sp_off = np.asarray(pack.m_sp), np.asarray(pack.sp_off)
    first = m_sp[mols]
    spelled = m_sp[mols + 1] > first
    length = np.where(spelled, sp_off[np.minimum(first + 1, len(sp_off) - 1)] - sp_off[np.minimum(first, len(sp_off) - 1)], 1 << 30)
    bucket = bucket_of(length, buckets)
    has = np.array([len(s) > 0 for s in spectra])
    evidence = _evidence(pack)
    out = []
    for b, shape in enumerate(Shape(x, config) for x in buckets):
        assert shape.bucket.synth == 0, "reads hold measured spectra alone"
        size = min(shape.bucket.queries, shape.bucket.alone)
        todo = np.flatnonzero((bucket == b) & has)
        for start in range(0, len(todo), size):
            part = todo[start:start + size]
            buf, v = shape.empty(pad)
            for i, n in enumerate(part):
                tok = pack.sp_tok[sp_off[first[n]]:sp_off[first[n] + 1]]
                for row in (i, shape.bucket.queries + i):
                    v["tokens"][row, :len(tok)] = tok
                    v["formula"][row] = pack.m_formula[mols[n]]
                rows = np.asarray(spectra[n][: config.spectra], np.int64)
                fill_query(i, rows, config.peaks // len(rows), *evidence, *_targets(v))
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
            fill_query(i, rows, config.peaks // len(rows), *evidence, *_targets(v))
    return {k: x for k, x in v.items() if k not in ("tokens", "formula")}


def hypothesis_rows(pack, config: WriterConfig, spectra: list[np.ndarray], formulas: np.ndarray) -> dict[str, np.ndarray]:
    """`evidence_rows` of queries read under a hypothesis each: query i's spectra annotated online under
    `formulas[i]` (element counts), as a list's hypotheses are (`annotate`). `pack`: a `WriterPack` or any spectra
    selected as it selects its own (`casmi.aligned.pack.Acquired`)."""
    shape = Shape(Bucket(2, len(spectra), 0), config)
    _, v = shape.empty(pack.vocab.pad)
    acquired = (pack.peak_off, pack.p_mz, pack.p_w, pack.s_adduct, pack.s_ce, pack.s_pmz)
    deltas = np.asarray(pack.adduct_deltas)
    for i, rows in enumerate(spectra):
        rows = np.asarray(rows[: config.spectra], np.int64)
        if len(rows):
            copy_peaks(i, rows, config.peaks // len(rows), *acquired, *_acquired(v))
            annotate(v, i, formulas[i], deltas)
    return {k: x for k, x in v.items() if k not in ("tokens", "formula")}


def train_role_only(pack: WriterPack) -> bool:
    """Whether every spectrum `Batches` can draw is a training spectrum of a training molecule (a check for tests
    and run starts)."""
    mols, _ = pack.train_spectra()
    role = np.asarray(pack.s_role)[pack.train_rows]
    return bool(((role & ROLE_TRAIN) > 0).all() and pack.molecules["train"].to_numpy()[mols].all())
