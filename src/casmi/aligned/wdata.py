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
same bucket, drawn uniformly within it.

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
                "source": (np.uint8, (b,)), "s_adduct": (np.int16, (b, s)), "s_ce": (np.float32, (b, s)), "s_pmz": (np.float32, (b, s)),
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
    """Batch row i's evidence from pack spectra `rows` (one slot each), `quota` heaviest peaks of each."""
    t = 0
    for slot in range(len(rows)):
        r = rows[slot]
        s_adduct[i, slot] = S_adduct[r]
        s_ce[i, slot] = S_ce[r, 0]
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
    each, without an annotation (`annotate_row` gives one under any formula)."""
    t = 0
    for slot in range(len(rows)):
        r = rows[slot]
        s_adduct[i, slot] = S_adduct[r]
        s_ce[i, slot] = S_ce[r, 0]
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
def copy_row(src, dst, s_adduct, s_ce, s_pmz, p_slot, p_mz, p_w):
    """Batch row dst takes row src's acquisitions and peaks: the same spectra under another hypothesis."""
    s_adduct[dst] = s_adduct[src]
    s_ce[dst] = s_ce[src]
    s_pmz[dst] = s_pmz[src]
    p_slot[dst] = p_slot[src]
    p_mz[dst] = p_mz[src]
    p_w[dst] = p_w[src]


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
    """Batch row i's spectrum slot `slot` from one simulated acquisition (`synth_peaks`), its `quota` heaviest peaks
    in m/z order from peak position t on, weights relative to the heaviest as a measured spectrum's are, without
    an annotation. Returns the next free peak position."""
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
        for k in ("cond_adduct", "cond_ce", "cond_pmz", "present", "adduct_line"):
            setattr(self, k, np.load(self.path / f"{k}.npy"))
        self.at = np.load(self.path / "c_at.npy")
        for k in ("ion_mz", "ion_logp"):  # the compact view: asked into the page cache whole, once
            x = np.load(self.path / f"c_{k}.npy", mmap_mode="r")
            x._mmap.madvise(mmap.MADV_WILLNEED)
            setattr(self, k, x)


class Templates:
    """The training spectra whose peak counts, weights, mass errors and unannotated peaks synthesised spectra take
    (`synth_peaks`): those of Enveda-180 molecules, the instrument the simulated conditions are drawn from. A
    template shares the simulated acquisition's adduct and collision energy (which set a measured spectrum's weight
    profile: the precursor's weight falls from .57 under 25 eV to 0 over 45) where that stratum has
    `TEMPLATE_WINDOW` spectra, and is drawn among the `TEMPLATE_WINDOW` nearest in precursor m/z.

    `ppm[row]` is a template's precursor error: its measured precursor m/z against its molecule's ion under its
    adduct (`lines`: `casmi.aligned.synth.adduct_lines`), in ppm. A simulated precursor takes it; exact, it would
    tell its structure's formula from every other formula of the mass, as no measured precursor does."""

    def __init__(self, pack: WriterPack, lines: np.ndarray):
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
        adduct, ce = np.asarray(pack.s_adduct)[rows], self._level(np.asarray(pack.s_ce)[rows, 0])
        self.strata = {}
        for a, e in {*zip(adduct.tolist(), ce.tolist(), strict=True)}:
            members = (adduct == a) & (ce == e)
            if members.sum() >= TEMPLATE_WINDOW:
                self.strata[a, e] = (rows[members], self.all[1][members])

    @staticmethod
    def _level(ce):
        """A collision energy as a stratum key (unknown: -1)."""
        return np.where(np.isfinite(ce), np.round(ce, 1), -1.0)

    def draw(self, adduct: int, ce: float, pmz: float, rng: np.random.Generator) -> int:
        """A pack spectrum row of the acquisition's stratum with a precursor m/z near `pmz`."""
        rows, masses = self.strata.get((adduct, float(self._level(ce))), self.all)
        window = min(TEMPLATE_WINDOW, len(rows))
        first = min(max(int(np.searchsorted(masses, pmz)) - window // 2, 0), len(rows) - window)
        return int(rows[first + rng.integers(window)])


class SynthRows:
    """Synthesised spectra of prior rows as batch rows (the module's "Synthesised rows"): `has` the rows the store
    holds an acquisition of."""

    def __init__(self, path: Path, pack: WriterPack, config: WriterConfig, counts: np.ndarray):
        self.store, self.pack, self.config, self.counts = SynthStore(path), pack, config, counts
        self.templates = Templates(pack, self.store.adduct_line)
        assert len(self.store.present) == len(pack.prior_off) - 1, "the synthesised store is of another pack's prior rows"
        self.has = np.asarray(self.store.present).any(1)
        self.ions = self.store.ion_mz.shape[1]

    def fill(self, v: dict, i: int, r: int, rng: np.random.Generator) -> None:
        """Batch row i's acquisitions and peaks (unannotated) from 1..C of prior row r's simulated acquisitions, the
        count drawn from `counts`, each precursor with its template's error; the row's `source` is set."""
        store, pack = self.store, self.pack
        v["source"][i] = 1
        conds = np.flatnonzero(store.present[r])
        k = min(int(rng.choice(len(self.counts), p=self.counts)), len(conds))
        t = 0
        for slot, cond in enumerate(np.sort(rng.choice(conds, k, replace=False))):
            pmz, adduct = float(store.cond_pmz[r, cond]), int(store.cond_adduct[r, cond])
            template = self.templates.draw(adduct, float(store.cond_ce[r, cond]), pmz, rng)
            pmz *= 1 + self.templates.ppm[template] * 1e-6  # as measured
            a, z = pack.peak_off[template], pack.peak_off[template + 1]
            t = synth_slot(i, slot, t, self.config.peaks // k, adduct, store.cond_ce[r, cond], pmz,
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


class Batches(torch.utils.data.IterableDataset):
    """An endless stream of (bucket index, buffer) training batches; each DataLoader worker draws its own."""

    def __init__(self, path, config: WriterConfig, buckets: tuple[Bucket, ...] = BUCKETS, entropy: int = 0,
                 synth: Path | None = None):
        if (synth is None) != all(b.synth == 0 for b in buckets):
            raise ValueError("synthesised rows need a store, and a store buckets that hold them")
        self.path, self.config, self.buckets, self.entropy, self.synth = path, config, buckets, entropy, synth

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.entropy, 0 if info is None else info.id])
        pack, c = WriterPack(self.path), self.config
        pad = pack.vocab.pad
        mols, off = pack.train_spectra()
        rows = pack.train_rows
        e180 = pack.molecules["e180"].to_numpy()[mols]
        groups = [np.flatnonzero(e180), np.flatnonzero(~e180)]
        counts = spectra_counts(pack)[: c.spectra + 1]
        counts = counts / counts.sum()
        m_sp, sp_off, sp_tok = np.asarray(pack.m_sp), np.asarray(pack.sp_off), pack.sp_tok
        m_formula = np.asarray(pack.m_formula)
        canonical = pack.molecules["canonical"].to_numpy()
        prior_off = np.asarray(pack.prior_off)
        prior_bucket = bucket_of(np.diff(prior_off), self.buckets)
        prior_rows = [np.flatnonzero(prior_bucket == b) for b in range(len(self.buckets))]
        evidence = _evidence(pack)
        deltas = np.asarray(pack.adduct_deltas)
        if self.synth is not None:
            synth = SynthRows(self.synth, pack, c, counts)
            synth_rows = [rows[synth.has[rows]] for rows in prior_rows]
            assert all(len(rows) for rows in synth_rows), "a bucket without a synthesised structure"
        shapes = [Shape(b, c) for b in self.buckets]
        open_ = [shape.empty(pad) for shape in shapes]
        filled = [0] * len(shapes)
        while True:
            g = groups[int(rng.random() < 0.5)]
            j = g[rng.integers(len(g))]
            mol = mols[j]
            spelling = m_sp[mol] if canonical[mol] and rng.random() < 0.5 else rng.integers(m_sp[mol], m_sp[mol + 1])
            tok = sp_tok[sp_off[spelling]:sp_off[spelling + 1]]
            b = int(bucket_of(np.array([len(tok)]), self.buckets)[0])
            own = rows[off[j]:off[j + 1]]
            k = min(int(rng.choice(len(counts), p=counts)), len(own))
            chosen = np.sort(rng.choice(own, k, replace=False))
            buf, v = open_[b]
            i = filled[b]
            v["tokens"][i, :len(tok)] = tok
            v["formula"][i] = m_formula[mol]
            fill_query(i, chosen, c.peaks // k, *evidence, *_targets(v))
            filled[b] += 1
            if filled[b] == self.buckets[b].queries:
                q, n_synth = self.buckets[b].queries, self.buckets[b].synth
                for i, r in enumerate(synth_rows[b][rng.integers(len(synth_rows[b]), size=n_synth)] if n_synth else ()):
                    tok = pack.prior_tok[prior_off[r]:prior_off[r + 1]]
                    v["tokens"][q + i, :len(tok)] = tok
                    v["formula"][q + i] = pack.prior_formula[r]
                    synth.fill(v, q + i, r, rng)
                    annotate(v, q + i, pack.prior_formula[r], deltas)
                q += n_synth
                for i, r in enumerate(prior_rows[b][rng.integers(len(prior_rows[b]), size=self.buckets[b].alone)]):
                    tok = pack.prior_tok[prior_off[r]:prior_off[r + 1]]
                    v["tokens"][q + i, :len(tok)] = tok
                    v["formula"][q + i] = pack.prior_formula[r]
                yield b, torch.from_numpy(buf)
                open_[b], filled[b] = shapes[b].empty(pad), 0


@dataclass(frozen=True)
class ListBucket:
    """A batch of `lists` candidate lists: each `cands` structures of at most `length` tokens, the first the truth,
    read against `hyps` formula hypotheses of the list's spectra (memory rows; the first the truth's formula)."""
    length: int
    lists: int
    cands: int = 20
    hyps: int = 4

    @property
    def slots(self) -> int:
        return self.lists * self.hyps

    @property
    def rows(self) -> int:
        return self.lists * self.cands

    def fields(self, c: WriterConfig) -> dict:
        return Bucket(self.length, self.slots, 0).fields(c) | {"tokens": (np.uint8, (self.rows, self.length)),
                                                             "owner": (np.int16, (self.rows,))}


# About the token mass of a training batch.
LIST_BUCKETS = (ListBucket(56, 32), ListBucket(88, 20), ListBucket(162, 10))
LIST_PPM = 5.0  # other-formula rivals: formulas within this of the truth's mass (training precursors: 90% within 3.2)
OTHER = 2  # rivals drawn of each other formula


class Lists(torch.utils.data.IterableDataset):
    """An endless stream of (bucket index, buffer) batches of candidate lists (`ListBucket`), for the listwise loss.

    A list's truth is a training molecule with 1..`spectra` of its training spectra (drawn as `Batches` draws a
    query) or, with a store and probability `synth_share`, a prior structure with synthesised spectra. Its rivals
    are prior structures: of its formula (as many as the list has room for after the others), and `OTHER` of each of
    up to `hyps - 1` other formulas within `LIST_PPM` of its mass, the formulas a precursor m/z cannot tell from
    the true one. Every structure is its canonical spelling (a truth spelled otherwise would be told by its
    spelling), and never the truth: rivals with the truth's key or spelling are left out.

    Each formula is a hypothesis: the list's peaks annotated under it, online, the true formula's like the others'
    (so no hypothesis is told by how it was annotated). A structure is read against its own formula's memory row. A
    list goes to the shortest bucket that holds its longest structure; one without a rival is not drawn."""

    def __init__(self, path, config: WriterConfig, buckets: tuple[ListBucket, ...] = LIST_BUCKETS, entropy: int = 0,
                 synth: Path | None = None, synth_share: float = 0.5):
        self.path, self.config, self.buckets, self.entropy = path, config, buckets, entropy
        self.synth, self.synth_share = synth, synth_share

    def __iter__(self):
        from casmi.aligned.pack import FormulaIndex
        from casmi.chem import ELEMENT_MASSES

        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.entropy, 1, 0 if info is None else info.id])
        pack, index, c = WriterPack(self.path), FormulaIndex(self.path), self.config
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
        deltas, masses = np.asarray(pack.adduct_deltas), np.asarray(ELEMENT_MASSES)
        f_mass, f_start = np.asarray(index.mass), np.asarray(index.start)
        acquired = (pack.peak_off, pack.p_mz, pack.p_w, pack.s_adduct, pack.s_ce, pack.s_pmz)
        if self.synth is not None:
            synth = SynthRows(self.synth, pack, c, counts)
            synth_rows = np.flatnonzero(synth.has)
        shapes = [Shape(b, c) for b in self.buckets]

        def empty(b: int):
            buf, v = shapes[b].empty(pad)
            v["owner"][:] = np.repeat(np.arange(self.buckets[b].lists) * self.buckets[b].hyps, self.buckets[b].cands)
            return buf, v

        def rivals(f: int, mass: float, key: np.uint64, tok: np.ndarray, room: int, hyps: int):
            """Prior rows to rank the truth against and the hypothesis of each (0: the truth's formula), and the
            other hypotheses' formulas."""
            lo, hi = np.searchsorted(f_mass, [mass * (1 - LIST_PPM * 1e-6), mass * (1 + LIST_PPM * 1e-6)])
            near = np.arange(lo, hi)
            near = near[near != f]
            others = rng.permutation(near)[: hyps - 1]
            picked, hyp = [], []
            for h, g in enumerate(others, 1):
                n = f_start[g + 1] - f_start[g]
                take = index.rows[f_start[g] + np.sort(rng.choice(n, min(n, OTHER), replace=False))]
                picked.append(take)
                hyp += [h] * len(take)
            if f >= 0:
                n = f_start[f + 1] - f_start[f]
                want = room - len(hyp)
                same = index.rows[f_start[f] + np.sort(rng.choice(n, min(n, want + 2), replace=False))]  # the truth may hold two
                same = [r for r in same if index.prior_key[r] != key
                        and not np.array_equal(pack.prior_tok[prior_off[r]:prior_off[r + 1]], tok)][:want]
                picked.append(np.asarray(same, np.int64))
                hyp += [0] * len(same)
            return (np.concatenate(picked) if picked else np.zeros(0, np.int64)), np.asarray(hyp, np.int64), others

        open_ = [empty(b) for b in range(len(shapes))]
        filled = [0] * len(shapes)
        cands, hyps = self.buckets[0].cands, self.buckets[0].hyps
        assert all((b.cands, b.hyps) == (cands, hyps) for b in self.buckets), "buckets share a list's shape"
        while True:
            if self.synth is not None and rng.random() < self.synth_share:
                r = int(synth_rows[rng.integers(len(synth_rows))])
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
            rival, hyp, others = rivals(f, float(formula.astype(np.float64) @ masses), key, np.asarray(tok), cands - 1, hyps)
            if len(rival) == 0:
                continue
            lengths = prior_off[rival + 1] - prior_off[rival]
            b = int(bucket_of(np.array([max(len(tok), int(lengths.max()))]), self.buckets)[0])
            buf, v = open_[b]
            row, slot = filled[b] * cands, filled[b] * hyps
            v["tokens"][row, :len(tok)] = tok
            for i, (r2, n) in enumerate(zip(rival, lengths, strict=True), 1):
                v["tokens"][row + i, :n] = pack.prior_tok[prior_off[r2]:prior_off[r2] + n]
                v["owner"][row + i] = slot + hyp[i - 1]
            if spectra is None:
                synth.fill(v, slot, r, rng)
            else:
                copy_peaks(slot, spectra, c.peaks // len(spectra), *acquired, *_acquired(v))
            v["formula"][slot] = formula
            for h, g in enumerate(others, 1):
                v["formula"][slot + h] = index.formula[g]
                v["source"][slot + h] = v["source"][slot]
                copy_row(slot, slot + h, *_acquired(v))
            for h in range(len(others) + 1):
                annotate(v, slot + h, v["formula"][slot + h], deltas)
            filled[b] += 1
            if filled[b] == self.buckets[b].lists:
                yield b, torch.from_numpy(buf)
                open_[b], filled[b] = empty(b), 0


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


def train_role_only(pack: WriterPack) -> bool:
    """Whether every spectrum `Batches` can draw is a training spectrum of a training molecule (a check for tests
    and run starts)."""
    mols, _ = pack.train_spectra()
    role = np.asarray(pack.s_role)[pack.train_rows]
    return bool(((role & ROLE_TRAIN) > 0).all() and pack.molecules["train"].to_numpy()[mols].all())
