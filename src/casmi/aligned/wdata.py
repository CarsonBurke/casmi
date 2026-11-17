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
def fill_synth(i, slot, t, quota, formula, deltas, adduct, ce, pmz, ion_mz, ion_logp, gumbel, t_mz, t_w, t_n, t_err,
               s_adduct, s_ce, s_pmz, p_slot, p_mz, p_w, p_n, p_alt, p_err, p_kind):
    """Batch row i's spectrum slot `slot` from one simulated acquisition (`synth_peaks`), its `quota` heaviest peaks
    in m/z order from peak position t on, weights relative to the heaviest as a measured spectrum's are, annotated
    under `formula` (int64 element counts) and the adduct's ion `deltas`. Returns the next free peak position."""
    s_adduct[i, slot] = adduct
    s_ce[i, slot] = ce
    s_pmz[i, slot] = pmz
    mz = np.empty(len(ion_mz) + len(t_mz))
    w = np.empty(len(mz), np.float32)
    n = synth_peaks(ion_mz, ion_logp, gumbel, t_mz, t_w, t_n, t_err, pmz, mz, w)
    keep = np.argsort(-w[:n], kind="mergesort")[:quota]
    keep = keep[np.argsort(mz[keep], kind="mergesort")]
    q = len(keep)
    if q == 0:
        return t
    kept = mz[keep]
    top = w[keep].max()
    A, E = p_alt.shape[2], p_alt.shape[3]
    alt, err = np.zeros((q, A, E), np.uint8), np.zeros((q, A), np.int16)
    kind, fit = np.zeros((q, A), np.uint8), np.zeros(q, np.uint8)
    annotate_top(formula, kept, deltas, alt, err, kind, fit)
    for j in range(q):
        p_slot[i, t] = slot
        p_mz[i, t] = kept[j]
        p_w[i, t] = w[keep[j]] / top
        p_n[i, t] = fit[j]
        p_alt[i, t] = alt[j]
        p_err[i, t] = err[j]
        p_kind[i, t] = kind[j]
        t += 1
    return t


class SynthStore:
    """Simulated acquisitions of the pack's prior rows (`casmi.aligned.synth`), memory-mapped: per row and condition
    the acquisition (`cond_*`) and whether it has any ion (`present`); the ions of the present ones, K a condition by
    descending probability (`ion_mz`, `ion_logp`: row `at[row, condition]`)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        for k in ("cond_adduct", "cond_ce", "cond_pmz", "present"):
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
    `TEMPLATE_WINDOW` spectra, and is drawn among the `TEMPLATE_WINDOW` nearest in precursor m/z."""

    def __init__(self, pack: WriterPack):
        rows = np.flatnonzero((np.asarray(pack.s_role) & ROLE_TRAIN) > 0)
        rows = rows[pack.molecules["e180"].to_numpy()[np.asarray(pack.s_mol)[rows]]]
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
        if self.synth is not None:
            store, templates = SynthStore(self.synth), Templates(pack)
            has = np.asarray(store.present)
            assert len(has) == len(prior_off) - 1, "the synthesised store is of another pack's prior rows"
            synth_rows = [rows[has[rows].any(1)] for rows in prior_rows]
            assert all(len(rows) for rows in synth_rows), "a bucket without a synthesised structure"
            deltas = np.asarray(pack.adduct_deltas)
            peak_off, P_mz, P_w, P_n, P_err = pack.peak_off, pack.p_mz, pack.p_w, pack.p_n, pack.p_err
            ions = store.ion_mz.shape[1]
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
                    v["source"][q + i] = 1
                    conds = np.flatnonzero(has[r])
                    k = min(int(rng.choice(len(counts), p=counts)), len(conds))
                    formula = pack.prior_formula[r].astype(np.int64)
                    t = 0
                    for slot, cond in enumerate(np.sort(rng.choice(conds, k, replace=False))):
                        pmz, adduct = float(store.cond_pmz[r, cond]), int(store.cond_adduct[r, cond])
                        template = templates.draw(adduct, float(store.cond_ce[r, cond]), pmz, rng)
                        a, z = peak_off[template], peak_off[template + 1]
                        t = fill_synth(q + i, slot, t, c.peaks // k, formula, deltas[adduct], adduct,
                                       store.cond_ce[r, cond], pmz, store.ion_mz[store.at[r, cond]],
                                       store.ion_logp[store.at[r, cond]].astype(np.float32), rng.gumbel(size=ions),
                                       P_mz[a:z], P_w[a:z], P_n[a:z], P_err[a:z, 0], *_targets(v))
                q += n_synth
                for i, r in enumerate(prior_rows[b][rng.integers(len(prior_rows[b]), size=self.buckets[b].alone)]):
                    tok = pack.prior_tok[prior_off[r]:prior_off[r + 1]]
                    v["tokens"][q + i, :len(tok)] = tok
                    v["formula"][q + i] = pack.prior_formula[r]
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


def train_role_only(pack: WriterPack) -> bool:
    """Whether every spectrum `Batches` can draw is a training spectrum of a training molecule (a check for tests
    and run starts)."""
    mols, _ = pack.train_spectra()
    role = np.asarray(pack.s_role)[pack.train_rows]
    return bool(((role & ROLE_TRAIN) > 0).all() and pack.molecules["train"].to_numpy()[mols].all())
