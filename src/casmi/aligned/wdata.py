"""The writer's batches, from the pack's arrays alone (`casmi.aligned.pack`): no RDKit, no parsing.

A batch is one flat buffer (`casmi.batchbuf`) of one static shape, a `Bucket`: `queries` structures with spectra and
`alone` structures with their formula only, every structure at most `length` tokens. Structure lengths are skewed
(median 44 tokens, 1% over 116), so the shapes are a few length buckets of about equal token mass and a row goes to
the shortest that holds it.

Training (`Batches`): a query is a training molecule (half of the draws from Enveda-180 molecules, half from the
rest: the two populations the selection read weighs equally), 1..`spectra` of its training spectra (the count drawn
from the evaluation queries' distribution), one of its spellings. The formula-only rows are prior structures of the
same bucket, drawn uniformly within it.

Reads (`query_batches`): given queries (pack spectrum rows and a molecule each), their batches in the same shapes; the
formula-only half holds the same structures, so one forward pass reads both the conditional and the formula-only
likelihood.

Peaks kept for a query of k spectra: each spectrum's `peaks // k` heaviest by weight (at most the pack's), in m/z
order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numba import njit

from casmi.aligned.pack import ROLE_TRAIN, WriterPack
from casmi.aligned.writer import ABSENT, N_ELEMENTS, WriterConfig
from casmi.batchbuf import layout, views


@dataclass(frozen=True)
class Bucket:
    length: int  # tokens, BOS and EOS included
    queries: int
    alone: int

    def fields(self, c: WriterConfig) -> dict:
        b, s, t, a = self.queries, c.spectra, c.peaks, c.alts
        return {"tokens": (np.uint8, (b + self.alone, self.length)), "formula": (np.int16, (b + self.alone, N_ELEMENTS)),
                "s_adduct": (np.int16, (b, s)), "s_ce": (np.float32, (b, s)), "s_pmz": (np.float32, (b, s)),
                "p_slot": (np.uint8, (b, t)), "p_mz": (np.float32, (b, t)), "p_w": (np.float32, (b, t)),
                "p_n": (np.uint8, (b, t)), "p_alt": (np.uint8, (b, t, a, N_ELEMENTS)), "p_err": (np.int16, (b, t, a)),
                "p_kind": (np.uint8, (b, t, a))}


# About 21k target tokens a batch; a third of them queries'.
BUCKETS = (Bucket(56, 256, 384), Bucket(88, 160, 240), Bucket(162, 88, 128))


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

    def __init__(self, path, config: WriterConfig, buckets: tuple[Bucket, ...] = BUCKETS, entropy: int = 0):
        self.path, self.config, self.buckets, self.entropy = path, config, buckets, entropy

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
        prior_off = np.asarray(pack.prior_off)
        prior_bucket = bucket_of(np.diff(prior_off), self.buckets)
        prior_rows = [np.flatnonzero(prior_bucket == b) for b in range(len(self.buckets))]
        evidence = _evidence(pack)
        shapes = [Shape(b, c) for b in self.buckets]
        open_ = [shape.empty(pad) for shape in shapes]
        filled = [0] * len(shapes)
        while True:
            g = groups[int(rng.random() < 0.5)]
            j = g[rng.integers(len(g))]
            mol = mols[j]
            spelling = rng.integers(m_sp[mol], m_sp[mol + 1])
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
                q = self.buckets[b].queries
                for i, r in enumerate(prior_rows[b][rng.integers(len(prior_rows[b]), size=self.buckets[b].alone)]):
                    tok = pack.prior_tok[prior_off[r]:prior_off[r + 1]]
                    v["tokens"][q + i, :len(tok)] = tok
                    v["formula"][q + i] = pack.prior_formula[r]
                yield b, torch.from_numpy(buf)
                open_[b], filled[b] = shapes[b].empty(pad), 0


def query_batches(pack: WriterPack, config: WriterConfig, spectra: list[np.ndarray], mols: np.ndarray,
                  buckets: tuple[Bucket, ...] = BUCKETS) -> list[tuple[int, torch.Tensor, np.ndarray]]:
    """Read batches (bucket index, buffer, the queries' positions in the input) of queries given as pack spectrum
    rows and a pack molecule each, the target a molecule's first spelling. A query's first `config.spectra` spectra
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
