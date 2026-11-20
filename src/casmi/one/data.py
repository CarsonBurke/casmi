"""The graph writer's batches: the SMILES writer's training data (`casmi.aligned.wdata`) with graphs as targets.

The populations, draws and evidence are the SMILES writer's, so the two writers differ in what they write and not
in what they learn from: a batch holds `queries` training molecules with 1..9 of their measured spectra (half from
Enveda-180 molecules, half from the rest, uniformly within each; the spectrum count drawn from the evaluation
queries'), `synth` prior structures with synthesised spectra (`wdata.SynthRows`, the templates' noise) and `alone`
prior structures with their formula only (the chemistry prior's rows), the prior rows drawn by `wdata.draw_rows`
with `np_share`. The evidence fill and annotation are `wdata`'s own functions, every collision energy read
(`energies` = `MAX_CE_VALUES`, the lossless energies recipe).

Under a hold-out (`casmi.aligned.holdout`, honoured by `WriterPack(path, holdout)`): no query, template, prior row or
synthesised spectrum of a held-out structure is drawn, as for the SMILES writer.

Shapes: atom buckets (`BUCKETS`), each a static (rows, N) with about equal pair mass (rows x N^2), since the pair
states are most of a step's work; a structure goes to the smallest bucket that holds its heavy atoms. A batch's
bucket is drawn in proportion to the batches of it the drawn queries fill. Batch n of a stream is a function of
(seed, n) alone (generators seeded (seed, 2, n, stream)), so a resumed run continues its stream exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from casmi.aligned.pack import WriterPack
from casmi.aligned.wdata import (
    Bucket,
    Shape,
    SynthRows,
    _evidence,
    _targets,
    annotate,
    draw_rows,
    evidence_rows,
    fill_query,
    spectra_counts,
)
from casmi.aligned.writer import WriterConfig
from casmi.one.graphs import CLASS_CHARGE, GraphSource, PackGraphs
from casmi.one.trunk import EVIDENCE, TrunkConfig


@dataclass(frozen=True)
class AtomBucket:
    atoms: int  # N, atom slots
    queries: int
    synth: int
    alone: int

    @property
    def rows(self) -> int:
        return self.queries + self.synth + self.alone

    @property
    def evidence(self) -> int:
        return self.queries + self.synth


BUCKETS = (AtomBucket(24, 128, 128, 128), AtomBucket(40, 48, 46, 46), AtomBucket(64, 18, 18, 18), AtomBucket(96, 8, 8, 8))
STREAMS = ("bucket", "queries", "synth", "alone")


def evidence_config(c: TrunkConfig) -> WriterConfig:
    """The `WriterConfig` that `wdata`'s fills read (spectra, peaks, alternatives, energies)."""
    return WriterConfig(spectra=c.spectra, peaks=c.peaks, alts=c.alts, energies=c.energies, sources=c.sources)


def bucket_of(atoms: np.ndarray, buckets=BUCKETS) -> np.ndarray:
    """The first bucket holding each atom count (len(buckets): none, or no graph)."""
    atoms = np.asarray(atoms)
    b = np.searchsorted(np.array([x.atoms for x in buckets]), atoms, side="left")
    return np.where(atoms > 0, b, len(buckets))


def to_torch(batch: dict[str, np.ndarray], device) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(v).to(device, non_blocking=True) for k, v in batch.items()}


def graph_arrays(source: GraphSource, rows: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Dense graph fields of cache rows (`casmi.one.graphs.Dense`) and each one's net charge."""
    d = source.dense(rows, n)
    charge = np.where(d.element >= 0, CLASS_CHARGE[d.node], 0).sum(1)
    return {"element": d.element.astype(np.int8), "node": d.node.astype(np.uint8), "edge": d.edge.astype(np.uint8),
            "charge": charge.astype(np.int8), "ok": d.ok}


class Batches(torch.utils.data.IterableDataset):
    """The stream of training batches from batch `start` on (module docstring): dicts of numpy arrays with the graph
    fields of every row (`graph_arrays`), `formula` (rows, E), the `EVIDENCE` fields of the first
    `queries + synth` rows, and `bucket`."""

    def __init__(self, pack: Path, graphs: Path, config: TrunkConfig, synth: Path, np_share: float, seed: int = 0,
                 start: int = 0, holdout: Path | None = None, buckets=BUCKETS):
        self.args = dict(pack=pack, graphs=graphs, config=config, synth=synth, np_share=np_share, seed=seed,
                         start=start, holdout=holdout, buckets=buckets)
        self._ready = False

    def __getstate__(self) -> dict:
        return {"args": self.args, "_ready": False}

    def _prepare(self) -> None:
        a = self.args
        pack = WriterPack(a["pack"], a["holdout"]) if a["holdout"] else WriterPack(a["pack"])
        index = PackGraphs(pack, a["graphs"])
        self.pack, self.source, self.buckets = pack, GraphSource(), a["buckets"]
        self.ec = evidence_config(a["config"])
        self.mol_rows, self.prior_rows = index.mol_rows, index.prior_rows
        mols, off = pack.train_spectra()
        self.mols, self.off, self.rows = mols, off, pack.train_rows
        nb = len(self.buckets)
        m_rows = self.mol_rows[mols]
        m_bucket = np.where(self.source.supported(m_rows), bucket_of(self.source.atoms(m_rows), self.buckets), nb)
        e180 = pack.molecules["e180"].to_numpy()[mols]
        self.groups = [[np.flatnonzero((m_bucket == b) & g) for g in (e180, ~e180)] for b in range(nb)]
        # A query is an Enveda-180 molecule with probability one half, then uniform within its population: the
        # share of the queries in bucket b, and within b the Enveda-180 share.
        sizes = np.array([[len(x) for x in gs] for gs in self.groups], np.float64)  # (buckets, 2)
        mass = 0.5 * sizes / sizes.sum(0).clip(min=1)
        self.e180_p = mass[:, 0] / mass.sum(1).clip(min=1e-12)
        per_batch = mass.sum(1) / np.array([b.queries for b in self.buckets])
        self.bucket_p = per_batch / per_batch.sum()
        counts = spectra_counts(pack)[: self.ec.spectra + 1]
        self.counts = counts / counts.sum()
        self.m_formula = np.asarray(pack.m_formula)
        p_bucket = np.where(self.source.supported(self.prior_rows), bucket_of(self.source.atoms(self.prior_rows), self.buckets), nb)
        held = getattr(pack, "prior_held", np.zeros(len(p_bucket), bool))
        p_bucket = np.where(held, nb, p_bucket)
        is_np = np.asarray(pack.prior_np)
        self.prior = [np.flatnonzero(p_bucket == b) for b in range(nb)]
        self.prior_np = [r[is_np[r]] for r in self.prior]
        self.synth = SynthRows(a["synth"], pack, self.ec, self.counts)
        self.synth_rows = [r[self.synth.has[r]] for r in self.prior]
        self.synth_np = [r[is_np[r]] for r in self.synth_rows]
        self.evidence = _evidence(pack)
        self.deltas = np.asarray(pack.adduct_deltas)
        self.shapes = [Shape(Bucket(2, b.evidence, 0), self.ec) for b in self.buckets]
        self._ready = True

    def batch(self, n: int) -> dict[str, np.ndarray]:
        if not self._ready:
            self._prepare()
        a, pack = self.args, self.pack
        rng = {name: np.random.default_rng([a["seed"], 2, n, i]) for i, name in enumerate(STREAMS)}
        b = int(rng["bucket"].choice(len(self.buckets), p=self.bucket_p))
        bucket = self.buckets[b]
        _, v = self.shapes[b].empty(0)
        q = rng["queries"]
        g0, g1 = self.groups[b]
        first = q.random(bucket.queries) < self.e180_p[b]  # e180_p is 0 where the bucket holds no such molecule
        pick = g1[q.integers(len(g1), size=bucket.queries)]
        if len(g0):
            pick = np.where(first, g0[q.integers(len(g0), size=bucket.queries)], pick)
        graph_rows = [self.mol_rows[self.mols[pick]]]
        formula = [self.m_formula[self.mols[pick]]]
        for i, j in enumerate(pick):
            own = self.rows[self.off[j]:self.off[j + 1]]
            k = min(int(q.choice(len(self.counts), p=self.counts)), len(own))
            fill_query(i, np.sort(q.choice(own, k, replace=False)), self.ec.peaks // k, *self.evidence, *_targets(v))
        s = rng["synth"]
        synth = draw_rows(s, self.synth_rows[b], self.synth_np[b], bucket.synth, a["np_share"])
        for i, r in enumerate(synth, bucket.queries):
            v["formula"][i] = pack.prior_formula[r]
            self.synth.fill(v, i, r, s)
            annotate(v, i, pack.prior_formula[r], self.deltas)
        alone = draw_rows(rng["alone"], self.prior[b], self.prior_np[b], bucket.alone, a["np_share"])
        graph_rows += [self.prior_rows[synth], self.prior_rows[alone]]
        formula += [np.asarray(pack.prior_formula)[synth], np.asarray(pack.prior_formula)[alone]]
        out = graph_arrays(self.source, np.concatenate(graph_rows), bucket.atoms)
        out["formula"] = np.concatenate(formula).astype(np.int16)
        out |= {k: v[k] for k in EVIDENCE}
        out["bucket"] = np.array(b)
        return out

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        w, workers = (0, 1) if info is None else (info.id, info.num_workers)
        n = self.args["start"] + w
        while True:
            yield self.batch(n)
            n += workers


@dataclass
class ReadSet:
    """A fixed read: queries as pack molecules with their spectra, batched by atom bucket (`batches`), each batch the
    `graph_arrays` and `formula` of its truths, the `EVIDENCE` of their spectra, and `qid` (the query ids)."""

    name: str
    batches: list[dict[str, np.ndarray]]


def read_set(name: str, pack: WriterPack, graphs: Path, config: TrunkConfig, qids: np.ndarray, mols: np.ndarray,
             spectra: list[np.ndarray], size: int = 64, buckets=BUCKETS) -> ReadSet:
    """The read of queries (pack molecules `mols`, pack spectrum rows each), truths without a graph left out."""
    ec = evidence_config(config)
    source, index = GraphSource(), PackGraphs(pack, graphs)
    rows = index.mol_rows[mols]
    b_of = np.where(source.supported(rows), bucket_of(source.atoms(rows), buckets), len(buckets))
    has = np.array([len(s) > 0 for s in spectra])
    out = []
    for b, bucket in enumerate(buckets):
        todo = np.flatnonzero((b_of == b) & has)
        for lo in range(0, len(todo), size):
            part = todo[lo:lo + size]
            batch = graph_arrays(source, rows[part], bucket.atoms)
            batch["formula"] = np.asarray(pack.m_formula)[mols[part]].astype(np.int16)
            batch |= evidence_rows(pack, ec, [spectra[i] for i in part])
            batch["qid"] = np.asarray(qids)[part]
            out.append(batch)
    return ReadSet(name, out)
