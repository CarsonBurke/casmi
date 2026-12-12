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
    atoms: int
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
    return WriterConfig(spectra=c.spectra, peaks=c.peaks, alts=c.alts, energies=c.energies, sources=c.sources)


def bucket_of(atoms: np.ndarray, buckets=BUCKETS) -> np.ndarray:
    atoms = np.asarray(atoms)
    b = np.searchsorted(np.array([x.atoms for x in buckets]), atoms, side="left")
    return np.where(atoms > 0, b, len(buckets))


def to_torch(batch: dict[str, np.ndarray], device) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(v).to(device, non_blocking=True) for k, v in batch.items()}


def graph_arrays(source: GraphSource, rows: np.ndarray, n: int) -> dict[str, np.ndarray]:
    d = source.dense(rows, n)
    charge = np.where(d.element >= 0, CLASS_CHARGE[d.node], 0).sum(1)
    return {"element": d.element.astype(np.int8), "node": d.node.astype(np.uint8), "edge": d.edge.astype(np.uint8),
            "charge": charge.astype(np.int8), "ok": d.ok}


class Batches(torch.utils.data.IterableDataset):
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
        sizes = np.array([[len(x) for x in gs] for gs in self.groups], np.float64)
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
        first = q.random(bucket.queries) < self.e180_p[b]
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
    name: str
    batches: list[dict[str, np.ndarray]]


def read_set(name: str, pack: WriterPack, graphs: Path, config: TrunkConfig, qids: np.ndarray, mols: np.ndarray,
             spectra: list[np.ndarray], size: int = 64, buckets=BUCKETS) -> ReadSet:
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
