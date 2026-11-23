"""Frozen query-group ranking on the training graph's exact static shape."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.forward.ranking import ranking_metrics, resolve, sha256
from casmi.inverse.annotate import formula_counts
from casmi.inverse.collate import HostCollator
from casmi.inverse.data import FingerprintStore, MolBatch, fp_cache, key_hash
from casmi.inverse.train import IsomerEval
from casmi.molgraph import GraphStore, graph_cache
from casmi.spectra import LIB_INDEX
from casmi.structure import featurise


class CachedCandidates:
    def __init__(self, candidates: pl.DataFrame):
        fp, graph = fp_cache(), graph_cache()
        rows = featurise.ensure(candidates['smiles'], {"drawn": graph.drawn, "fp": fp, "molgraph": graph}, workers=20)
        self.fp_rows, self.graph_rows = rows["fp"], rows["molgraph"]
        self.fps, self.graphs = FingerprintStore.cached(fp), GraphStore.cached(graph)
        self.hashes = np.array([key_hash(k or '') for k in candidates['metric_key']], np.int64)

    def fp_lengths(self, src, rows):
        return self.fps.lengths(self.fp_rows[rows])

    def atoms(self, src, rows):
        return self.graphs.atoms(self.graph_rows[rows])

    def molecule_hashes(self, src, rows):
        return self.hashes[rows]

    def batch(self, src, rows, slots):
        return MolBatch(self.fps.gather(self.fp_rows[rows]), slots, self.hashes[rows], self.graphs,
                        self.graph_rows[rows])


class ShortlistEval(IsomerEval):
    """Scores every supported candidate/acquisition pair without another CUDA graph.

    Missing truth and unsupported candidates stay in the metric denominator. Scores
    aggregate joint retrieval/cross evidence by mean over frozen acquisitions.
    """
    def __init__(self, manifest_path: Path, spectra, shape, workers: int):
        manifest = json.loads(resolve(manifest_path).read_text())
        if manifest['status'] != 'ready':
            raise ValueError('development protocol is not ready')
        for name in ('dev_queries', 'dev_candidates'):
            item = manifest['inputs'][name]
            if sha256(resolve(item['path'])) != item['sha256']:
                raise ValueError(f'frozen ranking input changed: {name}')
        self.queries = pl.read_parquet(resolve(manifest['inputs']['dev_queries']['path']))
        self.candidates = pl.read_parquet(resolve(manifest['inputs']['dev_candidates']['path']))
        self.mols = CachedCandidates(self.candidates)
        # Candidates of the fingerprint and graph caches, outside the batch stores: collated on the host.
        self.collator, self.shape, self.prefix = HostCollator(shape, spectra, self.mols), shape, ""
        self.workers = workers  # collated on the host by loader processes (`IsomerEval.batches`)
        specs, rows = [], []
        self.owner = []
        for qid, acquisitions in self.queries.select('qid', 'spectra').iter_rows():
            indices = np.flatnonzero(self.candidates['qid'].to_numpy() == qid)
            for spec in acquisitions:
                if len(indices):
                    specs.append(spec)
                    rows.append(indices)
                    self.owner.extend(indices.tolist())
        if not rows:
            raise ValueError('development list has no supported pairs')
        self.specs = np.array(specs, np.int64)
        self.n_cands = np.array([len(r) for r in rows], np.int64)
        self.first = np.r_[0, np.cumsum(self.n_cands)[:-1]]
        self.cand_row = np.concatenate(rows)
        self.cand_src = np.zeros(len(self.cand_row), np.int64)
        self.cand_spec = np.repeat(np.arange(len(specs)), self.n_cands)
        self.cand_formula = formula_counts(self.candidates['formula'].to_list())[self.cand_row]
        self.C = shape.slots_per_spectrum
        self.units = np.array([(k, a, min(a + self.C, first + n))
                               for k, (first, n) in enumerate(zip(self.first.tolist(), self.n_cands.tolist(), strict=True))
                               for a in range(first, first + n, self.C)], np.int64)
        self.plans = self._plan()
        self.owner = np.asarray(self.owner)

    @torch.no_grad()
    def __call__(self, forward, scale, device):
        # Deployment conditions all acquisitions as the unknown library. Preserve
        # buffer storage for both captured graphs and restore training conditioning.
        encoder = forward.model.spec
        if not encoder.redirectable:  # no library conditioning: every acquisition is served as it is trained
            bi, cross = self.scores(forward, scale, device)
            return self._metrics(bi, cross)
        if encoder.unseen_lib.item() != LIB_INDEX["unknown"]:
            raise ValueError("shortlist selection requires deployed unknown-library conditioning")
        seen = encoder.lib_seen.clone()
        try:
            encoder.lib_seen.zero_()
            bi, cross = self.scores(forward, scale, device)
        finally:
            encoder.lib_seen.copy_(seen)
        return self._metrics(bi, cross)

    def _metrics(self, bi: torch.Tensor, cross: torch.Tensor | None) -> dict:
        joint = (bi if cross is None else bi + cross).cpu().numpy()
        sums = np.bincount(self.owner, weights=joint, minlength=len(self.candidates))
        counts = np.bincount(self.owner, minlength=len(self.candidates))
        self.last_scores = np.full(len(self.candidates), np.nan)
        np.divide(sums, counts, out=self.last_scores, where=counts > 0)
        return ranking_metrics(self.queries, self.candidates, self.last_scores)
