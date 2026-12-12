"""Signed conditional site odds. Compare only roots of one cap with one fixed partner.

For a measured scan frame and grammar drawings a and b:

    ranker = AttachmentScorer.load()
    result = ranker.predict(a, b, ranker.observations(scans))

a supplies an arbitrary representative drawing with the desired site atom
class, b is the rooted partner. No comparison between different pairs of
pieces is implied. Bytes refer to far_proposer_grammar rooted certificates.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.discovery import attachment_rank_evidence as ions
from scripts.discovery import attachment_rank_graph as graph
from scripts.discovery.far_proposer import decode
from scripts.discovery.far_proposer_grammar import require, sha

PATH = Path("data/tmp/discovery_attachment_rank_20261211/odds.npz")
WEIGHTS = "d7ef5d194949812d69eb250ca37890eddc3333446326219e83be0045ac7532a6"
GRAPH = "c47c4dca6745e58b3c44a32be6b7851f5db2b953a46c861f7bb827e948e9e6b8"
ION = "6c896b33992e44f99b0d30bead29fed1644f7a788a4089c58425e827a3eefd01"


@dataclass(frozen=True)
class Choice:
    keys: tuple[bytes, ...]
    structural: np.ndarray
    logits: np.ndarray
    equal_one_cut: bool

    def suggestion(self, offered):
        """Optional conservative suggestion among already proposed positions in this cell."""
        available = frozenset(offered)
        require(available.issubset(self.keys), "mixed attachment classes")
        if len(available) < 2 or self.equal_one_cut:
            return None
        allowed = np.array([k in available for k in self.keys])
        prior = self.structural[allowed]
        confidence = 1.0 / np.exp(prior - prior.max()).sum()
        if confidence >= 0.8:
            return None
        best = self.logits[allowed].max()
        winners = np.flatnonzero(allowed & (self.logits >= best - 1e-5 * max(1.0, abs(best))))
        return self.keys[winners[0]] if len(winners) == 1 else None


@dataclass(frozen=True)
class AttachmentScorer:
    prior: np.ndarray
    full: np.ndarray

    @classmethod
    def load(cls, path=PATH, *, without_gnps=False):
        require(sha(Path(path)) == WEIGHTS, "unregistered coefficients")
        require(sha(Path(graph.__file__)) == GRAPH and sha(Path(ions.__file__)) == ION, "feature drift")
        name = "gnps_excluded" if without_gnps else "primary"
        with np.load(path, allow_pickle=False) as f:
            return cls(f[name + "_chem"], f[name + "_full"])

    @staticmethod
    def observations(scans):
        """Raw measurements only. Reuse this result over all candidate groups of a query."""
        return ions.observed(scans, scans)

    def predict(self, representative, partner, observations):
        binding = graph.unmark(representative)
        if binding is None:
            return None
        keys, roots, labels, ends, kind = graph.sites(*binding)
        if len(keys) < 2:
            return None
        require(representative in keys, "invalid root class")
        b, code, _, _ = decode(partner)
        shift = graph.formula(code, True)
        masses, mask, equal = graph.options(labels, ends, kind, roots, shift)
        x = graph.topology(labels, ends, kind, roots, code[b])
        z = ions.evidence(len(keys), masses, mask, observations)[:, 0]
        chem = x @ self.prior
        full = np.column_stack([x, z]) @ self.full
        require(np.isfinite([chem, full]).all(), "invalid site evidence")
        return Choice(keys, chem - chem.mean(), full - full.mean(), equal)
