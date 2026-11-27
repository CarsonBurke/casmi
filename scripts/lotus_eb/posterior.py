"""Shrink taxonomic evidence from distinct spectral anchors; permute only eligible rank slots."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from scripts.lotus_eb.taxonomy import RANKS

MARGIN = 2.
STRENGTH = 20.
MIN_ANCHORS = 4
ACTIVATION_SE = 1.645
RANK_WEIGHTS = {"order": .15, "family": .35, "genus": .35, "species": .15}


def _memberships(frame: pl.DataFrame, rank: str) -> pl.DataFrame:
    return (
        frame.select("ik14", rank)
        .with_columns(size=pl.col(rank).list.len())
        .filter(pl.col("size") > 0)
        .explode(rank)
        .with_columns(weight=1. / pl.col("size"))
    )


def _collision(memberships: pl.DataFrame, rank: str) -> tuple[int, float | None]:
    n = memberships["ik14"].n_unique()
    if n < 2:
        return n, None
    # Two distinct keys, and one uniformly sampled annotation per key.
    sum_squared = memberships.group_by(rank).agg(pl.col("weight").sum().pow(2))["weight"].sum()
    same_key = memberships["weight"].pow(2).sum()
    return n, max(0., (sum_squared - same_key) / (n * (n - 1)))


class Catalogue:
    def __init__(self, table: pl.DataFrame, used: pl.Series):
        lotus = table.filter("lotus")
        self.random_lotus = {rank: _collision(_memberships(lotus, rank), rank) for rank in RANKS}
        pooled = table.select("ik14", *(
            pl.when(pl.col(rank).list.len() > 0).then(pl.col(rank)).otherwise(pl.col(f"pooled_{rank}"))
            .alias(rank) if rank in {"genus", "species"} else pl.col(rank)
            for rank in RANK_WEIGHTS
        ))
        self.p0 = {}
        self.index = {}
        self.annotations = {}
        for rank in RANK_WEIGHTS:
            freq = _memberships(pooled, rank).group_by(rank).agg(pl.col("weight").sum()).sort(rank)
            counts = freq["weight"].to_numpy()
            self.p0[rank] = counts / counts.sum()
            lookup = {name: i for i, name in enumerate(freq[rank])}
            self.index[rank] = lookup
            selected = pooled.filter(pl.col("ik14").is_in(used.implode())).select("ik14", rank)
            self.annotations[rank] = {
                key: np.array([lookup[taxon] for taxon in taxa], dtype=np.int32)
                for key, taxa in selected.iter_rows() if taxa
            }

    def census(self, anchors: pl.DataFrame, table: pl.DataFrame) -> dict:
        # Keep one representative drawing for each predicted competition key.
        draws = anchors.unique("key", keep="first", maintain_order=True)["ik14"].unique()
        annotated = table.filter(pl.col("ik14").is_in(draws.implode()))
        results = {}
        for rank in RANKS:
            n, observed = _collision(_memberships(annotated, rank), rank)
            ref_n, expected = self.random_lotus[rank]
            results[rank] = {
                "annotated": n, "collision": observed,
                "random_lotus_annotated_keys": ref_n, "random_lotus_collision": expected,
                "ratio": None if observed is None or not expected else observed / expected,
            }
        return {"anchor_queries": anchors.height, "distinct_keys": anchors["key"].n_unique(),
                "distinct_drawings": len(draws), "rank": results}


@dataclass
class RankContext:
    by_key: dict[str, int]
    source: csr_matrix
    counts: np.ndarray
    overlap: csr_matrix
    overlap_ex_self: np.ndarray
    p0: np.ndarray

    @classmethod
    def fit(cls, anchors: list[tuple[str, str]], annotations: dict, p0: np.ndarray) -> RankContext:
        keys, indices, weights, offsets = [], [], [], [0]
        for key, drawing in anchors:
            taxa = annotations.get(drawing)
            if taxa is None:
                continue
            keys.append(key)
            indices.extend(taxa)
            weights.extend(np.full(len(taxa), 1. / len(taxa)))
            offsets.append(len(indices))
        source = csr_matrix((np.asarray(weights), np.asarray(indices, dtype=np.int32),
                             np.asarray(offsets, dtype=np.int32)), shape=(len(keys), len(p0)))
        counts = np.bincount(source.indices, weights=source.data, minlength=len(p0))
        weighted = source.multiply(1. / p0)
        overlap = (source @ weighted.T).tocsc()
        support = np.asarray(weighted @ counts).ravel() - overlap.diagonal()
        return cls({k: i for i, k in enumerate(keys)}, source, counts, overlap, support, p0)

    def predictive(self, excluded: str) -> tuple[bool, int, float | None]:
        j = self.by_key.get(excluded)
        n = self.source.shape[0] - (j is not None)
        if n < MIN_ANCHORS:
            return False, n, None
        support = self.overlap_ex_self
        if j is not None:
            support = support - self.overlap[:, j].toarray().ravel()
            support = np.delete(support, j)
        log_lift = np.log((STRENGTH + support) / (STRENGTH + n - 1.))
        mean = float(log_lift.mean())
        stderr = float(log_lift.std(ddof=1) / np.sqrt(n))
        return mean > ACTIVATION_SE * stderr, n, mean

    def log_ratio(self, excluded: str, target_taxa: np.ndarray, n: int) -> float:
        votes = self.counts[target_taxa]
        j = self.by_key.get(excluded)
        if j is not None:
            old = self.source.indices[self.source.indptr[j]:self.source.indptr[j + 1]]
            votes -= np.isin(target_taxa, old) / len(old)
        ratio = (STRENGTH + np.mean(votes / self.p0[target_taxa])) / (STRENGTH + n)
        return float(np.clip(np.log(ratio), -2., 2.))


def tie_positions(base: np.ndarray, formula: np.ndarray) -> np.ndarray:
    """Only same-formula keys at most two weighted log-likelihood nats from the leader."""
    if len(base) < 2 or not formula[0]:
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero((base[0] - base <= MARGIN) & (formula == formula[0]))


def rerank(
    scores: np.ndarray, drawings: list[str], eligible: np.ndarray, excluded: str,
    contexts: dict[str, RankContext], annotations: dict[str, dict[str, np.ndarray]],
) -> tuple[np.ndarray, dict[str, tuple[bool, int, float | None]], int]:
    """Preserve the score positions occupied by ineligible and different-coverage keys."""
    new = scores.copy()
    # Report activation even when no two annotated contenders can exchange places.
    active = {rank: state.predictive(excluded) for rank, state in contexts.items()}
    if len(eligible) < 2:
        return new, active, 0
    # Candidates can exchange positions only if all active ranks have identical coverage.
    # A missing taxon then cannot change a candidate's occupied slot.
    masks = np.zeros(len(eligible), dtype=np.uint8)
    lift = np.zeros(len(eligible))
    for bit, (rank, weight) in enumerate(RANK_WEIGHTS.items()):
        on, n, _ = active[rank]
        if not on:
            continue
        for i, position in enumerate(eligible):
            taxa = annotations[rank].get(drawings[position])
            if taxa is not None:
                masks[i] |= 1 << bit
                lift[i] += weight * contexts[rank].log_ratio(excluded, taxa, n)
    supported = 0
    for mask in np.unique(masks):
        if not mask:
            continue
        match = masks == mask
        locations = eligible[match]
        if len(locations) < 2 or np.ptp(lift[match]) < 1.e-12:
            continue
        supported += len(locations)
        amended = scores[locations] + lift[match]
        priority = np.argsort(-amended, kind="stable")
        new[locations[priority]] = scores[locations]  # native score multiset in the same slots
    return new, active, supported
