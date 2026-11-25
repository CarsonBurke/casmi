"""Class and formula conditional posterior over unique CASMI metric keys."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.special import softmax

from casmi.metric import MAX_RANK

CLASSES = ("C1", "C2", "C3")
Cell = tuple[str, str]


def monotone_class_prior(base: Sequence[float], library_evidence: float, library_slope: float,
                         *, unseen_floor: float) -> np.ndarray:
    """Scenario prior in C1/C2/C3 order, with an independent reference-evidence adjustment to C1.

    Supply mass and slope from a guarded calibration fit or an explicit
    sensitivity scenario. Aggregate board MRR probes alone cannot fit them.
    `unseen_floor` reserves positive support for C3 as library evidence rises.
    """
    base = np.asarray(base, dtype=np.float64)
    if base.shape != (3,) or not np.isfinite(base).all() or not (base > 0).all():
        raise ValueError("C1/C2/C3 prior masses must be positive finite values")
    if not (0 < unseen_floor < 1 and np.isfinite(library_evidence)
            and np.isfinite(library_slope) and library_slope >= 0):
        raise ValueError("invalid C3 floor or library evidence adjustment")
    adjustment = library_evidence * library_slope
    if not np.isfinite(adjustment):
        raise ValueError("library evidence adjustment must be finite")
    logits = np.log(base)
    logits[0] += adjustment
    out = (1 - unseen_floor) * softmax(logits)
    out[2] += unseen_floor
    return out


@dataclass(frozen=True)
class Posterior:
    keys: tuple[str, ...]
    classes: tuple[str, ...]
    rows: np.ndarray
    probability: np.ndarray
    omitted: float


def posterior(keys: Sequence[str | None], formulas: Sequence[str], classes: Sequence[str], logits: np.ndarray,
              cell_mass: Mapping[Cell, float], hit_probability: Mapping[Cell, float],
              *, temperature: float = 1.0) -> Posterior:
    """Marginalize mutually exclusive (formula, class) hypotheses.

    `cell_mass` is P(formula, class | spectra) and may leave mass outside the
    supplied cells. `hit_probability` is P(truth included | cell, spectra).
    Positive temperature calibrates logits conditional on inclusion. Within
    a cell, equivalent drawings share one event at their best logit.
    """
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape != (len(keys),) or not (len(keys) == len(formulas) == len(classes)):
        raise ValueError("candidate arrays must have the same length")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    masses = np.asarray(list(cell_mass.values()), dtype=np.float64)
    if not np.isfinite(masses).all() or (masses < 0).any() or masses.sum() > 1 + 1e-12:
        raise ValueError("cell masses must be finite, nonnegative and sum to at most one")
    if cell_mass.keys() != hit_probability.keys():
        raise ValueError("provide a hit probability for every cell")
    for cell, hit in hit_probability.items():
        if cell[1] not in CLASSES or not 0 <= hit <= 1:
            raise ValueError("invalid cell class or hit probability")

    best: dict[Cell, dict[str, int]] = {}
    key_class = {}
    for i, (key, formula, cls) in enumerate(zip(keys, formulas, classes, strict=True)):
        if not key:
            continue
        if cls not in CLASSES or key_class.setdefault(key, cls) != cls:
            raise ValueError("one metric key must have one class")
        if not np.isfinite(logits[i]):
            continue
        cell = (formula, cls)
        if cell not in cell_mass:
            raise ValueError(f"candidate has no mass for cell {cell}")
        group = best.setdefault(cell, {})
        if key not in group or logits[i] > logits[group[key]]:
            group[key] = i

    weight: dict[str, float] = {}
    witness: dict[str, tuple[float, int]] = {}
    for cell, candidates in best.items():
        indices = np.fromiter(candidates.values(), dtype=np.int64, count=len(candidates))
        scores = logits[indices]
        scores = (scores - scores.max()) / temperature
        p = (cell_mass[cell] * hit_probability[cell]) * softmax(scores)
        for key, row, value in zip(candidates, indices, p, strict=True):
            weight[key] = weight.get(key, 0.0) + float(value)
            if key not in witness or value > witness[key][0]:
                witness[key] = (float(value), int(row))

    ordered = tuple(sorted(weight))
    probability = np.array([weight[key] for key in ordered], dtype=np.float64)
    return Posterior(ordered, tuple(key_class[key] for key in ordered),
                     np.array([witness[key][1] for key in ordered], dtype=np.int64),
                     probability, max(0.0, 1.0 - probability.sum()))


def portfolio(distribution: Posterior, limit: int = MAX_RANK, *,
              c3_prefix: Sequence[tuple[int, int]] | None = None) -> np.ndarray:
    """Return candidate row indices maximizing posterior expected RR.

    Optional (min, max) C3 bounds apply to each nonempty prefix of the issued
    list. Without bounds the optimum is simply descending key probability.
    With bounds, an optimal order preserves probability order within C3 and
    within the other classes, so the DP tracks just the prefix's C3 count.
    """
    limit = index(limit)
    if not 0 <= limit <= MAX_RANK:
        raise ValueError(f"limit must be between 0 and {MAX_RANK}")
    order = np.argsort(-distribution.probability, kind="stable")
    size = min(limit, len(order))
    if c3_prefix is None:
        return distribution.rows[order[:size]]
    if len(c3_prefix) != size:
        raise ValueError("supply one bound per issued slot")
    c3 = np.asarray(distribution.classes)[order] == "C3"
    novel, other = order[c3], order[~c3]
    values = np.full((size + 1, size + 1), -np.inf)
    values[0, 0] = 0.0
    chose_novel = np.zeros_like(values, dtype=bool)
    for rank, (lo, hi) in enumerate(c3_prefix, 1):
        lo, hi = index(lo), index(hi)
        if not 0 <= lo <= hi <= rank:
            raise ValueError(f"invalid C3 count bounds at rank {rank}")
        for count in range(max(lo, rank - len(other)), min(hi, len(novel)) + 1):
            n_other = rank - count
            if n_other:
                values[rank, count] = (values[rank - 1, count]
                                       + distribution.probability[other[n_other - 1]] / rank)
            if count:
                value = values[rank - 1, count - 1] + distribution.probability[novel[count - 1]] / rank
                if value > values[rank, count]:
                    values[rank, count], chose_novel[rank, count] = value, True
    count = int(values[size].argmax())
    if not np.isfinite(values[size, count]):
        raise ValueError("the available candidates cannot meet the C3 prefix bounds")
    selected = np.empty(size, dtype=np.int64)
    for rank in range(size, 0, -1):
        if chose_novel[rank, count]:
            selected[rank - 1] = novel[count - 1]
            count -= 1
        else:
            selected[rank - 1] = other[rank - count - 1]
    return distribution.rows[selected]


def calibration(distributions: Sequence[Posterior], truths: Sequence[str], *, bins: int = 15) -> dict[str, float]:
    """Query-level NLL and top-label ECE, including the omitted-truth event."""
    if not distributions or len(distributions) != len(truths) or bins < 1:
        raise ValueError("need matched nonempty queries and a positive number of bins")
    confidence, correct, truth_mass = [], [], []
    for distribution, truth in zip(distributions, truths, strict=True):
        target = (distribution.keys.index(truth) if truth in distribution.keys else len(distribution.keys))
        p = np.r_[distribution.probability, distribution.omitted]
        winner = p.argmax()
        confidence.append(p[winner])
        correct.append(winner == target)
        truth_mass.append(p[target])
    p = np.asarray(confidence)
    group = np.minimum((p * bins).astype(int), bins - 1)
    residual = np.bincount(group, weights=np.asarray(correct) - p, minlength=bins)
    with np.errstate(divide="ignore"):
        return {"nll": float(-np.log(truth_mass).mean()), "ece": float(np.abs(residual).sum() / len(p))}
