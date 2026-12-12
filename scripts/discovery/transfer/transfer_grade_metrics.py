"""Paired ranking, conditional discrimination and calibrated outside-event diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from scripts.discovery import rel_reader_grade as reader
from scripts.discovery.refit_model_data import require

CONTROL = "structure"
RANK = reader.RANK
RISK = reader.RISK


def verify_tape(tape, pin, menu, valid):
    """All arms must price every physical alternative before any label can be read."""
    arms = tape.arms
    require(
        valid.ndim == 2
        and valid.dtype == bool
        and valid.any(1).all()
        and tape.sha256 == pin
        and tape.menu == menu
        and isinstance(arms, tuple)
        and len(arms) == len(set(arms)) > 0
        and all(isinstance(k, str) and k and k != CONTROL and " - " not in k for k in arms)
        and tape.logits.dtype == tape.miss.dtype == np.float32
        and tape.logits.shape == (len(arms), *valid.shape)
        and tape.miss.shape == (len(arms), len(valid))
        and np.isfinite(tape.miss).all(),
        "invalid issue, arm names, miss scores or physical positions",
    )
    for z in tape.logits:
        require(
            np.array_equal(np.isfinite(z), valid) and np.isneginf(z[~valid]).all(),
            "unpriced alternative or incorrect padding",
        )


def verify_swaps(tape, valid, peer, reorder):
    """Verify the actual movements and their owner-level identity controls."""
    require(
        tape.peer.dtype == tape.reorder.dtype == np.int64
        and np.array_equal(tape.peer, peer)
        and np.array_equal(tape.reorder, reorder)
        and np.array_equal(np.sort(peer), np.arange(len(valid)))
        and np.array_equal(np.sort(reorder, axis=1), np.sort(np.where(valid, np.arange(valid.shape[1]), -1))),
        "reused, omitted or changed donor",
    )
    moved = {
        "swap_ions": peer != np.arange(len(valid)),
        "swap_prior": (valid & (reorder != np.arange(valid.shape[1]))).any(1),
    }
    for name, active in moved.items():
        if name in tape.arms:
            require("joint" in tape.arms, "missing swap reference")
            a, b = tape.arms.index("joint"), tape.arms.index(name)
            require(
                np.array_equal(tape.logits[a, ~active], tape.logits[b, ~active])
                and np.array_equal(tape.miss[a, ~active], tape.miss[b, ~active]),
                "swap changed an identity control",
            )
    return moved


def miss_auc(prob, outside):
    """Probability that a miss receives more mass than a hit, with equal scores split."""
    positives = int(outside.sum())
    total = positives * (len(outside) - positives)
    if not total:
        return None
    x = np.sort(prob[~outside])
    low = np.searchsorted(x, prob[outside])
    high = np.searchsorted(x, prob[outside], side="right")
    return float((low + high).sum() / (2 * total))


def rivals(z, target, eligible):
    """One half-tie AUC and raw best-rival margin per eligible owner. Omit singleton sets."""
    n, k = z.shape
    require(
        target.shape == (n,)
        and target.dtype.kind == "i"
        and ((target >= 0) & (target <= k)).all()
        and eligible.shape == (n, k)
        and eligible.dtype == bool,
        "invalid comparison axes",
    )
    row = np.arange(n)
    answer = z[row, np.minimum(target, k - 1)]
    require(np.isfinite(answer[target < k]).all(), "answer in padding")
    mask = eligible & (np.arange(k) != target[:, None]) & (target < k)[:, None]
    count = mask.sum(1)
    present = count > 0
    require(np.isfinite(z[mask]).all(), "unscored rival")
    below = ((z < answer[:, None]) & mask).sum(1)
    equal = ((z == answer[:, None]) & mask).sum(1)
    best = np.max(z, where=mask, initial=-np.inf, axis=1)
    values = np.zeros((n, 2))
    values[present, 0] = (below[present] + 0.5 * equal[present]) / count[present]
    values[present, 1] = answer[present].astype(float) - best[present]
    return values, count


@dataclass(frozen=True)
class Metrics:
    names: tuple[str, ...]
    rank: np.ndarray
    risk: np.ndarray
    probability: np.ndarray
    outside: np.ndarray
    tied: dict
    comparisons: np.ndarray
    count: np.ndarray
    first: np.ndarray


def evaluate(tape, target, native, *, lexical=None, order=None):
    """Lexical keys select historical deterministic ties. Receiver uses expected credit."""
    valid = np.isfinite(native)
    names = (*tape.arms, CONTROL)
    require(
        target.shape == (len(native),)
        and ((lexical is None) == (order is None))
        and (lexical is None or lexical.shape == (len(names), len(target))),
        "invalid historical rankings",
    )
    ranks, risks, probability, ties, evidence, leaders = [], [], [], {}, [], []
    for i, name in enumerate(names):
        z = native if name == CONTROL else tape.logits[i]
        if lexical is None:
            credit, equal = reader.positions(z, target)
            leaders.append(z.argmax(1))
        else:
            y = lexical[i]
            credit = np.column_stack((y, y == 1, y > 0))
            same = z == z[np.arange(len(z)), np.minimum(target, z.shape[1] - 1), None]
            equal = (target < z.shape[1]) & (same.sum(1) > 1)
            leaders.append(order[i])
        ranks.append(credit)
        ties[name] = int(np.count_nonzero(equal))
        scores, count = rivals(z, target, valid)
        evidence.append(scores)
        if name != CONTROL:
            costs, prob = reader.posterior(z, tape.miss[i], target)
            risks.append(costs)
            probability.append(prob)
    return Metrics(
        names,
        np.stack(ranks, 1),
        np.stack(risks, 1),
        np.stack(probability, 1),
        target == native.shape[1],
        ties,
        np.stack(evidence, 1),
        count,
        np.stack(leaders, 1),
    )


def paired(family, names, outcomes, metrics, *, draws, risks=None):
    """Simultaneous max-standardized bands within endpoint for all pairwise contrasts."""
    if len(np.unique(family)) < 2:
        return {}
    left, right = np.array(list(combinations(range(len(names)), 2))).T
    delta = outcomes[:, left] - outcomes[:, right]
    if risks is not None:
        fitted = right < len(names) - 1
        extra = np.zeros((*delta.shape[:2], len(RISK)))
        extra[:, fitted] = risks[:, left[fitted]] - risks[:, right[fitted]]
        delta = np.concatenate((delta, extra), axis=2)
    means = delta.mean(0)
    ci, bands = reader.round_grade.intervals(family, delta, draws=draws)
    out = {}
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        cols = (*metrics, *RISK) if risks is not None and names[b] != CONTROL else metrics
        out[f"{names[a]} - {names[b]}"] = {
            k: dict(delta=means[i, j], bootstrap95=ci[i, j].tolist(), simultaneous95=bands[i, j].tolist())
            for j, k in enumerate(cols)
        }
    return out


def summarize(m, family, use, *, draws=reader.DRAWS):
    family = family[use]
    out = reader.concentration(family)
    rank, risks, prob, outside = m.rank[use], m.risk[use], m.probability[use], m.outside[use]
    out["miss_frequency"] = outside.mean()
    out["scores"] = {}
    for i, name in enumerate(m.names):
        score = dict(zip(RANK, rank[:, i].mean(0), strict=True))
        if name != CONTROL:
            x = risks[:, i]
            score.update(
                dict(zip(RISK, x.mean(0), strict=True)),
                miss_probability=prob[:, i].mean(),
                miss_auc=miss_auc(prob[:, i], outside),
                nll_given_hit=(x[~outside, 0] - x[~outside, 1]).mean() if (~outside).any() else None,
            )
        out["scores"][name] = score
    out["matched"] = paired(family, m.names, rank, RANK, risks=risks, draws=draws)
    return out


def comparisons(names, family, use, counts, values, *, draws=reader.DRAWS):
    mask = use & (counts > 0)
    if not mask.any():
        return {}
    block = values[mask]
    out = reader.concentration(family[mask])
    out.update(
        pairs=int(counts[mask].sum()),
        scores={
            name: dict(
                pair_auc=x[:, 0].mean(),
                margin=x[:, 1].mean(),
                margin_q10_50_90=np.quantile(x[:, 1], [0.1, 0.5, 0.9]).tolist(),
            )
            for name, x in zip(names, block.swapaxes(0, 1), strict=True)
        },
        matched=paired(family[mask], names, block, ("pair_auc", "margin"), draws=draws),
    )
    return out


def turnover(m, weight):
    """Exact RR accounting and changes in first choice under fixed tie policies."""
    require(
        weight.shape == m.outside.shape and np.isclose(weight.sum(), 1) and (weight >= 0).all(),
        "invalid owner weights",
    )
    out = {}
    held = m.rank[:, -1, 1] == 1
    for i, name in enumerate(m.names[:-1]):
        d = m.rank[:, i, 0] - m.rank[:, -1, 0]
        out[name] = dict(
            gains=weight @ np.maximum(d, 0),
            cost=weight @ np.maximum(-d, 0),
            wins=int((d > 0).sum()),
            losses=int((d < 0).sum()),
            first_preserved=int((held & (m.rank[:, i, 1] == 1)).sum()),
            first_lost=int((held & (m.rank[:, i, 1] < 1)).sum()),
            first_rescued=int((~held & (m.rank[:, i, 1] == 1)).sum()),
            changed_leaders=int((m.first[:, i] != m.first[:, -1]).sum()),
        )
    return out
