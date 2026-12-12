"""Train the cost of a nomination jointly with evidence against its actual rivals.

No optimizer sees a library or identity. The external judge supplies the fitting
mask, masks all remaining outcomes and owns the evaluation. Soft weights name
the rivals worth beating. A positive contrast always favors the row candidate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi.eval.replay import require
from scripts.discovery import choice_model
from scripts.discovery.arbitrate import fit

ARMS = ("physical", "neutral", "additive", "no_physics", "anchor", "conditional")
PRIMARY = "conditional"
PAIRS = tuple((PRIMARY, a) for a in ("additive", "no_physics", "neutral", "anchor"))
ORIGIN = ("search_rank", "search_gap", "new", "new_rank", "shared", "shared_rank")
SEQUENCE = ("missing", "native", "native_rate", "free", "free_rate")
BATTLES = ("vote", "consensus", "isomer", "isomer_consensus", "new_vote", "shared_vote")


@dataclass(frozen=True)
class Design:
    owner: np.ndarray
    start: np.ndarray
    fallback: np.ndarray
    x: dict[str, np.ndarray]
    outside: dict[str, np.ndarray]
    names: dict[str, tuple[str, ...]]


def _gap(value, owner, start, scale, valid=None):
    """A smooth regret relative to the best measured candidate on this query."""
    live = np.ones(len(owner), bool) if valid is None else valid
    v = np.asarray(value, dtype=np.float64)
    require(v.shape == owner.shape and np.isfinite(v[live]).all(), "incomplete common evidence")
    best = np.maximum.reduceat(np.where(live, v, -np.inf), start)
    out = np.zeros_like(v)
    out[live] = 0.5 * np.arcsinh((v[live] - best[owner[live]]) / scale)
    return out


def _battles(heads, comparable, same):
    """Soft Copeland votes against credible challengers, including an isomer contest.

    Missing channels abstain on *both* sides of an edge. Use one common set of
    votes for type-conditioned features. Penalize a lead contradicted by even
    one reader via the weakest signed vote when all available readers agree.
    """
    n = len(heads)
    live = comparable[:, None] & comparable[None, :]
    diff = np.where(live, np.tanh(heads[:, None] - heads[None, :]), 0.0)
    k = live.sum(axis=-1)
    vote = diff.sum(axis=-1) / np.maximum(k, 1)
    win = np.maximum(np.where(live, diff, 1.0).min(axis=-1), 0.0)
    consensus = np.where(k >= 2, win - win.T, 0.0)
    # Estimate rival strength only from evidence measured on both endpoints.
    # This also prevents an unsupported string from appearing to be a best one.
    logit = np.where(live, heads[None, :], 0.0).sum(axis=-1) / np.maximum(k, 1)
    w = np.exp(logit)
    np.fill_diagonal(w, 0.0)

    def against(weights):
        z = weights.sum(axis=1)
        vals = np.column_stack(((weights * vote).sum(axis=1), (weights * consensus).sum(axis=1)))
        return np.divide(vals, z[:, None], out=np.zeros((n, 2)), where=z[:, None] > 0)

    return np.column_stack((against(w), against(w * same)))


def _contrasts(menu, formula, heads, live):
    out = np.empty((len(menu.owner), 4))
    measured = np.ones_like(heads, dtype=bool)
    measured[:, 1] = live
    # Bound pairwise memory by a single slate. No libraries, labels or
    # preselected catalogue rivals enter the attention distribution.
    for i, j in zip(menu.start, np.r_[menu.start[1:], len(heads)], strict=True):
        f = formula[i:j]
        same = (f[:, None] == f[None, :]).all(axis=-1) & f.any(axis=1)[:, None]
        out[i:j] = _battles(heads[i:j], measured[i:j], same)
    return out


def design(menu, tape, common_e):
    owner, start = menu.owner, menu.start
    n = len(owner)
    d = menu.x["direct"]
    native = menu.x["canonical/native"]
    seq_len = tape["length"]
    formula = tape["formula"]
    require(
        len(start) > 0
        and start[0] == 0
        and np.all(np.diff(np.r_[start, n]) > 0)
        and np.array_equal(owner, np.repeat(np.arange(len(start)), np.diff(np.r_[start, n])))
        and d.shape == (n, 16)
        and native.shape == (n, 19)
        and np.array_equal(native[:, :16], d)
        and seq_len.shape == (n,)
        and np.all(seq_len >= 0)
        and formula.shape == (n, 16)
        and formula.dtype.kind in "iu"
        and (formula >= 0).all()
        and menu.fallback.shape == (n,)
        and not np.isinf(menu.fallback).any(),
        "inconsistent ragged support",
    )
    require(
        np.isfinite(common_e["delta_ll_E"]).all() and common_e["delta_ll_E"].shape == (n,),
        "invalid comparative residual",
    )
    live = seq_len > 0
    require(np.isfinite(tape["native"][live]).all(), "missing canonical response")
    free = np.asarray(tape["free"], dtype=np.float64)
    ext = np.column_stack(
        (_gap(free, owner, start, 1, live), _gap(free / np.maximum(seq_len, 1), owner, start, 1, live))
    )
    forward = _gap(common_e["ll_fwd"], owner, start, 5.0)
    energy = _gap(common_e["log_L_E"], owner, start, 5.0)
    core = np.column_stack((native, ext))
    inv = d[:, 6:10]
    # The three heads get one vote each despite differing feature counts.
    # Use twice the 0.5-design coordinates in the edge kernel.
    read = np.column_stack((inv.mean(axis=1), core[:, [17, 19]].mean(axis=1))) * 2
    names = ORIGIN + choice_model.DIRECT + SEQUENCE
    phys = ("forward", "common_e")
    blocks = {}
    labels = {}
    outside = {}

    def add(key, data, features, *, sourced):
        require(data.shape == (n, len(features)) and np.isfinite(data).all(), "invalid score design")
        blocks[key] = np.ascontiguousarray(data, dtype=np.float64)
        labels[key] = features
        outside[key] = menu.outside["direct"] if sourced else np.ones((len(start), 1))

    add("physical", np.column_stack((forward, energy)), phys, sourced=False)
    add(
        "neutral",
        np.column_stack((inv, core[:, 16:], forward, energy)),
        choice_model.DIRECT[:4] + SEQUENCE + phys,
        sourced=False,
    )
    add("additive", np.column_stack((native, forward, energy)), names[:-2] + phys, sourced=True)
    for arm, bridge, extra in (
        ("no_physics", None, ()),
        ("anchor", forward, phys[:1]),
        ("conditional", energy, phys),
    ):
        heads = read if bridge is None else np.column_stack((read, 2 * bridge))
        edges = _contrasts(menu, formula, heads, live)
        evidence = (forward, energy)[: len(extra)]
        source_votes = edges[:, :1] * d[:, [2, 4]]
        add(
            arm,
            np.column_stack((core, *evidence, edges, source_votes)),
            names + extra + BATTLES,
            sourced=True,
        )
    return Design(owner, start, menu.fallback, blocks, outside, labels)


def fit_partition(data, train, truth):
    """Regularized listwise likelihood, with a separate outcome for a missing key.

    The shared optimizer constrains slopes 0,1,3,5 when present. In the
    source-free ablations these positions are aligned with increasing evidence.
    """
    require(
        train.dtype == truth.dtype == bool
        and train.shape == data.start.shape
        and train.any()
        and truth.shape == data.owner.shape,
        "invalid train masks",
    )
    keep = train[data.owner]
    require(
        not truth[~keep].any() and (np.add.reduceat(truth.astype(int), data.start) <= 1).all(),
        "labels outside fitting support or duplicate answer",
    )
    sizes = np.diff(np.r_[data.start, len(keep)])[train]
    offsets = sizes.cumsum() - sizes
    predictions, diagnostics = {}, {}
    y = truth[keep]
    for name in ARMS:
        x = data.x[name]
        beta = fit(x[keep], data.outside[name][train], offsets, y)
        score = x @ beta[: x.shape[1]]
        predictions[name] = np.where(np.isfinite(data.fallback), data.fallback, score)
        diagnostics[name] = {
            "slopes": dict(zip(data.names[name], beta[: x.shape[1]].tolist(), strict=True)),
            "outside": beta[x.shape[1] :].tolist(),
        }
    return predictions, diagnostics
