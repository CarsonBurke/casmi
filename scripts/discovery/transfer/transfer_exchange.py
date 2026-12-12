"""Label-free, composition-preserving provenance exchange and whole-acquisition donors."""

from __future__ import annotations

import numpy as np

from scripts.discovery import rel_issue, rel_live_inputs, rel_live_swap, rel_switch
from scripts.discovery.refit_model_data import require

HISTORY = rel_live_swap.HISTORY


def provenance(valid, formula=None):
    """Rotate a random cycle per (owner, known formula), preserving singleton and unknowns.

    Each eligible rival is equally likely to be the donor. No rank adjacency
    enters the cycle. All receiver entries for one owner have one composition.
    """
    require(
        valid.dtype == bool and valid.ndim == 2 and valid.any(1).all(),
        "empty or invalid molecular menu",
    )
    n, k = valid.shape
    position = np.broadcast_to(np.arange(k, dtype=np.int64), (n, k))
    order = np.random.default_rng(20261212).permuted(position, axis=1)
    result = np.where(valid, position, -1)
    eligible = valid
    if formula is not None:
        require(formula.shape == valid.shape and formula.dtype.kind in "OU", "wrong formula axis")
        eligible = valid & (formula != "")
        groups = np.take_along_axis(formula, order, axis=1)
        order = np.take_along_axis(order, groups.argsort(axis=1, kind="stable"), axis=1)
    row, index = np.nonzero(np.take_along_axis(eligible, order, axis=1))
    col = order[row, index]
    if not len(row):
        return result
    end = np.r_[row[:-1] != row[1:], True]
    if formula is not None:
        labels = formula[row, col]
        end[:-1] |= labels[:-1] != labels[1:]
    nxt = np.roll(col, -1)
    nxt[end] = col[np.r_[True, end[:-1]]]
    result[row, col] = nxt
    return result


def historical_formula(history, selected):
    _, owner, tab = rel_live_inputs.source.offers()
    require(
        np.array_equal(history.owner, owner) and np.array_equal(history.keys, tab["mk"].to_numpy()),
        "changed retained candidates",
    )
    return np.where(selected >= 0, tab["formula"].fill_null("").to_numpy()[selected], "")


def receiver(menu):
    pair = rel_switch.pairing(menu)
    return pair.source, provenance(menu.valid)


def historical(history):
    selected = history.selected()
    formula = historical_formula(history, selected)
    peer, _, _ = rel_live_swap.assignment(history)
    return peer, provenance(selected >= 0, formula)


def exchange(role):
    """Return int64 peer[N] and source column[N,K] arrays, with -1 for padding."""
    require(role in ("receiver", "historical"), "unknown exchange role")
    if role == "receiver":
        return receiver(rel_issue.load_receiver())
    return historical(rel_live_inputs.load(HISTORY))
