"""Physical generation decisions shared by arbitrary raw queries and replay."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Routes:
    route: np.ndarray
    owner: np.ndarray
    group: np.ndarray
    prior: np.ndarray
    budget: np.ndarray


def select(routes, *, depth=8, budget=1024):
    """Use only measured route probabilities, with deterministic largest remainders.

    Unselected mass stays unassigned. Each chosen branch receives at least one
    attempt, then the remaining capacity follows the conditional route law.
    """
    if not 1 <= depth <= budget:
        raise ValueError("invalid beam")
    selected = []
    capacity = []
    for a, b in zip(routes.offsets[:-1], routes.offsets[1:], strict=True):
        active = np.flatnonzero(routes.active[a:b]) + a
        if not len(active):
            continue
        order = np.lexsort((routes.group[active], -routes.probability[active]))
        idx = active[order[:depth]]
        prior = routes.probability[idx]
        if not ((prior > 0).all() and prior.sum() <= 1 + 1e-9):
            raise ValueError("invalid formula probabilities")
        extra = (budget - len(idx)) * prior / prior.sum()
        allot = np.floor(extra).astype(np.int64) + 1
        rank = np.argsort(-(extra - np.floor(extra)), kind="stable")
        allot[rank[: budget - allot.sum()]] += 1
        selected.append(idx)
        capacity.append(allot)
    idx = np.concatenate(selected) if selected else np.empty(0, np.int64)
    cap = np.concatenate(capacity) if capacity else np.empty(0, np.int64)
    return Routes(idx, routes.owner[idx], routes.group[idx], routes.probability[idx], cap)
