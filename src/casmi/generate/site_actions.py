"""Exact action menus and labels for the neutral graph 2-switch grammar."""

from __future__ import annotations

from operator import index

import numpy as np
from numba import njit

from casmi.chem import metric_key
from casmi.generate.switch import Graph, H, _apply, apply_switch, skeleton_hash, switches, to_smiles, units

SWITCH = 0
ACTION_WIDTH = 5
_MAX_SITE = np.iinfo(np.int32).max


def switch_actions(parent: Graph) -> np.ndarray:
    """Return every graph-legal [op, a, b, c, d] row in the reference menu order.

    The old units are (a, b) and (c, d). The new units are (a, c) and (b, d).
    At most one of b and d is the hydrogen sentinel. Keep symmetric actions
    so a scorer can aggregate them over their shared product.
    """
    rows = switches(parent.bonds, parent.hs, units(parent.bonds, parent.hs))
    out = np.empty((len(rows), ACTION_WIDTH), dtype=np.int32)
    out[:, 0] = SWITCH
    out[:, 1:] = rows[:, 3:]
    return out


@njit(cache=True)
def _distinct(a, b, c, d):
    return a != c and b not in (a, c, d) and d not in (a, c)


@njit(cache=True)
def _has_old_units(bonds, hs, a, b, c, d):
    n = len(hs)
    if not (0 <= a < n and 0 <= c < n and H <= b < n and H <= d < n and _distinct(a, b, c, d)):
        return False
    left = hs[a] if b == H else bonds[a, b]
    right = hs[c] if d == H else bonds[c, d]
    return left > 0 and right > 0


def _action_values(action: np.ndarray) -> tuple[int, int, int, int] | None:
    row = np.asarray(action)
    if row.shape != (ACTION_WIDTH,) or row.dtype.kind not in "iu" or int(row[0]) != SWITCH:
        return None
    a, b, c, d = map(int, row[1:])
    return (a, b, c, d) if min(a, b, c, d) >= H and max(a, b, c, d) <= _MAX_SITE else None


def apply_action(parent: Graph, action: np.ndarray) -> Graph | None:
    """Materialize one checked switch in the parent's atom indexing."""
    sites = _action_values(action)
    if sites is None:
        return None
    if not _has_old_units(parent.bonds, parent.hs, *sites):
        return None
    ok, bonds, hs = apply_switch(parent.bonds, parent.hs, *sites)
    return Graph(parent.element, hs, bonds) if ok else None


@njit(cache=True)
def _oriented(a, b, c, d, orientation):
    if orientation == 0:
        return a, b, c, d
    if b != H:
        return b, a, c, d
    return a, b, d, c


def reverse_action(action: np.ndarray) -> np.ndarray:
    """Return the inverse's exact canonical menu row in the same atom frame."""
    sites = _action_values(action)
    if sites is None:
        raise ValueError("expected a switch action")
    a, b, c, d = sites
    if min(a, c) < 0 or min(b, d) < H or not _distinct(a, b, c, d):
        raise ValueError("invalid switch endpoints")

    # The inverse removes the forward's two new units. Canonical unit order
    # is atom index, then hydrogen, then ascending heavy partner index.
    first = (min(a, c), max(a, c))
    second = (max(b, d), H) if H in (b, d) else (min(b, d), max(b, d))
    left, right = sorted((first, second))
    straight = (left[0], right[0])
    removed = ((a, b), (b, a), (c, d), (d, c))
    endpoints = _oriented(*left, *right, int(straight not in removed))
    return np.array((SWITCH, *endpoints), dtype=np.int32)


@njit(cache=True)
def _sampled_switch(bonds, hs, us, draws):
    tb, th = np.empty_like(bonds), np.empty_like(hs)
    for p, q, orient in draws:
        if q >= p:
            q += 1
        if p > q:
            p, q = q, p
        a, b = us[p]
        c, d = us[q]
        if not _distinct(a, b, c, d):
            continue
        a, b, c, d = _oriented(a, b, c, d, orient)
        if _apply(bonds, hs, a, b, c, d, tb, th):
            return np.array((SWITCH, a, b, c, d), dtype=np.int32), tb, th
    return np.empty(0, dtype=np.int32), tb, th


def sample_switch(parent: Graph, rng: np.random.Generator, *, attempts: int = 64) -> tuple[np.ndarray, Graph] | None:
    """Draw a legal switch uniformly by bounded rejection, without forming a menu."""
    attempts = index(attempts)
    if attempts < 1:
        raise ValueError("attempts must be positive")
    us = units(parent.bonds, parent.hs)
    if len(us) < 2:
        return None
    draws = rng.integers(0, [len(us), len(us) - 1, 2], size=(attempts, 3), dtype=np.int32)
    action, bonds, hs = _sampled_switch(parent.bonds, parent.hs, us, draws)
    return (action, Graph(parent.element, hs, bonds)) if len(action) else None


@njit(cache=True)
def _skeleton_candidates(element, hs, bonds, actions, target_skeleton):
    keep = np.zeros(len(actions), dtype=np.bool_)
    current_skeleton = skeleton_hash(element, hs, bonds)
    tb, th = np.empty_like(bonds), np.empty_like(hs)
    for i in range(len(actions)):
        op, a, b, c, d = actions[i]
        if op != SWITCH or not _has_old_units(bonds, hs, a, b, c, d):
            continue
        topology_changed = (
            (b != H and bonds[a, b] == 1)
            or (d != H and bonds[c, d] == 1)
            or bonds[a, c] == 0
            or (b != H and d != H and bonds[b, d] == 0)
        )
        if topology_changed:
            if _apply(bonds, hs, a, b, c, d, tb, th):
                keep[i] = skeleton_hash(element, th, tb) == target_skeleton
        else:
            keep[i] = current_skeleton == target_skeleton
    return np.flatnonzero(keep)


def positive_actions(parent: Graph, target: Graph, target_key: str, *, actions: np.ndarray | None = None) -> np.ndarray:
    """Return one Boolean per action yielding the target's exact metric key.

    The target graph is a skeleton prefilter, independent of its tautomer
    and atom order. Hash matches only nominate candidates for sanitization
    and exact identity checking. Callers must bind the graph and key to
    the same target.
    """
    if not isinstance(target_key, str) or len(target_key) != 14:
        raise ValueError("target_key must be a CASMI metric key")
    actions = switch_actions(parent) if actions is None else np.asarray(actions)
    if actions.ndim != 2 or actions.shape[1] != ACTION_WIDTH or actions.dtype.kind not in "iu":
        raise ValueError(f"expected integer actions with shape (N, {ACTION_WIDTH})")
    positive = np.zeros(len(actions), dtype=bool)
    if len(actions) == 0 or len(parent) != len(target):
        return positive
    target_skeleton = np.uint64(skeleton_hash(target.element, target.hs, target.bonds))
    possible = _skeleton_candidates(parent.element, parent.hs, parent.bonds, actions, target_skeleton)
    drawing_keys: dict[str, str | None] = {}
    for i in possible:
        product = apply_action(parent, actions[i])
        if product is not None and (drawing := to_smiles(product)) is not None:
            if drawing not in drawing_keys:
                drawing_keys[drawing] = metric_key(drawing)
            positive[i] = drawing_keys[drawing] == target_key
    return positive
