"""Certify discrete whole-graph predictions and repair them with a bounded valence projection."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from time import perf_counter
from typing import Literal

import numpy as np
from numba import njit

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.specworld.generator import _ATOMIC, _PERIODIC, _drawing
from casmi.specworld.graph_projection import _inventory, _render

_INVALID = ("", "", "")
_HYDROGEN = ELEMENT_INDEX["H"]
_HEAVY_ELEMENTS = frozenset(_ATOMIC) - {1}


def _valence_lookup() -> np.ndarray:
    """The same finite isoelectronic valence states used by the v2 projector."""
    allowed = {
        (z, charge): tuple(sorted(set(v for v in _PERIODIC.GetValenceList(z - charge) if v >= 0)))
        for z in _HEAVY_ELEMENTS for charge in range(-2, 3)
    }
    width = max(map(len, allowed.values()))
    result = np.full((max(_ATOMIC) + 1, 5, width), -1, np.int8)
    for (z, charge), states in allowed.items():
        result[z, charge + 2, :len(states)] = states
    return result


_VALENCE = _valence_lookup()
ReadoutStatus = Literal["direct", "projected", "projection_failed", "unsupported", "disabled"]


@dataclass(frozen=True)
class DiscreteGraphReadout:
    raw: tuple[str, str, str]
    projected: tuple[str, str, str]
    status: ReadoutStatus
    raw_ms: float
    projection_ms: float
    raw_status: Literal["valid", "disconnected", "chemistry_failed", "unsupported"] = "unsupported"
    projection_failure: Literal["", "capacity_or_connectivity", "chemistry_failed"] = ""


@njit(cache=True, nogil=True)
def _root(roots, atom):
    while roots[atom] != atom:
        roots[atom] = roots[roots[atom]]
        atom = roots[atom]
    return atom


@njit(cache=True, nogil=True)
def _raw_graph(scores):
    n = len(scores)
    bonds = np.zeros((n, n), np.int8)
    degree = np.zeros(n, np.int16)
    roots = np.arange(n)
    components = n
    for i in range(n):
        for j in range(i + 1, n):
            order = 0
            for k in range(1, 4):
                if scores[i, j, k] > scores[i, j, order]:
                    order = k
            if order:
                bonds[i, j] = bonds[j, i] = order
                degree[i] += order
                degree[j] += order
                left, right = _root(roots, i), _root(roots, j)
                if left != right:
                    roots[right] = left
                    components -= 1
    return bonds, degree, components == 1


@njit(cache=True, nogil=True)
def _capacities(atoms, charge, degree, hydrogen, lookup, prefer_degree):
    n = len(atoms)
    capacity = np.empty(n, np.int16)
    lower = int(n > 1)
    for i in range(n):
        states = lookup[atoms[i], charge[i]]
        target = max(lower, degree[i]) if prefer_degree else lower
        valence = -1
        best = np.inf
        for state in states:
            if state >= lower and abs(state - target) < best:
                valence, best = state, abs(state - target)
        if valence < 0:
            return capacity[:0], -1
        capacity[i] = valence

    total = int(capacity.sum())
    minimum = hydrogen + 2 * (n - 1)
    while total < minimum or (total - hydrogen) % 2:
        # Select an allowed upgrade that favours the network's weighted degrees.
        # If only parity is missing, a parity-preserving upgrade cannot help.
        needs_parity = total >= minimum
        chosen, new, best_delta = -1, 0, 0
        cost = np.inf
        for i in range(n):
            old = capacity[i]
            for v in lookup[atoms[i], charge[i]]:
                delta = v - old
                if delta <= 0 or (needs_parity and delta % 2 == 0):
                    continue
                candidate = (abs(v - degree[i]) - abs(old - degree[i])) / delta
                if candidate < cost or (candidate == cost and delta < best_delta):
                    cost, chosen, new, best_delta = candidate, i, v, delta
        if chosen < 0:
            return capacity[:0], -1
        total += new - capacity[chosen]
        capacity[chosen] = new

    budget = (total - hydrogen) // 2
    if np.minimum(capacity, 3 * (n - 1)).sum() < 2 * budget:
        return capacity[:0], -1
    return capacity, budget


@njit(cache=True, nogil=True)
def _spanning_tree(scores, capacity, prefer_single):
    n = len(scores)
    count = n * (n - 1) // 2
    left, right = np.empty(count, np.int32), np.empty(count, np.int32)
    weights = np.empty(count, np.float32)
    pos = 0
    for i in range(n):
        for j in range(i + 1, n):
            zero, single, double, triple = scores[i, j]
            support = single
            if not prefer_single:
                maximum = max(single, double, triple)
                support = maximum + np.log(
                    np.exp(single - maximum) + np.exp(double - maximum) + np.exp(triple - maximum)
                )
            left[pos], right[pos], weights[pos] = i, j, zero - support
            pos += 1

    bonds = np.zeros((n, n), np.int8)
    spare = capacity.copy()
    component_spare = capacity.copy()
    roots = np.arange(n)
    components = n
    for k in np.argsort(weights, kind="mergesort"):
        i, j = left[k], right[k]
        if spare[i] == 0 or spare[j] == 0:
            continue
        u, v = _root(roots, i), _root(roots, j)
        if u == v:
            continue
        # Keep a free endpoint on every component until the last merge.
        remaining = int(component_spare[u]) + component_spare[v] - 2
        if remaining == 0 and components > 2:
            continue
        roots[v] = u
        component_spare[u] = remaining
        spare[i] -= 1
        spare[j] -= 1
        bonds[i, j] = bonds[j, i] = 1
        components -= 1
        if components == 1:
            break
    return bonds, spare, components == 1


@njit(cache=True, nogil=True)
def _reroute(scores, bonds, spare):
    """Add one order unit when direct additions have exhausted the eligible pairs."""
    n = len(spare)
    u, v = -1, -1
    for i in range(n):
        if spare[i] >= 2:
            u = v = i
            break
        if spare[i]:
            if u < 0:
                u = i
            else:
                v = i
    if v < 0:
        return False

    best, left, right = -np.inf, -1, -1
    for i in range(n):
        if i in (u, v) or bonds[u, i] == 3:
            continue
        for j in range(n):
            if j in (u, v) or bonds[i, j] == 0 or bonds[v, j] == 3:
                continue
            a, b, old = bonds[u, i], bonds[v, j], bonds[i, j]
            gain = (
                scores[u, i, a + 1] - scores[u, i, a]
                + scores[v, j, b + 1] - scores[v, j, b]
                + scores[i, j, old - 1] - scores[i, j, old]
            )
            if gain > best:
                best, left, right = gain, i, j
    if left < 0:
        return False

    # Replace one occupied order by a path through the spare endpoints.
    # Distinct spare endpoints already share an order-three bond because
    # all direct additions are exhausted.
    bonds[left, right] -= 1
    bonds[right, left] -= 1
    bonds[u, left] += 1
    bonds[left, u] += 1
    bonds[v, right] += 1
    bonds[right, v] += 1
    spare[u] -= 1
    spare[v] -= 1
    return True


@njit(cache=True, nogil=True)
def _fill_orders(scores, bonds, spare, extra):
    n = len(spare)
    # The loop consumes at least one of the remaining formula order units
    # or fails. It never queries the neural network again.
    while extra:
        best, left, right, add = -np.inf, -1, -1, 0
        for i in range(n):
            if spare[i] == 0:
                continue
            for j in range(i + 1, n):
                old = bonds[i, j]
                available = min(3 - old, spare[i], spare[j], extra)
                for delta in range(1, available + 1):
                    gain = (scores[i, j, old + delta] - scores[i, j, old]) / delta
                    if gain > best:
                        best, left, right, add = gain, i, j, delta
        if left < 0:
            if not _reroute(scores, bonds, spare):
                return False
            extra -= 1
        else:
            bonds[left, right] += add
            bonds[right, left] += add
            spare[left] -= add
            spare[right] -= add
            extra -= add
    return True


@njit(cache=True, nogil=True)
def _candidate(scores, atoms, charge, degree, hydrogen, lookup, alternate):
    capacity, budget = _capacities(atoms, charge, degree, hydrogen, lookup, alternate)
    if budget < 0:
        return None
    bonds, hydrogen_slots, connected = _spanning_tree(scores, capacity, alternate)
    if not connected or not _fill_orders(scores, bonds, hydrogen_slots, budget - (len(atoms) - 1)):
        return None
    return bonds, hydrogen_slots


def discrete_graph_readout(
    atoms: tuple[int, ...],
    formula: tuple[int, ...],
    charge_logits: np.ndarray,
    bond_logits: np.ndarray,
    *,
    project: bool = True,
) -> DiscreteGraphReadout:
    """Return certified (SMILES, IK14, metric key) from raw and projected draws.

    Bond logits encode categorical orders 0–3 over all pairs. Charge logits
    encode formal charge + 2. The upper triangle supplies both directions of
    each bond. Projection preserves the predicted per-atom charges and can
    abstain when its bounded search cannot construct a certifiable drawing.
    """
    started = perf_counter()
    atoms, formula = tuple(map(index, atoms)), tuple(map(index, formula))
    n = len(atoms)
    if charge_logits.shape != (n, 5) or bond_logits.shape != (n, n, 4):
        raise ValueError("discrete graph logits must match the atom slots")
    scores = np.ascontiguousarray(bond_logits, dtype=np.float32)
    if (not n or len(formula) != len(ELEMENTS) or min(formula) < 0 or not _HEAVY_ELEMENTS.issuperset(atoms)
            or any(f != c for i, (f, c) in enumerate(zip(formula, _inventory(atoms), strict=True)) if i != _HYDROGEN)
            or not np.isfinite(charge_logits).all() or not np.isfinite(scores).all()):
        return DiscreteGraphReadout(_INVALID, _INVALID, "unsupported", (perf_counter() - started) * 1000, 0.)

    charge = charge_logits.argmax(axis=-1)
    tied_with_neutral = charge_logits[np.arange(n), charge] == charge_logits[:, 2]
    charge[tied_with_neutral] = 2
    bonds, degree, connected = _raw_graph(scores)
    raw = _drawing(atoms, charge, np.zeros(n, np.int8), bonds, formula) if connected else _INVALID
    began = perf_counter()
    raw_ms = (began - started) * 1000
    if raw[2]:
        return DiscreteGraphReadout(raw, raw, "direct", raw_ms, 0., "valid")
    raw_status = "chemistry_failed" if connected else "disconnected"
    if not project:
        return DiscreteGraphReadout(raw, _INVALID, "disabled", raw_ms, 0., raw_status)

    elements = np.asarray(atoms, np.int16)
    failure = "capacity_or_connectivity"
    for alternate in (False, True):
        candidate = _candidate(scores, elements, charge, degree, formula[_HYDROGEN], _VALENCE, alternate)
        if candidate is not None:
            bonds, hydrogens = candidate
            drawing = _render(atoms, charge, hydrogens, bonds, formula)
            if drawing[2]:
                return DiscreteGraphReadout(raw, drawing, "projected", raw_ms, (perf_counter() - began) * 1000,
                                            raw_status)
            failure = "chemistry_failed"
    return DiscreteGraphReadout(raw, _INVALID, "projection_failed", raw_ms, (perf_counter() - began) * 1000,
                                raw_status, failure)
