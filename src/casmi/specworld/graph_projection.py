"""Deterministic exact-formula readout from whole-graph logits.

Valid direct predictions take the chemistry certification fast path. Otherwise
a single integer model couples bond orders, atom states, total hydrogen and
predicted net charge, and a connectivity flow. Every atom pair is admissible. A solved
graph must also pass chemical certification before issuance.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite, log
from operator import index
from time import perf_counter
from typing import Literal
from warnings import catch_warnings, filterwarnings

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from casmi.chem import ELEMENTS, metric_key_mol, parse_formula
from casmi.specworld.generator import _ATOMIC, _BONDS, _PERIODIC, _drawing

_I_H = ELEMENTS.index("H")
_INVALID = ("", "", "")
ProjectionStatus = Literal["direct", "projected", "unsupported", "disabled", "timeout", "infeasible", "unrenderable"]


@dataclass(frozen=True)
class GraphProjection:
    drawing: tuple[str, str, str]
    status: ProjectionStatus


@lru_cache(maxsize=4096)
def _inventory(atoms: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(atoms.count(z) for z in _ATOMIC)


@lru_cache(maxsize=256)
def _atom_states(z: int, n: int) -> tuple[tuple[int, int, int], ...]:
    """(charge label, exact hydrogen count, required heavy-atom bond order)."""
    states = []
    for label in range(5):
        isoelectronic = z - (label - 2)
        # The period table can leave some states unrestricted. A finite
        # constructive state must also have a specific supported valence.
        for valence in _PERIODIC.GetValenceList(isoelectronic):
            for hydrogen in range(valence + 1):
                order = valence - hydrogen
                if int(n > 1) <= order <= 3 * (n - 1):
                    states.append((label, hydrogen, order))
    return tuple(states)


@dataclass(frozen=True)
class _EdgeLayout:
    left: np.ndarray
    right: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    values: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


@lru_cache(maxsize=16)
def _edge_layout(n: int) -> _EdgeLayout:
    """Shared edge and flow columns. Atom-state columns depend on elements."""
    left, right = np.triu_indices(n, k=1)
    e = left.size
    occ = np.arange(e)
    val = e
    cap = e + n
    balance = 2 * e + n
    bond = np.arange(3 * e)
    flow = np.arange(3 * e, 5 * e)
    # Flow 2*i travels left to right, flow 2*i+1 travels right to left.
    columns = np.concatenate((bond, bond, bond, bond, flow, flow, flow))
    rows = np.concatenate((
        np.repeat(occ, 3), val + np.repeat(left, 3), val + np.repeat(right, 3),
        cap + np.repeat(occ, 3), cap + np.repeat(occ, 2),
        balance + np.repeat(left, 2), balance + np.repeat(right, 2),
    ))
    values = np.concatenate((
        np.ones(3 * e), np.tile([1, 2, 3], 2 * e), np.full(3 * e, 1 - n),
        np.ones(2 * e), np.tile([1, -1], e), np.tile([-1, 1], e),
    ))
    need = np.full(n, -1.0)
    need[0] = n - 1
    lower = np.concatenate((np.zeros(e + n), np.full(e, -np.inf), need, np.ones(n), [0, 0]))
    upper = np.concatenate((np.ones(e), np.zeros(n + e), need, np.ones(n), [0, 0]))
    return _EdgeLayout(left, right, rows, columns, values, lower, upper)


def _render(atoms, charges, hydrogens, bonds, formula):
    """Certify the integer solution with its assigned explicit hydrogens."""
    return _render_with_validity(atoms, charges, hydrogens, bonds, formula)[0]


def _render_with_validity(atoms, charges, hydrogens, bonds, formula):
    """Return drawing, parse validity and exact formula validity."""
    graph = Chem.RWMol()
    for z, charge, hydrogen in zip(atoms, charges, hydrogens, strict=True):
        atom = Chem.Atom(z)
        atom.SetFormalCharge(int(charge) - 2)
        atom.SetNumExplicitHs(int(hydrogen))
        atom.SetNoImplicit(True)
        graph.AddAtom(atom)
    left, right = np.nonzero(np.triu(bonds, k=1))
    for i, j in zip(left, right, strict=True):
        graph.AddBond(int(i), int(j), _BONDS[bonds[i, j]])
    mol = graph.GetMol()
    if len(Chem.GetMolFrags(mol)) != 1 or Chem.SanitizeMol(mol, catchErrors=True):
        return _INVALID, False, False
    counts = parse_formula(rdMolDescriptors.CalcMolFormula(mol))
    if set(counts).difference(ELEMENTS) or tuple(counts.get(e, 0) for e in ELEMENTS) != formula:
        return _INVALID, True, False
    if any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        return _INVALID, True, True
    smiles = Chem.MolToSmiles(mol, isomericSmiles=False)
    ik14 = Chem.MolToInchiKey(mol)[:14]
    key = metric_key_mol(mol) if ik14 else None
    return ((smiles, ik14, key) if key else _INVALID), True, True


def _project(atoms, formula, charge, hydrogen, logits, charge_total, deadline):
    n = len(atoms)
    h_total = formula[_I_H]
    states = [tuple(s for s in _atom_states(z, n) if s[1] <= h_total) for z in atoms]
    if not all(states):
        return GraphProjection(_INVALID, "infeasible")
    if (sum(min(s[1] for s in options) for options in states) > h_total
            or sum(max(s[1] for s in options) for options in states) < h_total
            or sum(max(s[2] for s in options) for options in states) < 2 * (n - 1)):
        return GraphProjection(_INVALID, "infeasible")

    layout = _edge_layout(n)
    e = layout.left.size
    edge_logits = logits[layout.left, layout.right].astype(np.float64)
    order = edge_logits[:, 1:]
    # The aromatic mass is split between its two Kekule order hypotheses.
    order_score = order[:, :3].copy()
    order_score[:, :2] = np.logaddexp(order_score[:, :2], order[:, 3, None] - log(2))
    edge_score = edge_logits[:, 0, None] + order_score - np.logaddexp.reduce(order, axis=1, keepdims=True)

    per_atom = np.fromiter(map(len, states), dtype=np.intp, count=n)
    owner = np.repeat(np.arange(n), per_atom)
    charge_label, h_count, heavy_order = np.array([s for choices in states for s in choices]).T
    state_score = charge[owner, charge_label].astype(np.float64) + hydrogen[owner, h_count.clip(max=4)]
    atom_column = np.arange(5 * e, 5 * e + owner.size)
    atom_rows = np.concatenate((
        e + owner, 2 * e + 2 * n + owner,
        np.full(owner.size, layout.lower.size - 2), np.full(owner.size, layout.lower.size - 1),
    ))
    coo = coo_array(
        (np.concatenate((layout.values, -heavy_order, np.ones(owner.size), h_count, charge_label - 2)),
         (np.concatenate((layout.rows, atom_rows)), np.concatenate((layout.columns, np.tile(atom_column, 4))))),
        shape=(layout.lower.size, 5 * e + owner.size),
    ).tocsc()
    lower, upper = layout.lower.copy(), layout.upper.copy()
    lower[-2:] = upper[-2:] = (h_total, charge_total)
    bounds_upper = np.concatenate((np.ones(3 * e), np.full(2 * e, n - 1), np.ones(owner.size)))
    integrality = np.concatenate((np.ones(3 * e), np.zeros(2 * e), np.ones(owner.size)))
    cost = -np.concatenate((edge_score.ravel(), np.zeros(2 * e), state_score))
    remaining = deadline - perf_counter()
    if remaining <= 0:
        return GraphProjection(_INVALID, "timeout")
    with catch_warnings():
        # SciPy forwards this option to the underlying HiGHS scheduler.
        filterwarnings("ignore", message=r"Unrecognized options detected:.*threads", category=RuntimeWarning)
        result = milp(cost, integrality=integrality, bounds=Bounds(0, bounds_upper),
                      constraints=LinearConstraint(coo, lower, upper),
                      options={"time_limit": remaining, "threads": 1})
    if result.status != 0 or result.x is None:
        status = "infeasible" if result.status == 2 else "timeout" if result.status == 1 else "unrenderable"
        return GraphProjection(_INVALID, status)

    chosen = result.x[5 * e:] > .5
    if not np.array_equal(owner[chosen], np.arange(n)):
        return GraphProjection(_INVALID, "unrenderable")
    types = result.x[:3 * e].reshape(e, 3) > .5
    if (types.sum(axis=-1) > 1).any():
        return GraphProjection(_INVALID, "unrenderable")
    bond = types @ np.arange(1, 4)
    bonds = np.zeros((n, n), dtype=np.int8)
    bonds[layout.left, layout.right] = bond
    bonds[layout.right, layout.left] = bond
    drawing = _render(atoms, charge_label[chosen], h_count[chosen], bonds, formula)
    return GraphProjection(drawing, "projected" if drawing[2] else "unrenderable")


def project_graph_result(
    atoms: tuple[int, ...], formula: tuple[int, ...], charge_logits: np.ndarray, hydrogen_logits: np.ndarray,
    bond_logits: np.ndarray, *, budget_s: float = .010,
) -> GraphProjection:
    """Issue a chemically certified connected drawing or a measured rejection.

    Bond channel zero is the presence logit. The next four channels rank
    single, double, triple and aromatic types conditional on presence.
    The fallback clock includes model construction and the solver allowance.
    """
    atoms, formula = tuple(map(index, atoms)), tuple(map(index, formula))
    n = len(atoms)
    if charge_logits.shape != (n, 5) or hydrogen_logits.shape != (n, 5) or bond_logits.shape != (n, n, 5):
        raise ValueError("graph projection logits must match the atom slots")
    if not isfinite(budget_s) or budget_s < 0:
        raise ValueError("fallback budget must be finite and nonnegative")
    if (not n or len(formula) != len(ELEMENTS) or min(formula) < 0 or not set(atoms) <= set(_ATOMIC)
            or 1 in atoms or any(f != c for i, (f, c) in enumerate(zip(formula, _inventory(atoms), strict=True))
                                if i != _I_H)):
        return GraphProjection(_INVALID, "unsupported")
    if not all(np.isfinite(x).all() for x in (charge_logits, hydrogen_logits, bond_logits)):
        return GraphProjection(_INVALID, "unrenderable")

    charge = charge_logits.argmax(axis=-1)
    # Prefer a neutral atom when quantized logits give it the same score.
    neutral = charge_logits[:, 2] == charge_logits[np.arange(n), charge]
    charge[neutral] = 2
    bonds = (bond_logits[..., 1:].argmax(axis=-1) + 1) * (bond_logits[..., 0] > 0)
    drawing = _drawing(atoms, charge, hydrogen_logits.argmax(axis=-1), bonds, formula)
    if drawing[2]:
        return GraphProjection(drawing, "direct")
    if budget_s == 0:
        return GraphProjection(_INVALID, "disabled")
    return _project(atoms, formula, charge_logits, hydrogen_logits, bond_logits, int(charge.sum()) - 2 * n,
                    perf_counter() + budget_s)


def project_graph(
    atoms: tuple[int, ...], formula: tuple[int, ...], charge_logits: np.ndarray, hydrogen_logits: np.ndarray,
    bond_logits: np.ndarray, *, budget_s: float = .010,
) -> tuple[str, str, str]:
    return project_graph_result(atoms, formula, charge_logits, hydrogen_logits, bond_logits, budget_s=budget_s).drawing
