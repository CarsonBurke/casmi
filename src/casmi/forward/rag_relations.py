"""How a candidate relates to its assigned reference, and how much of its query spectrum each reference
channel of `casmi.forward.rag` can reach.

`RefCollator` transfers reference peaks on two channels: at the target fragment's own formula u ("same")
and at u - delta, delta the whole molecules' formula difference ("shifted"). That is exact for a single
modification site: a fragment either holds it or not. It misses fragments that hold some but not all of
several sites, and for same-formula pairs (delta = 0, e.g. regioisomers, where the moved group's old and
new sites are two sites) the shifted channel is empty, so a fragment holding one site never meets its
reference counterpart. A per-fragment ("local") shift reaches those: with the two molecules aligned atom by
atom (`atom_mapping`), a fragment's counterpart is the image of its mapped atoms plus some of the
reference's unmapped atoms.

`relation` classifies a (candidate, reference) pair into the strata the report breaks results out by;
`coverage` measures, on the query's own peaks, the intensity each channel reaches (same, shifted, then
local), so the local channel's headroom is known before a model is built around it.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from casmi.chem import ELEMENTS
from casmi.forward.data import I_H, I_O, ITEMS, BatchShape, Collator
from casmi.forward.rag import Assignment, ReferenceContext
from casmi.forward.reference import MAPPED_RADIUS, formula_keys, molecule_formula, molecule_hashes
from casmi.molstore import MolStore
from casmi.spectra import SpectrumStore

H = ELEMENTS.index("H")
MAX_SUBSET_SITES = 4  # reference site components whose unions are enumerated exhaustively
RELATIONS = ("no reference", "same formula, fully mapped", "same formula", "one-site delta", "multi-site delta")


def site_components(store: MolStore, i: int, atoms: np.ndarray) -> list[np.ndarray]:
    """Site groups (atom index arrays) of the flagged atoms of molecule i: flagged atoms at most two bonds
    apart share a site (one edit can change both neighbours of an unchanged atom)."""
    bonds = np.asarray(store.bond_arrays(i)[0], np.int64)
    n = len(atoms)
    adj = np.eye(n, dtype=np.int64)
    adj[bonds[:, 0], bonds[:, 1]] = adj[bonds[:, 1], bonds[:, 0]] = 1
    near = (adj @ adj) > 0
    idx = np.flatnonzero(atoms)
    label = -np.ones(n, np.int64)
    for a in idx:
        if label[a] >= 0:
            continue
        label[a], stack = a, [a]
        while stack:
            b = stack.pop()
            for c in idx[near[b, idx] & (label[idx] < 0)]:
                label[c] = a
                stack.append(c)
    return [idx[label[idx] == r] for r in np.unique(label[idx])]


def _neighbours(store: MolStore, i: int) -> list[list[tuple[int, int]]]:
    bonds, bfeat = store.bond_arrays(i)
    out: list[list[tuple[int, int]]] = [[] for _ in range(len(store.atoms(i)))]
    for (a, b), t in zip(np.asarray(bonds, np.int64), np.asarray(bfeat[:, 0], np.int64), strict=True):
        out[a].append((b, t))
        out[b].append((a, t))
    return out


def atom_mapping(store: MolStore, i: int, ref_store: MolStore, m: int, target_hash: np.ndarray,
                 ref_hash: np.ndarray) -> np.ndarray:
    """(n_target,) reference atom of each target atom, -1 unmapped: a greedy structural alignment. Atoms whose
    environment (radius 2 or wider) is unique in each molecule seed it; it then grows one pair at a time along
    bonds, always taking the pair (unmapped target neighbour of a mapped atom, unmapped reference neighbour
    of its image, same element and bond type) whose environments agree to the widest radius, then with the
    most bonds to already mapped pairs. Mapped atoms may differ in hydrogens (a substitution's site)."""
    t_el, r_el = np.asarray(store.atoms(i))[:, 0], np.asarray(ref_store.atoms(m))[:, 0]
    t_nb, r_nb = _neighbours(store, i), _neighbours(ref_store, m)
    fwd = np.full(len(t_el), -1, np.int64)
    used = np.zeros(len(r_el), bool)
    r_adj = [{b for b, _ in nb} for nb in r_nb]

    def agreement(a: int, b: int) -> int:
        eq = target_hash[a] == ref_hash[b]
        return int(np.argmin(eq)) if not eq.all() else len(eq)

    for radius in range(target_hash.shape[1] - 1, MAPPED_RADIUS - 1, -1):
        tv, tc = np.unique(target_hash[:, radius], return_counts=True)
        rv, rc = np.unique(ref_hash[:, radius], return_counts=True)
        for h in np.intersect1d(tv[tc == 1], rv[rc == 1]):
            a = int(np.flatnonzero(target_hash[:, radius] == h)[0])
            b = int(np.flatnonzero(ref_hash[:, radius] == h)[0])
            if fwd[a] < 0 and not used[b]:
                fwd[a], used[b] = b, True
    while True:
        best = None
        for a in np.flatnonzero(fwd >= 0):
            for a2, bt in t_nb[a]:
                if fwd[a2] >= 0:
                    continue
                for b2, bt2 in r_nb[fwd[a]]:
                    if used[b2] or bt2 != bt or r_el[b2] != t_el[a2]:
                        continue
                    bonded = sum(fwd[n] >= 0 and fwd[n] in r_adj[b2] for n, _ in t_nb[a2])
                    key = (agreement(a2, b2), bonded, -a2, -b2)
                    if best is None or key > best:
                        best = key
        if best is None:
            return fwd
        fwd[-best[2]], used[-best[3]] = -best[3], True


def atom_formulas(store: MolStore, i: int) -> np.ndarray:
    """(n_atoms, n_elements) int64: each heavy atom and its hydrogens."""
    feat = np.asarray(store.atoms(i))
    out = np.zeros((len(feat), len(ELEMENTS)), np.int64)
    out[np.arange(len(feat)), feat[:, 0].astype(np.int64)] = 1
    out[:, H] += feat[:, 2]
    return out


@dataclass(frozen=True)
class Sites:
    """A (target, reference) pair aligned atom by atom (`atom_mapping`): the formula difference, each target
    atom's formula minus its reference atom's (its whole formula when unmapped), the changed-atom site groups
    on both sides, and the reference's unmapped-atom groups a target fragment's counterpart may hold."""

    delta: np.ndarray             # target formula - reference formula
    atom_delta: np.ndarray        # (n_target, n_elements)
    target_sites: list[np.ndarray]
    reference_sites: list[np.ndarray]
    reference_unmapped: list[np.ndarray]

    @property
    def relation(self) -> str:
        n = max(len(self.target_sites), len(self.reference_sites))
        if not self.delta.any():
            return "same formula" if n else "same formula, fully mapped"
        return "one-site delta" if n <= 1 else "multi-site delta"


def sites(store: MolStore, i: int, ctx: ReferenceContext, m: int) -> Sites:
    ref_hash, _, _, ref_formula = ctx.reference(m)
    fwd = atom_mapping(store, i, ctx.ref_store, m, molecule_hashes(store, i), ref_hash)
    t_af, r_af = atom_formulas(store, i), atom_formulas(ctx.ref_store, m)
    mapped = fwd >= 0
    atom_delta = t_af.copy()
    atom_delta[mapped] -= r_af[fwd[mapped]]
    r_unmapped = np.ones(len(r_af), bool)
    r_unmapped[fwd[mapped]] = False
    r_changed = r_unmapped.copy()
    r_changed[fwd[mapped]] = atom_delta[mapped].any(1)
    return Sites(molecule_formula(store, i).astype(np.int64) - ref_formula.astype(np.int64), atom_delta,
                 site_components(store, i, atom_delta.any(1)), site_components(ctx.ref_store, m, r_changed),
                 site_components(ctx.ref_store, m, r_unmapped))


def _site_unions(ref_store: MolStore, m: int, components: list[np.ndarray]) -> np.ndarray:
    """(S, n_elements) formulas of unions of reference atom groups: every subset when there are at most
    `MAX_SUBSET_SITES`, else none, each single one and all."""
    af = atom_formulas(ref_store, m)
    comp = [af[c].sum(0) for c in components]
    if len(comp) <= MAX_SUBSET_SITES:
        subsets = [s for k in range(len(comp) + 1) for s in itertools.combinations(range(len(comp)), k)]
    else:
        subsets = [(), *((j,) for j in range(len(comp))), tuple(range(len(comp)))]
    return np.array([sum((comp[j] for j in s), np.zeros(len(ELEMENTS), np.int64)) for s in subsets], np.int64)


def local_shift_keys(store: MolStore, i: int, ctx: ReferenceContext, m: int, s: Sites) -> tuple[np.ndarray, np.ndarray]:
    """Per target fragment, the formula keys its reference counterpart may have: the image of its mapped atoms
    (its formula minus its atoms' `atom_delta`) plus any union of the reference's unmapped groups. Returns
    (formula row per fragment, (F, S) uint64 keys)."""
    lo, hi, _, _, frag_formula = store.fragments(i)
    lo, hi = np.asarray(lo, np.uint64), np.asarray(hi, np.uint64)
    bits = np.arange(len(s.atom_delta))
    word = np.where(bits[None, :] < 64, lo[:, None], hi[:, None])
    inside = ((word >> (bits % 64).astype(np.uint64)[None, :]) & np.uint64(1)).astype(np.int64)
    fv = np.asarray(store.formula_table(i)[0])
    frag_formula = np.asarray(frag_formula, np.int64)
    with np.errstate(over="ignore"):
        base = formula_keys(fv)[frag_formula] - formula_keys(inside @ s.atom_delta)
        keys = base[:, None] + formula_keys(_site_unions(ctx.ref_store, m, s.reference_unmapped))[None, :]
    return frag_formula, keys


CHANNELS = ("same", "shifted", "local", "none")


class Coverage:
    """Per process: annotates a query spectrum against a candidate's formula table (the trainer's matching)
    and attributes each matched peak's weight to the first reference channel that reaches one of its
    formulas."""

    def __init__(self, spectra: SpectrumStore, max_peaks: int, power: float):
        self.spectra = spectra
        shape = BatchShape(*([1] * len(BatchShape.__dataclass_fields__)))
        self.collator = Collator(spectra, shape, max_peaks=max_peaks, intensity_power=power, pair_codes=False)
        self.power = power

    def __call__(self, store: MolStore, i: int, ctx: ReferenceContext, a: Assignment, specs: list[int],
                 s: Sites) -> dict[str, float]:
        """Mean over the query spectra of the share of matched peak weight per channel, and the matched share
        of all peak weight; channels use the reference spectra `a` assigns each query spectrum."""
        fv, fm = store.formula_table(i)
        fm = np.asarray(fm, np.float64)
        order = np.argsort(fm, kind="stable")
        t_keys = formula_keys(np.asarray(fv))
        with np.errstate(over="ignore"):
            shifted = t_keys - formula_keys(s.delta[None])[0]
        frag_row, local = local_shift_keys(store, i, ctx, a.mol, s)
        ref_keys = formula_keys(np.asarray(ctx.ref_store.formula_table(a.mol)[0]))
        pool = ctx.pool
        out = dict.fromkeys((*CHANNELS, "matched"), 0.0)
        used = 0
        for spec, refs in zip(specs, a.spectra, strict=True):
            if not len(refs):
                continue
            ann = np.concatenate([pool.ann_formula[pool.ann_off[p]:pool.ann_off[p + 1]] for p in refs])
            present = np.unique(ref_keys[ann])
            hit = np.zeros((len(t_keys), 3), bool)
            hit[:, 0] = np.isin(t_keys, present)
            hit[:, 1] = s.delta.any() & np.isin(shifted, present)
            np.logical_or.at(hit[:, 2], frag_row, np.isin(local, present).any(1))
            _, _, it, pk, flat, _ = self.collator.match(int(spec), fm, np.asarray(fv)[:, I_H].astype(np.int64),
                                                        np.asarray(fv)[:, I_O].astype(np.int64), order)
            w = it.astype(np.float64) ** self.power
            w = w / w.sum()
            # Per peak, the first channel any of its matched formulas reaches (3: matched, no channel).
            row = flat // ITEMS
            first = np.where(hit[row].any(1), hit[row].argmax(1), 3)
            best = np.full(len(w), 4)
            np.minimum.at(best, pk, first)
            matched = best < 4
            total = w[matched].sum()
            if total <= 0:
                continue
            for c, name in enumerate(CHANNELS):
                out[name] += w[best == c].sum() / total
            out["matched"] += total
            used += 1
        return {k: v / used for k, v in out.items()} if used else {k: float("nan") for k in out}

