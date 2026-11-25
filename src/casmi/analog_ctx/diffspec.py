"""Candidate–donor topology evidence in the drawn graph's native atom order."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdFMCS

from casmi.chem import metric_key
from casmi.generate.delta import bridges, graph_counts, planned, subtract, tailor
from casmi.generate.site_actions import positive_actions, switch_actions
from casmi.generate.switch import Graph, skeleton_hash, to_smiles
from casmi.kernels.gather import segment_pool

Words = tuple[int, int]


class AtomSites(NamedTuple):
    """Disjoint signed int64 bit words for definite core and editable-region atoms."""

    core: Words
    modified: Words


def _words(indices: Iterable[int]) -> Words:
    bits = sum(1 << i for i in indices)
    words = np.array((bits & ((1 << 64) - 1), bits >> 64), dtype=np.uint64).view(np.int64)
    return int(words[0]), int(words[1])


class _Embedding(NamedTuple):
    atoms: tuple[int, ...]
    local_modified: frozenset[int]
    boundary: frozenset[int]


def _embeddings(mol: Chem.Mol, query: Chem.Mol, limit: int) -> dict[tuple[int, ...], list[_Embedding]]:
    matches = mol.GetSubstructMatches(query, uniquify=False, maxMatches=limit + 1)
    if len(matches) > limit:
        return {}
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    common = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in query.GetBonds()]
    charges = tuple(atom.GetFormalCharge() for atom in mol.GetAtoms())
    out: dict[tuple[int, ...], list[_Embedding]] = defaultdict(list)
    for match in matches:
        embedded = set(match)
        mapped_bonds = {frozenset((match[a], match[b])) for a, b in common}
        changed = set(range(mol.GetNumAtoms())) - embedded
        for a, b in bonds:
            if frozenset((a, b)) not in mapped_bonds:
                changed.update((a, b))
        boundary = frozenset(i for i, native in enumerate(match) if native in changed)
        # The emitted SMARTS can omit formal charges used by FindMCS.
        out[tuple(charges[i] for i in match)].append(_Embedding(match, frozenset(changed), boundary))
    return out


def _stable_sites(
    own: dict[tuple[int, ...], list[_Embedding]],
    other: dict[tuple[int, ...], list[_Embedding]],
    shared: set[tuple[int, ...]],
) -> AtomSites:
    cores, modifications = [], []
    for charge in shared:
        possible = frozenset.union(*(m.boundary for m in other[charge]))
        definite = frozenset.intersection(*(m.boundary for m in other[charge]))
        for match in own[charge]:
            cores.append(frozenset(match.atoms) - match.local_modified - {match.atoms[i] for i in possible})
            modifications.append(match.local_modified | {match.atoms[i] for i in definite})
    return AtomSites(_words(frozenset.intersection(*cores)), _words(frozenset.intersection(*modifications)))


def mcs_sites(
    candidate: Chem.Mol, donor: Chem.Mol, *, timeout: int = 1, max_embeddings: int = 64
) -> tuple[AtomSites, AtomSites] | None:
    """Return conservative core/site masks on the exact supplied drawings.

    Use bonded, charge-matched MCS with exact bond orders. Include native bonds
    outside the embedding and project attachment boundaries to the other graph.
    Abstain on unresolved maximum cores, incomplete search, or capped embeddings.
    Atoms with an ambiguous role stay outside both definite masks.
    """
    if timeout < 1 or max_embeddings < 1:
        raise ValueError("a positive MCS timeout and embedding bound are required")
    for mol in (candidate, donor):
        if not 1 <= mol.GetNumAtoms() <= 128 or len(Chem.GetMolFrags(mol)) != 1:
            return None
    params = rdFMCS.MCSParameters()
    params.AtomTyper = rdFMCS.AtomCompare.CompareElements
    params.BondTyper = rdFMCS.BondCompare.CompareOrderExact
    params.AtomCompareParameters.MatchFormalCharge = True
    params.BondCompareParameters.RingMatchesRingOnly = True
    params.BondCompareParameters.CompleteRingsOnly = True
    params.Timeout = timeout
    params.StoreAll = True
    result = rdFMCS.FindMCS([candidate, donor], params)
    queries = result.degenerateSmartsQueryMolDict
    if result.canceled or result.numBonds < 1 or len(queries) != 1:
        return None
    query = next(iter(queries.values()))
    cm, dm = (_embeddings(mol, query, max_embeddings) for mol in (candidate, donor))
    shared = cm.keys() & dm.keys()
    if not shared:
        return None
    return _stable_sites(cm, dm, shared), _stable_sites(dm, cm, shared)


@dataclass(frozen=True, slots=True)
class EditWitness:
    operation: str
    donor_atoms: tuple[int, ...]


def exact_one_edit(
    donor: Graph, candidate: Graph, donor_key: str, candidate_key: str
) -> tuple[EditWitness, ...]:
    """Certify supported tailoring edits and neutral switches against the corrected key.

    The caller supplies guarded analog keys coupled to their exact drawn graphs.
    Sites refer to the original donor. A key witness alone cannot map the
    emitted product's atom order to the native candidate.
    """
    if any(len(key) != 14 for key in (donor_key, candidate_key)):
        raise ValueError("edit witnesses require corrected metric keys")
    if donor_key == candidate_key:
        return ()
    target = graph_counts(candidate)
    delta = subtract(target, graph_counts(donor))
    moves = tuple(planned(delta, 1))
    cuts = tuple(bridges(donor)) if any(m.kind in ("detach", "exchange", "move") for m in moves) else ()
    skeleton = skeleton_hash(candidate.element, candidate.hs, candidate.bonds)
    witnesses = set()
    checked: dict[str, bool] = {}
    for move in moves:
        for product, touched in tailor(donor, cuts, move):
            if (graph_counts(product) != target
                    or skeleton_hash(product.element, product.hs, product.bonds) != skeleton):
                continue
            drawing = to_smiles(product)
            if drawing is not None:
                if drawing not in checked:
                    checked[drawing] = metric_key(drawing) == candidate_key
                if checked[drawing]:
                    witnesses.add(EditWitness(move.name, tuple(sorted(set(touched)))))
    if not any(delta):
        actions = switch_actions(donor)
        for action in actions[positive_actions(donor, candidate, candidate_key, actions=actions)]:
            sites = tuple(sorted({int(atom) for atom in action[1:] if atom >= 0}))
            witnesses.add(EditWitness("switch", sites))
    return tuple(sorted(witnesses, key=lambda witness: (witness.operation, witness.donor_atoms)))


def localized_ions(
    fragments: torch.Tensor,
    responsibility: torch.Tensor,
    ion: torch.Tensor,
    core: torch.Tensor,
    modified: torch.Tensor,
    alignment: torch.Tensor,
    eligible: torch.Tensor,
) -> torch.Tensor:
    """Four differentiable channels per admitted candidate–donor ion.

    `fragments` is (F, 2) signed int64 bit words for sparse alternatives, and
    `ion` maps each alternative to a row of the (I, 2) site words. `alignment`
    is (I, 2) direct and physical shift weights. The output is support and
    conflict for direct, followed by support and conflict for shifted ions.
    Responsibilities are fragment probabilities including the missing mass
    of any unexplained peak. Ambiguous sites/channel assignments abstain.
    """
    rows = core.shape[0]
    if rows == 0:
        return responsibility[:0, None].float().expand(-1, 4)
    positive = alignment > 0
    direct, shifted = positive.unbind(-1)
    use = eligible & (direct ^ shifted) & torch.isfinite(alignment).all(-1)
    slot = ion.clamp(0, rows - 1)
    live = (ion >= 0) & (ion < rows) & use[slot]
    wholly_core = (fragments != 0).any(-1) & ((fragments & ~core[slot]) == 0).all(-1)
    touches_edit = ((fragments & modified[slot]) != 0).any(-1)
    events = torch.stack((wholly_core, touches_edit), -1) & live[:, None]
    evidence = segment_pool(torch.where(events, responsibility[:, None].float(), 0.), ion, rows)
    direct_w, shift_w = torch.where(use[:, None] & positive, alignment, 0.).float().split(1, dim=-1)
    return torch.cat((evidence * direct_w, evidence.flip(-1) * shift_w), dim=-1)
