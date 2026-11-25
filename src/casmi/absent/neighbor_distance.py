"""Stereo-free structural distances for a truth drawing and a retrieved neighbor."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from operator import index

from rdkit import Chem
from rdkit.Chem import rdFMCS
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi.chem import canonical_drawing

MIN_BRICS_HEAVY_ATOMS = 3


@dataclass(frozen=True, slots=True, eq=False)
class Drawing:
    """Worker-local, read-only graph and features reusable across comparisons."""

    smiles: str
    mol: Chem.Mol
    heavy: int
    elements: Counter[int]
    scaffold: str | None
    brics: frozenset[tuple[str, int]]
    connected: bool
    acyclic: bool


@dataclass(frozen=True, slots=True)
class PairMetrics:
    truth_heavy: int
    candidate_heavy: int
    scaffold_match: bool
    brics_atoms: int
    brics_truth_fraction: float
    mcs_atoms: int
    mcs_bonds: int
    mcs_canceled: bool
    mcs_element_upper: int
    mcs_atoms_upper: int
    mcs_truth_fraction: float
    mcs_truth_fraction_upper: float
    mcs_jaccard: float
    mcs_jaccard_upper: float
    edit_ops: int | None


@lru_cache(maxsize=4096)
def load_drawing(smiles: str) -> Drawing | None:
    """Parse a drawing once per worker and cache its labeled Murcko and BRICS parts."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    mol = Chem.RemoveAllHs(canonical_drawing(mol))
    elements = Counter(atom.GetAtomicNum() for atom in mol.GetAtoms())
    if not elements or 0 in elements:
        return None
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    scaffold_key = Chem.MolToSmiles(scaffold) if scaffold.GetNumAtoms() else None
    broken = Chem.FragmentOnBRICSBonds(mol)
    fragments = Chem.GetMolFrags(broken, asMols=True) if broken.GetNumAtoms() > mol.GetNumAtoms() else ()
    brics = frozenset(
        (Chem.MolToSmiles(fragment), heavy)
        for fragment in fragments
        if (heavy := fragment.GetNumHeavyAtoms()) >= MIN_BRICS_HEAVY_ATOMS
        and any(atom.GetAtomicNum() == 0 for atom in fragment.GetAtoms())
    )
    return Drawing(
        Chem.MolToSmiles(mol), mol, mol.GetNumAtoms(), elements, scaffold_key, brics,
        len(Chem.GetMolFrags(mol)) == 1, mol.GetRingInfo().NumRings() == 0,
    )


def _whole_tree_match(smaller: Drawing, larger: Drawing) -> tuple[int, ...]:
    """A full connected tree match is an exact certificate when both graphs have no rings."""
    if not (smaller.connected and smaller.acyclic and larger.acyclic):
        return ()
    match = larger.mol.GetSubstructMatch(smaller.mol)
    if not match:
        return ()
    for bond in smaller.mol.GetBonds():
        other = larger.mol.GetBondBetweenAtoms(match[bond.GetBeginAtomIdx()], match[bond.GetEndAtomIdx()])
        if other is None or other.GetBondType() != bond.GetBondType():
            return ()
    return match


def _unmatched_components(mol: Chem.Mol, matched: set[int]) -> int:
    pending = set(range(mol.GetNumAtoms())) - matched
    count = 0
    while pending:
        count += 1
        stack = [pending.pop()]
        while stack:
            for neighbor in mol.GetAtomWithIdx(stack.pop()).GetNeighbors():
                i = neighbor.GetIdx()
                if i in pending:
                    pending.remove(i)
                    stack.append(i)
    return count


def _edit_ops(a: Chem.Mol, b: Chem.Mol, ma: tuple[int, ...], mb: tuple[int, ...]) -> int:
    """Count one add/drop per unmatched component and one operation per changed mapped bond.

    This count uses the first embedding of a single strict MCS witness. A relocation
    can require two operations, and charge, isotope, and hydrogen changes are ignored.
    """
    def bonds(mol: Chem.Mol, match: tuple[int, ...]) -> dict[tuple[int, int], Chem.BondType]:
        slots = {atom: pos for pos, atom in enumerate(match)}
        out = {}
        for bond in mol.GetBonds():
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if u in slots and v in slots:
                i, j = slots[u], slots[v]
                out[min(i, j), max(i, j)] = bond.GetBondType()
        return out

    a_bonds, b_bonds = bonds(a, ma), bonds(b, mb)
    bond_ops = sum(a_bonds.get(pair) != b_bonds.get(pair) for pair in a_bonds.keys() | b_bonds.keys())
    return bond_ops + _unmatched_components(a, set(ma)) + _unmatched_components(b, set(mb))


def _mcs(
    truth: Drawing, candidate: Drawing, element_upper: int, timeout: int,
) -> tuple[int, int, bool, int | None]:
    if not element_upper:
        return 0, 0, False, None
    if truth.connected and truth.smiles == candidate.smiles:
        return truth.heavy, truth.mol.GetNumBonds(), False, 0
    smaller, larger = (truth, candidate) if truth.heavy <= candidate.heavy else (candidate, truth)
    match = _whole_tree_match(smaller, larger) if element_upper == smaller.heavy else ()
    if match:
        ops = _edit_ops(smaller.mol, larger.mol, tuple(range(smaller.heavy)), match)
        return smaller.heavy, smaller.mol.GetNumBonds(), False, ops

    params = rdFMCS.MCSParameters()
    params.AtomTyper = rdFMCS.AtomCompare.CompareElements
    params.BondTyper = rdFMCS.BondCompare.CompareOrderExact
    params.AtomCompareParameters.RingMatchesRingOnly = True
    params.AtomCompareParameters.CompleteRingsOnly = True
    params.BondCompareParameters.RingMatchesRingOnly = True
    params.BondCompareParameters.CompleteRingsOnly = True
    params.MaximizeBonds = False
    params.Timeout = timeout
    result = rdFMCS.FindMCS([truth.mol, candidate.mol], params)
    ops = None
    if result.queryMol is not None and result.numAtoms:
        a = truth.mol.GetSubstructMatch(result.queryMol)
        b = candidate.mol.GetSubstructMatch(result.queryMol)
        if len(a) == len(b) == result.numAtoms:
            ops = _edit_ops(truth.mol, candidate.mol, a, b)
    return result.numAtoms, result.numBonds, result.canceled, ops


def compare_drawings(truth: Drawing, candidate: Drawing, timeout: int = 1) -> PairMetrics:
    """Compare heavy graphs by a connected, element- and bond-exact, complete-ring MCS.

    Canceled searches report the witness as a lower bound and element overlap as an
    upper bound. Jaccard uses the heavy-atom counts of both drawings, including salts.
    """
    if isinstance(timeout, bool):
        raise ValueError("timeout must be a positive integer in seconds")
    try:
        timeout = index(timeout)
    except TypeError as exc:
        raise ValueError("timeout must be a positive integer in seconds") from exc
    if timeout <= 0:
        raise ValueError("timeout must be a positive integer in seconds")

    element_upper = sum((truth.elements & candidate.elements).values())
    atoms, bonds, canceled, ops = _mcs(truth, candidate, element_upper, timeout)
    upper = element_upper if canceled else atoms
    total = truth.heavy + candidate.heavy
    brics_atoms = max((heavy for _, heavy in truth.brics & candidate.brics), default=0)
    return PairMetrics(
        truth_heavy=truth.heavy, candidate_heavy=candidate.heavy,
        scaffold_match=bool(truth.scaffold and truth.scaffold == candidate.scaffold),
        brics_atoms=brics_atoms, brics_truth_fraction=brics_atoms / truth.heavy,
        mcs_atoms=atoms, mcs_bonds=bonds, mcs_canceled=canceled, mcs_element_upper=element_upper,
        mcs_atoms_upper=upper, mcs_truth_fraction=atoms / truth.heavy,
        mcs_truth_fraction_upper=upper / truth.heavy, mcs_jaccard=atoms / (total - atoms),
        mcs_jaccard_upper=upper / (total - upper), edit_ops=ops,
    )
