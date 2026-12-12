from __future__ import annotations

from collections.abc import Iterator

from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.models.generate.edits import EDITS, _terminal_group_atoms, apply_edit

MAX_GROUP = 64
RING_REACH = 3
HOSTS = frozenset({"C", "N", "O", "S"})
ROOTS = frozenset({"C", "N", "O", "S", "P", "F", "Cl", "Br", "I"})
NEUTRAL_EDITS = tuple(e for e in EDITS if not e.delta_counts)
OPS = ("move:any", "rewire:ring", "shift:CC", "move:oxo", *(e.name for e in NEUTRAL_EDITS))


def _takes_bond(atom: Chem.Atom) -> bool:
    return atom.GetSymbol() in HOSTS and atom.GetFormalCharge() == 0 and atom.GetTotalNumHs() > 0


def _gives_bond(atom: Chem.Atom) -> bool:
    if atom.GetFormalCharge() != 0 or atom.GetSymbol() not in HOSTS:
        return False
    return atom.GetSymbol() != "S" or atom.GetExplicitValence() == 2


def _joinable(x: Chem.Atom, y: Chem.Atom) -> bool:
    return x.GetSymbol() == "C" or y.GetSymbol() == "C"


def _product(rw: Chem.RWMol, changed: tuple[int, ...], formula: str) -> str | None:
    for i in changed:
        atom = rw.GetAtomWithIdx(i)
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        atom.SetNoImplicit(False)
        for bond in atom.GetBonds():
            bond.SetStereo(Chem.BondStereo.STEREONONE)
            bond.SetBondDir(Chem.BondDir.NONE)
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
    except (Chem.rdchem.MolSanitizeException, ValueError, RuntimeError):
        return None
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    if CalcMolFormula(m) != formula:
        return None
    return Chem.MolToSmiles(m)


def _rewired(mol: Chem.Mol, a: int, b: int, c: int, formula: str) -> str | None:
    rw = Chem.RWMol(mol)
    rw.RemoveBond(a, b)
    rw.AddBond(a, c, Chem.BondType.SINGLE)
    host = rw.GetAtomWithIdx(c)
    if host.GetNumExplicitHs() > 0:
        host.SetNumExplicitHs(host.GetNumExplicitHs() - 1)
    left = rw.GetAtomWithIdx(b)
    if left.GetIsAromatic() and left.GetSymbol() != "C":
        left.SetNumExplicitHs(left.GetNumExplicitHs() + 1)
    return _product(rw, (a, b, c), formula)


def _bond_ends(bond: Chem.Bond) -> tuple[tuple[int, int], tuple[int, int]]:
    i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
    return (i, j), (j, i)


def move_any(mol: Chem.Mol, formula: str) -> Iterator[tuple[str, int]]:
    atoms = list(mol.GetAtoms())
    heavy = {i: a.GetAtomicNum() > 1 for i, a in enumerate(atoms)}
    component = {i: frag for frag in Chem.GetMolFrags(mol) for i in frag}
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        for a, b in _bond_ends(bond):
            root = atoms[a]
            if not _gives_bond(atoms[b]) or root.GetSymbol() not in ROOTS or root.GetFormalCharge() != 0:
                continue
            group = _terminal_group_atoms(mol, a, b)
            if group is None:
                continue
            size = sum(heavy[i] for i in group)
            span = min(size, sum(heavy[i] for i in component[a]) - size)
            if span > MAX_GROUP:
                continue
            inside = set(group)
            for c in atoms:
                ci = c.GetIdx()
                if ci == b or ci in inside or not _takes_bond(c) or not _joinable(atoms[a], c):
                    continue
                s = _rewired(mol, a, b, ci, formula)
                if s is not None:
                    yield s, span


def rewire_ring(mol: Chem.Mol, formula: str) -> Iterator[tuple[str, int]]:
    atoms = list(mol.GetAtoms())
    dist = Chem.GetDistanceMatrix(mol)
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or not bond.IsInRing():
            continue
        for a, b in _bond_ends(bond):
            if not _gives_bond(atoms[b]):
                continue
            for c in atoms:
                ci = c.GetIdx()
                d = int(dist[b, ci])
                if (ci in (a, b) or not 0 < d <= RING_REACH or mol.GetBondBetweenAtoms(a, ci) is not None
                        or not _takes_bond(c) or not _joinable(atoms[a], c)):
                    continue
                s = _rewired(mol, a, b, ci, formula)
                if s is not None:
                    yield s, d


def shift_cc(mol: Chem.Mol, formula: str) -> Iterator[str]:
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE or bond.GetIsAromatic():
            continue
        for a, b in _bond_ends(bond):
            if mol.GetAtomWithIdx(a).GetSymbol() != "C" or mol.GetAtomWithIdx(b).GetSymbol() != "C":
                continue
            for nb in mol.GetAtomWithIdx(b).GetBonds():
                c = nb.GetOtherAtomIdx(b)
                atom_c = mol.GetAtomWithIdx(c)
                if (c == a or nb.GetBondType() != Chem.BondType.SINGLE or nb.GetIsAromatic() or atom_c.GetSymbol() != "C"
                        or atom_c.GetIsAromatic() or atom_c.GetFormalCharge() != 0 or atom_c.GetTotalNumHs() == 0):
                    continue
                rw = Chem.RWMol(mol)
                rw.GetBondBetweenAtoms(a, b).SetBondType(Chem.BondType.SINGLE)
                rw.GetBondBetweenAtoms(b, c).SetBondType(Chem.BondType.DOUBLE)
                for i in (a, c):
                    rw.GetAtomWithIdx(i).SetNumExplicitHs(0)
                s = _product(rw, (a, b, c), formula)
                if s is not None:
                    yield s


def move_oxo(mol: Chem.Mol, formula: str) -> Iterator[str]:
    hosts = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C" and not a.GetIsAromatic()
             and a.GetFormalCharge() == 0 and a.GetTotalNumHs() >= 2]
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        for x, o in _bond_ends(bond):
            ax, ao = mol.GetAtomWithIdx(x), mol.GetAtomWithIdx(o)
            if (ax.GetSymbol() != "C" or ao.GetSymbol() != "O" or ao.GetDegree() != 1 or ao.GetFormalCharge() != 0
                    or any(n.GetSymbol() != "C" for n in ax.GetNeighbors() if n.GetIdx() != o)):
                continue
            for y in hosts:
                if y == x:
                    continue
                rw = Chem.RWMol(mol)
                rw.RemoveBond(x, o)
                rw.AddBond(y, o, Chem.BondType.DOUBLE)
                rw.GetAtomWithIdx(y).SetNumExplicitHs(0)
                s = _product(rw, (x, y, o), formula)
                if s is not None:
                    yield s


def isomers(smiles: str) -> list[tuple[str, str, int]]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    formula = CalcMolFormula(mol)
    routes: list[tuple[str, str, int]] = [
        *((s, "move:any", n) for s, n in move_any(mol, formula)),
        *((s, "rewire:ring", d) for s, d in rewire_ring(mol, formula)),
        *((s, "shift:CC", 0) for s in shift_cc(mol, formula)),
        *((s, "move:oxo", 0) for s in move_oxo(mol, formula)),
        *((s, e.name, 0) for e in NEUTRAL_EDITS for s in apply_edit(smiles, e) if _formula(s) == formula),
    ]
    seed = Chem.MolToSmiles(mol)
    out: dict[tuple[str, str], int] = {}
    for s, op, span in routes:
        if s != seed and span < out.get((s, op), span + 1):
            out[(s, op)] = span
    rank = {op: i for i, op in enumerate(OPS)}
    return sorted(((s, op, span) for (s, op), span in out.items()), key=lambda r: (r[0], r[2], rank[r[1]]))


def _formula(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else CalcMolFormula(mol)
