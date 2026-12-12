from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from rdkit import Chem

from casmi.core.chem import _TAUTOMER, hill, parse_formula

HYDROGEN = "[H]*"


def standardise(smiles: str) -> tuple[str, str] | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    try:
        mol = _TAUTOMER.Canonicalize(mol)
        key = Chem.MolToInchiKey(mol)[:14]
    except (ValueError, RuntimeError):
        return None
    out = Chem.MolToSmiles(mol)
    return (out, key) if key and "." not in out else None


def sites(mol: Chem.Mol) -> tuple[list[int], list[int]]:
    bonds = [b.GetIdx() for b in mol.GetBonds()
             if b.GetBondType() == Chem.BondType.SINGLE and not b.IsInRing()
             and b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1]
    return bonds, [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1 and a.GetTotalNumHs() > 0]


@dataclass(frozen=True)
class Cut:
    core: str
    subs: tuple[str, ...]
    n_core: int
    n_subs: tuple[int, ...]
    core_formula: str
    sub_formulas: tuple[str, ...]


def _formula(mol: Chem.Mol, atoms: Sequence[int], hydrogens: bool = True) -> str:
    counts = Counter()
    for i in atoms:
        atom = mol.GetAtomWithIdx(i)
        if atom.GetAtomicNum():
            counts[atom.GetSymbol()] += 1
            counts["H"] += atom.GetTotalNumHs() if hydrogens else 0
    return hill(counts)


def _marked(mol: Chem.Mol, bonds: Sequence[int], hydrogens: Sequence[int]) -> tuple[Chem.Mol, dict[int, int]]:
    rw = Chem.RWMol(mol)
    number = {}
    for n, a in enumerate(hydrogens):
        atom = rw.GetAtomWithIdx(a)
        if atom.GetNumExplicitHs():
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() - 1)
        number[rw.AddAtom(Chem.Atom(0))] = n
        rw.AddBond(a, rw.GetNumAtoms() - 1, Chem.BondType.SINGLE)
    first = rw.GetNumAtoms()
    parts = Chem.FragmentOnBonds(rw, list(bonds), dummyLabels=[(0, 0)] * len(bonds)) if bonds else rw.GetMol()
    for n in range(len(bonds)):
        number[first + 2 * n] = number[first + 2 * n + 1] = len(hydrogens) + n
    parts.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(parts)
    return parts, number


def cut(mol: Chem.Mol, bonds: Sequence[int] = (), hydrogens: Sequence[int] = ()) -> list[Cut]:
    return [c for c, _ in cut_pieces(mol, bonds, hydrogens)]


def cut_pieces(mol: Chem.Mol, bonds: Sequence[int] = (), hydrogens: Sequence[int] = ()) -> list[tuple[Cut, tuple[int, ...]]]:
    parts, number = _marked(mol, bonds, hydrogens)
    frags = Chem.GetMolFrags(parts)
    pieces = []
    for atoms in frags:
        smiles = Chem.MolFragmentToSmiles(parts, atomsToUse=list(atoms))
        marks = [number[i] for i in parts.GetPropsAsDict(True, True)["_smilesAtomOutputOrder"] if i in number]
        pieces.append((smiles, len(atoms) - len(marks), _formula(parts, atoms), marks))
    n_cuts = len(bonds) + len(hydrogens)
    out = []
    for k, (smiles, n, formula, marks) in enumerate(pieces):
        if sorted(marks) != list(range(n_cuts)):
            continue
        subs = [(HYDROGEN, 0, "H") if m < len(hydrogens) else
                next((p[:3] for j, p in enumerate(pieces) if j != k and p[3] == [m]), None) for m in marks]
        if None not in subs:
            names, sizes, formulas = zip(*subs, strict=True)
            out.append((Cut(smiles, names, n, sizes, formula, formulas), tuple(a for a in frags[k] if a < mol.GetNumAtoms())))
    return out


def marked_core(mol: Chem.Mol, bonds: Sequence[int], hydrogens: Sequence[int], atom: int) -> str:
    parts, _ = _marked(mol, bonds, hydrogens)
    return Chem.MolFragmentToSmiles(parts, atomsToUse=next(list(f) for f in Chem.GetMolFrags(parts) if atom in f))


def couple(core: str, subs: Sequence[str]) -> str | None:
    mol = Chem.MolFromSmiles(core)
    if mol is None:
        return None
    marks = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(marks) != len(subs):
        return None
    parts = [mol]
    for n, (mark, sub) in enumerate(zip(marks, subs, strict=True), 1):
        if sub == HYDROGEN:
            mark.SetAtomicNum(1)
            continue
        part = Chem.MolFromSmiles(sub)
        ends = [a for a in part.GetAtoms() if a.GetAtomicNum() == 0] if part is not None else []
        if len(ends) != 1:
            return None
        mark.SetAtomMapNum(n)
        ends[0].SetAtomMapNum(n)
        parts.append(part)
    for part in parts[1:]:
        mol = Chem.CombineMols(mol, part)
    try:
        out = Chem.RemoveHs(Chem.molzip(mol))
        Chem.SanitizeMol(out)
    except Exception:
        return None
    return Chem.MolToSmiles(out)


def single_cuts(mol: Chem.Mol) -> list[Cut]:
    bonds, hydrogens = sites(mol)
    cuts = [c for b in bonds for c in cut(mol, bonds=(b,))] + [c for a in hydrogens for c in cut(mol, hydrogens=(a,))]
    return list(dict.fromkeys(cuts))


@lru_cache(maxsize=1 << 16)
def complement(formula: str, part: str) -> str | None:
    left = Counter(parse_formula(formula))
    left.subtract(parse_formula(part))
    return None if min(left.values()) < 0 else hill(left)


def emitted(cuts: Sequence[tuple[int, int, int, str]], vocab: dict[str, list[tuple[int, int, int]]],
            formula: str) -> dict[tuple[int, int], int]:
    out = {}
    for core, sub, n_core, core_formula in cuts:
        need = complement(formula, core_formula)
        for other, n, count in vocab.get(need, ()) if need is not None else ():
            if other != sub and n <= n_core:
                out[core, other] = count
    return out
