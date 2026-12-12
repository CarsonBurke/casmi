"""Substituent cuts of a molecule and their reverse: the operations of the exchange generators.

A cut is a core carrying an attachment mark and the substituent that was on it (`cut`, `single_cuts`); `couple`
puts a substituent on a core's mark. Molecules are cut as the stereo-free canonical tautomer that
`casmi.chem.metric_key` hashes (`standardise`), and cores and substituents are compared as canonical SMILES of
that form. `casmi.studies.mmp_reach` reads the vocabulary of substituents with these from a world of natural
products; `casmi.generate.exchange` and `casmi.generate.reach` generate with them. Imports RDKit and
`casmi.chem` only: this is what a serving kernel ships.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from rdkit import Chem

from casmi.chem import _TAUTOMER, hill, parse_formula

HYDROGEN = "[H]*"  # the substituent of a cut at a hydrogen


def standardise(smiles: str) -> tuple[str, str] | None:
    """(SMILES, key) of the stereo-free canonical tautomer: the form `metric_key` hashes, and that key. None
    for a structure that does not parse, has no key or is more than one fragment."""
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
    """Where a substituent sits: the acyclic single bonds between heavy atoms, and the heavy atoms with an H."""
    bonds = [b.GetIdx() for b in mol.GetBonds()
             if b.GetBondType() == Chem.BondType.SINGLE and not b.IsInRing()
             and b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1]
    return bonds, [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1 and a.GetTotalNumHs() > 0]


@dataclass(frozen=True)
class Cut:
    """A molecule read as a core and the substituents on its marks. A core or substituent is a canonical SMILES
    with `*` on the attachment; formulas count the atoms without the marks."""

    core: str
    subs: tuple[str, ...]  # in the order of the marks in `core`; marks a symmetry exchanges are in either order
    n_core: int  # heavy atoms
    n_subs: tuple[int, ...]
    core_formula: str
    sub_formulas: tuple[str, ...]


def _formula(mol: Chem.Mol, atoms: Sequence[int], hydrogens: bool = True) -> str:
    """Hill formula of `atoms`, attachment marks left out; without `hydrogens`, of the heavy atoms alone."""
    counts = Counter()
    for i in atoms:
        atom = mol.GetAtomWithIdx(i)
        if atom.GetAtomicNum():
            counts[atom.GetSymbol()] += 1
            counts["H"] += atom.GetTotalNumHs() if hydrogens else 0
    return hill(counts)


def _marked(mol: Chem.Mol, bonds: Sequence[int], hydrogens: Sequence[int]) -> tuple[Chem.Mol, dict[int, int]]:
    """`mol` with a mark atom in place of one hydrogen of each of `hydrogens` and on both ends of each of
    `bonds`, which are broken; and per mark atom the number of its cut (hydrogens first)."""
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
    """`mol` cut at `bonds` and at one hydrogen of each of `hydrogens` (an atom may be named once per H). Every
    fragment that holds an end of all the cuts is a core: both sides of a single bond, else the one between."""
    return [c for c, _ in cut_pieces(mol, bonds, hydrogens)]


def cut_pieces(mol: Chem.Mol, bonds: Sequence[int] = (), hydrogens: Sequence[int] = ()) -> list[tuple[Cut, tuple[int, ...]]]:
    """`cut`'s cuts, each with the atoms of `mol` its core holds."""
    parts, number = _marked(mol, bonds, hydrogens)
    frags = Chem.GetMolFrags(parts)
    pieces = []  # (SMILES, heavy atoms, formula, the cuts of its marks in SMILES order)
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
    """The core `cut` writes for the fragment that holds `atom`, without writing the substituents."""
    parts, _ = _marked(mol, bonds, hydrogens)
    return Chem.MolFragmentToSmiles(parts, atomsToUse=next(list(f) for f in Chem.GetMolFrags(parts) if atom in f))


def couple(core: str, subs: Sequence[str]) -> str | None:
    """The molecule a core makes with a substituent on each of its marks, in the order of the marks."""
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
    except Exception:  # RDKit raises several types for a product it cannot sanitise
        return None
    return Chem.MolToSmiles(out)


def single_cuts(mol: Chem.Mol) -> list[Cut]:
    """Every cut of one substituent, each distinct (core, substituent) once."""
    bonds, hydrogens = sites(mol)
    cuts = [c for b in bonds for c in cut(mol, bonds=(b,))] + [c for a in hydrogens for c in cut(mol, hydrogens=(a,))]
    return list(dict.fromkeys(cuts))


@lru_cache(maxsize=1 << 16)  # bounded: a table builder asks for millions of pairs
def complement(formula: str, part: str) -> str | None:
    """The formula left of `formula` once `part` is taken out, or None if `part` does not fit in it."""
    left = Counter(parse_formula(formula))
    left.subtract(parse_formula(part))
    return None if min(left.values()) < 0 else hill(left)


def emitted(cuts: Sequence[tuple[int, int, int, str]], vocab: dict[str, list[tuple[int, int, int]]],
            formula: str) -> dict[tuple[int, int], int]:
    """What exchanging one substituent of the seeds makes with the formula `formula`: per product (core,
    substituent) the vocabulary count of its substituent. `cuts` are the seeds' (core, substituent, core heavy
    atoms, core formula) and `vocab` gives per formula the (substituent, heavy atoms, count); cores and
    substituents are numbered. A product keeps at least half of its heavy atoms in the core, as reach requires."""
    out = {}
    for core, sub, n_core, core_formula in cuts:
        need = complement(formula, core_formula)
        for other, n, count in vocab.get(need, ()) if need is not None else ():
            if other != sub and n <= n_core:
                out[core, other] = count
    return out
