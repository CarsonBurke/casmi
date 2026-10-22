"""Isomerising mapped edits: a structure's isomers one re-wired bond, shifted double bond or moved carbonyl away.

`casmi.generate.edits` changes a seed by named groups. The truths a ranker's best candidates miss by one
isomerisation (`casmi.studies.repair_reach`) need more than its six named moves: a halogen, amine, acyl, alkyl
chain or aryl ring at another site, a ring contracted or expanded, a sugar in its other ring form, an allyl
for an isopropenyl. Every edit here breaks one bond and forms one, trading one hydrogen between two atoms, so
the formula is kept and a query's own candidates are the seeds (`casmi.generate.repair`):

* `move:any`: the side of `a` of a non-ring single bond a-b re-attached through `a` at another atom `c` of
  b's side (b takes c's hydrogen). Its span is the smaller side's heavy atoms (up to `MAX_GROUP`): a
  substituent (terminal group, chain, ring system) moved over the rest, or the rest re-attached at another
  atom of the substituent (propyl -> isopropyl; an N-isopropenyl re-attached at its own methyl is an N-allyl).
* `rewire:ring`: a ring single bond a-b re-formed as a-c, `c` within `RING_REACH` bonds of b: ring
  contraction and expansion, a ring heteroatom or substituent swapped into the ring, pyranose <-> furanose.
* `shift:CC`: a C=C double bond moved to an adjacent C-C bond (C=C-CH -> CH-C=C: allylic, exo <-> endo).
* `move:oxo`: a ketone or aldehyde oxygen moved to another non-aromatic CH2 or CH3 carbon.

A new bond never joins two heteroatoms (halogens bond to carbon only), only uncharged atoms with a
hydrogen take a new bond, and only uncharged C, N, O or divalent S give one up. Each product carries its
`span`: the smaller side's heavy atoms (`move:any`), the distance from b to c (`rewire:ring`), 0 otherwise,
so a caller can cap the round's size without recomputing it. A `move:any` carries only an uncharged
organic atom (no metal, explicit hydrogen or charged end) on its moved end.
"""

from __future__ import annotations

from collections.abc import Iterator

from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.generate.edits import EDITS, _terminal_group_atoms, apply_edit

MAX_GROUP = 64  # heavy atoms of the smaller side of a `move:any` bond (callers cap lower through `span`)
RING_REACH = 3  # bonds from b to the new partner c of a `rewire:ring`
HOSTS = frozenset({"C", "N", "O", "S"})
# Atoms a `move:any` may carry on its moved end: organic, so no metal or explicit hydrogen is re-attached.
ROOTS = frozenset({"C", "N", "O", "S", "P", "F", "Cl", "Br", "I"})
# The vocabulary's own isomerising edits (its moves); its other edits change the formula.
NEUTRAL_EDITS = tuple(e for e in EDITS if not e.delta_counts)
OPS = ("move:any", "rewire:ring", "shift:CC", "move:oxo", *(e.name for e in NEUTRAL_EDITS))


def _takes_bond(atom: Chem.Atom) -> bool:
    """Can `atom` form one more single bond in place of a hydrogen?"""
    return atom.GetSymbol() in HOSTS and atom.GetFormalCharge() == 0 and atom.GetTotalNumHs() > 0


def _gives_bond(atom: Chem.Atom) -> bool:
    """Can `atom` lose a single bond to a heavy atom and take a hydrogen instead (at its usual valence)?"""
    if atom.GetFormalCharge() != 0 or atom.GetSymbol() not in HOSTS:
        return False
    return atom.GetSymbol() != "S" or atom.GetExplicitValence() == 2  # not a sulfoxide, sulfone or sulfonate


def _joinable(x: Chem.Atom, y: Chem.Atom) -> bool:
    """No new heteroatom-heteroatom bond (O-O, N-O, N-N, a halogen on anything but carbon)."""
    return x.GetSymbol() == "C" or y.GetSymbol() == "C"


def _product(rw: Chem.RWMol, changed: tuple[int, ...], formula: str) -> str | None:
    """Canonical SMILES of the edited molecule if it sanitises and keeps the seed's `formula`; stereo at the
    changed atoms (and any made invalid by the edit) is cleared."""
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
    """Bond a-b broken and a-c formed (b gains a hydrogen, c loses one)."""
    rw = Chem.RWMol(mol)
    rw.RemoveBond(a, b)
    rw.AddBond(a, c, Chem.BondType.SINGLE)
    host = rw.GetAtomWithIdx(c)
    if host.GetNumExplicitHs() > 0:
        host.SetNumExplicitHs(host.GetNumExplicitHs() - 1)
    left = rw.GetAtomWithIdx(b)
    if left.GetIsAromatic() and left.GetSymbol() != "C":  # aromatic [n], [o+]...: its hydrogen is explicit
        left.SetNumExplicitHs(left.GetNumExplicitHs() + 1)
    return _product(rw, (a, b, c), formula)


def _bond_ends(bond: Chem.Bond) -> tuple[tuple[int, int], tuple[int, int]]:
    i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
    return (i, j), (j, i)


def move_any(mol: Chem.Mol, formula: str) -> Iterator[tuple[str, int]]:
    """(product, smaller side's size) for every side of a non-ring single bond re-attached at another atom of
    the other side (`move:any`)."""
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
    """(product, distance b-c) for every ring single bond a-b re-formed as a-c (`rewire:ring`)."""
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
    """Every C=C double bond moved to an adjacent C-C single bond (`shift:CC`): a=b-c -> a-b=c."""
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
    """Every ketone or aldehyde oxygen moved to another non-aromatic carbon with two or more hydrogens
    (`move:oxo`). Acids, esters, amides and their kin (a carbonyl carbon with another heteroatom) stay."""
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
    """Every one-edit isomer of `smiles` (canonical SMILES, the seed itself excluded) as (product, edit, span),
    one per (product, edit) with that edit's smallest span (so a caller's caps see every edit that reaches it);
    sorted by product, then span, then the order of `OPS`."""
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
