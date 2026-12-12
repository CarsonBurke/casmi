"""Analog editing: structures one biotransformation away from a seed structure.

Novel natural products (test class 3) are overwhelmingly close analogs of known ones: an extra or
missing methyl, hydroxyl, sugar or acyl group, a reduced or oxidised bond, or a substituent at a
different position. Each edit has a fixed formula delta, so for a query of known mass the seeds are
database structures at (query mass - edit mass), and every applicable site yields an exact-mass
product. `positional` edits (delta 0) move a terminal group to every other valid site.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from rdkit import Chem

from casmi.chem import MONOISOTOPIC, formula_mass, parse_formula


@dataclass(frozen=True)
class Group:
    """A substituent attached through its first atom by a single bond, replacing an H on the host."""

    name: str
    smiles: str  # attachment atom first
    hosts: frozenset[str]  # host element symbols allowed
    delta: str  # formula delta of attaching it (group minus the replaced H)

    @property
    def mass(self) -> float:
        return formula_mass(parse_formula(self.delta))


GROUPS = (
    Group("methyl", "C", frozenset({"C", "N", "O"}), "CH2"),
    Group("hydroxyl", "O", frozenset({"C"}), "O"),
    Group("methoxy", "OC", frozenset({"C"}), "CH2O"),
    Group("acetyl", "C(C)=O", frozenset({"O", "N"}), "C2H2O"),
    Group("malonyl", "C(=O)CC(=O)O", frozenset({"O"}), "C3H2O3"),
    Group("prenyl", "CC=C(C)C", frozenset({"C", "O"}), "C5H8"),
    Group("hexose", "C1OC(CO)C(O)C(O)C1O", frozenset({"O"}), "C6H10O5"),
    Group("deoxyhexose", "C1OC(C)C(O)C(O)C1O", frozenset({"O"}), "C6H10O4"),
    Group("pentose", "C1OCC(O)C(O)C1O", frozenset({"O"}), "C5H8O4"),
    Group("glucuronide", "C1OC(C(=O)O)C(O)C(O)C1O", frozenset({"O"}), "C6H8O6"),
    Group("sulfate", "S(=O)(=O)O", frozenset({"O"}), "SO3"),
    Group("galloyl", "C(=O)c1cc(O)c(O)c(O)c1", frozenset({"O"}), "C7H4O4"),
    Group("coumaroyl", "C(=O)C=Cc1ccc(O)cc1", frozenset({"O"}), "C9H6O2"),
    Group("caffeoyl", "C(=O)C=Cc1ccc(O)c(O)c1", frozenset({"O"}), "C9H6O3"),
)

_PATTERNS = {g.name: Chem.MolFromSmiles(g.smiles) for g in GROUPS}

# Redox edits on bonds: (name, formula delta).
REDOX = (("reduce_CC", "H2"), ("oxidise_CC", "-H2"), ("alcohol_to_ketone", "-H2"), ("ketone_to_alcohol", "H2"))


def _sanitized(mol: Chem.RWMol) -> str | None:
    m = mol.GetMol()
    try:
        Chem.SanitizeMol(m)
    except (Chem.rdchem.MolSanitizeException, ValueError, RuntimeError):
        return None
    return Chem.MolToSmiles(m)


def _hosts(mol: Chem.Mol, group: Group) -> list[int]:
    out = []
    for a in mol.GetAtoms():
        if a.GetSymbol() not in group.hosts or a.GetTotalNumHs() == 0 or a.GetFormalCharge() != 0:
            continue
        # Heteroatom-heteroatom links (O-O, N-O, O-S on non-sulfate) are rare in natural products.
        if a.GetSymbol() != "C" and group.smiles[0] != "C" and group.name != "sulfate":
            continue
        out.append(a.GetIdx())
    return out


def attach(mol: Chem.Mol, group: Group) -> Iterator[str]:
    """Products with `group` attached at every valid host atom (replacing one H)."""
    frag = Chem.MolFromSmiles(group.smiles)
    for idx in _hosts(mol, group):
        rw = Chem.RWMol(Chem.CombineMols(mol, frag))
        rw.AddBond(idx, mol.GetNumAtoms(), Chem.BondType.SINGLE)
        host = rw.GetAtomWithIdx(idx)
        if host.GetNumExplicitHs() > 0:
            host.SetNumExplicitHs(host.GetNumExplicitHs() - 1)
        host.SetNoImplicit(False)
        s = _sanitized(rw)
        if s is not None:
            yield s


def _terminal_group_atoms(mol: Chem.Mol, root: int, anchor: int) -> list[int] | None:
    """Atoms on `root`'s side of the bond root-anchor, if that side is acyclic w.r.t. the bond."""
    seen, stack = {root}, [root]
    while stack:
        a = stack.pop()
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            j = nb.GetIdx()
            if j == anchor and a != root:
                return None  # the bond is in a ring
            if j == anchor or j in seen:
                continue
            seen.add(j)
            stack.append(j)
    return sorted(seen)


def detach(mol: Chem.Mol, group: Group) -> Iterator[tuple[str, int]]:
    """Products with one copy of `group` removed (its host regains an H); also yields the host index.

    The removed side must match the group exactly: same atom count and a substructure match rooted at
    the attachment atom (stereochemistry ignored, so stereo-annotated sugars and acyls match).
    """
    pattern = _PATTERNS[group.name]
    n = pattern.GetNumAtoms()
    matches = {(m[0], frozenset(m)) for m in mol.GetSubstructMatches(pattern, uniquify=False, maxMatches=10000)}
    if not matches:
        return
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        for root, anchor in ((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()), (bond.GetEndAtomIdx(), bond.GetBeginAtomIdx())):
            if mol.GetAtomWithIdx(anchor).GetSymbol() not in group.hosts:
                continue
            side = _terminal_group_atoms(mol, root, anchor)
            if side is None or len(side) != n or (root, frozenset(side)) not in matches:
                continue
            sub = Chem.RWMol(mol)
            for a in sorted(side, reverse=True):
                sub.RemoveAtom(a)
            new_anchor = anchor - sum(1 for a in side if a < anchor)
            atom = sub.GetAtomWithIdx(new_anchor)
            atom.SetNoImplicit(False)
            if atom.GetIsAromatic() and atom.GetSymbol() == "N":
                atom.SetNumExplicitHs(atom.GetNumExplicitHs() + 1)
            s = _sanitized(sub)
            if s is not None:
                yield s, new_anchor


def redox(mol: Chem.Mol, kind: str) -> Iterator[str]:
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if bond.GetIsAromatic():
            continue
        rw = Chem.RWMol(mol)
        rb = rw.GetBondWithIdx(bond.GetIdx())
        if kind == "reduce_CC" and bond.GetBondType() == Chem.BondType.DOUBLE and a.GetSymbol() == b.GetSymbol() == "C":
            rb.SetBondType(Chem.BondType.SINGLE)
        elif (kind == "oxidise_CC" and bond.GetBondType() == Chem.BondType.SINGLE and a.GetSymbol() == b.GetSymbol() == "C"
              and a.GetTotalNumHs() > 0 and b.GetTotalNumHs() > 0):
            rb.SetBondType(Chem.BondType.DOUBLE)
        elif kind in ("alcohol_to_ketone", "ketone_to_alcohol"):
            c, o = (a, b) if a.GetSymbol() == "C" else (b, a)
            if not (c.GetSymbol() == "C" and o.GetSymbol() == "O" and o.GetDegree() == 1):
                continue
            if kind == "alcohol_to_ketone" and bond.GetBondType() == Chem.BondType.SINGLE and c.GetTotalNumHs() > 0:
                rb.SetBondType(Chem.BondType.DOUBLE)
            elif kind == "ketone_to_alcohol" and bond.GetBondType() == Chem.BondType.DOUBLE:
                # Carboxylic acids / esters / amides are not ketones.
                if any(n.GetSymbol() in ("O", "N") and n.GetIdx() != o.GetIdx() for n in c.GetNeighbors()):
                    continue
                rb.SetBondType(Chem.BondType.SINGLE)
            else:
                continue
        else:
            continue
        for x in (rw.GetAtomWithIdx(a.GetIdx()), rw.GetAtomWithIdx(b.GetIdx())):
            x.SetNoImplicit(False)
            x.SetNumExplicitHs(0) if not x.GetIsAromatic() else None
        s = _sanitized(rw)
        if s is not None:
            yield s


def _signed(delta: str) -> dict[str, int]:
    """'-H2' -> {'H': -2}; '' -> {}."""
    if not delta:
        return {}
    sign = -1 if delta.startswith("-") else 1
    return {e: sign * c for e, c in parse_formula(delta.lstrip("-")).items()}


@dataclass(frozen=True)
class Edit:
    kind: str  # attach | detach | move | redox
    target: str  # group name or redox kind
    delta: str  # signed formula delta applied to the seed ('' for none)

    @property
    def name(self) -> str:
        return f"{self.kind}:{self.target}"

    @property
    def delta_counts(self) -> dict[str, int]:
        return _signed(self.delta)

    @property
    def mass(self) -> float:
        return sum(MONOISOTOPIC[e] * c for e, c in self.delta_counts.items())


MOVABLE = ("methyl", "hydroxyl", "methoxy", "hexose", "acetyl", "prenyl")
EDITS: tuple[Edit, ...] = (
    *(Edit("attach", g.name, g.delta) for g in GROUPS),
    *(Edit("detach", g.name, "-" + g.delta) for g in GROUPS),
    *(Edit("redox", k, d) for k, d in REDOX),
    *(Edit("move", g, "") for g in MOVABLE),
)
_GROUP = {g.name: g for g in GROUPS}


def apply_edit(smiles: str, edit: Edit) -> set[str]:
    """All products of `edit` on `smiles` (canonical SMILES), excluding the seed itself."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return set()
    if edit.kind == "attach":
        out = set(attach(mol, _GROUP[edit.target]))
    elif edit.kind == "detach":
        out = {s for s, _ in detach(mol, _GROUP[edit.target])}
    elif edit.kind == "move":
        group = _GROUP[edit.target]
        out = set()
        for s, _ in detach(mol, group):
            stripped = Chem.MolFromSmiles(s)
            if stripped is not None:
                out.update(attach(stripped, group))
    else:
        out = set(redox(mol, edit.target))
    out.discard(Chem.MolToSmiles(mol))
    return out
