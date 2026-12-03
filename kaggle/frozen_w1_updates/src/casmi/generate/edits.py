"""Analog editing: structures one biotransformation away from a seed structure.

Fast exact-parity drop-in for Stage-A `stage_a_fast`:
  - Reuses pre-parsed `_PATTERNS[group.name]` in `attach()` (zero per-call `MolFromSmiles(group.smiles)`).
  - Pre-checks bond type / elements / H-counts in `redox()` BEFORE copying `Chem.RWMol(mol)`.
  - Pre-checks for eligible acyclic host single-bonds in `detach()` BEFORE `GetSubstructMatches`.
  - Deduplicates detached intermediates in `move` before running `attach(stripped, group)`.
  - Caches `(mol, canon_smiles)` per worker via `lru_cache` so multi-edit seeds parse once.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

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
    hosts = group.hosts
    non_c_block = group.smiles[0] != "C" and group.name != "sulfate"
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        if sym not in hosts or a.GetTotalNumHs() == 0 or a.GetFormalCharge() != 0:
            continue
        if sym != "C" and non_c_block:
            continue
        out.append(a.GetIdx())
    return out


def attach(mol: Chem.Mol, group: Group) -> Iterator[str]:
    """Products with `group` attached at every valid host atom (replacing one H)."""
    host_idxs = _hosts(mol, group)
    if not host_idxs:
        return
    frag = _PATTERNS[group.name]
    n_atoms = mol.GetNumAtoms()
    combined_base = Chem.CombineMols(mol, frag)
    for idx in host_idxs:
        rw = Chem.RWMol(combined_base)
        rw.AddBond(idx, n_atoms, Chem.BondType.SINGLE)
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
    """Products with one copy of `group` removed (its host regains an H); also yields the host index."""
    pattern = _PATTERNS[group.name]
    n = pattern.GetNumAtoms()
    if mol.GetNumAtoms() <= n:
        return
    hosts = group.hosts
    # Collect candidate non-ring single bonds touching an eligible host first (avoids costly GetSubstructMatches when none exist)
    cand_pairs: list[tuple[int, int]] = []
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if mol.GetAtomWithIdx(v).GetSymbol() in hosts:
            cand_pairs.append((u, v))
        if mol.GetAtomWithIdx(u).GetSymbol() in hosts:
            cand_pairs.append((v, u))
    if not cand_pairs:
        return
    matches = {(m[0], frozenset(m)) for m in mol.GetSubstructMatches(pattern, uniquify=False, maxMatches=10000)}
    if not matches:
        return
    for root, anchor in cand_pairs:
        side = _terminal_group_atoms(mol, root, anchor)
        if side is None or len(side) != n or (root, frozenset(side)) not in matches:
            continue
        sub = Chem.RWMol(mol)
        for a in reversed(side):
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
    bt_single = Chem.BondType.SINGLE
    bt_double = Chem.BondType.DOUBLE
    for bond in mol.GetBonds():
        if bond.GetIsAromatic():
            continue
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        bt = bond.GetBondType()
        sa, sb = a.GetSymbol(), b.GetSymbol()
        new_bt = None
        if kind == "reduce_CC":
            if bt == bt_double and sa == "C" and sb == "C":
                new_bt = bt_single
        elif kind == "oxidise_CC":
            if bt == bt_single and sa == "C" and sb == "C" and a.GetTotalNumHs() > 0 and b.GetTotalNumHs() > 0:
                new_bt = bt_double
        elif kind in ("alcohol_to_ketone", "ketone_to_alcohol"):
            if sa == "C" and sb == "O":
                c, o = a, b
            elif sb == "C" and sa == "O":
                c, o = b, a
            else:
                continue
            if o.GetDegree() != 1:
                continue
            if kind == "alcohol_to_ketone" and bt == bt_single and c.GetTotalNumHs() > 0:
                new_bt = bt_double
            elif kind == "ketone_to_alcohol" and bt == bt_double:
                o_idx = o.GetIdx()
                if any(nb.GetSymbol() in ("O", "N") and nb.GetIdx() != o_idx for nb in c.GetNeighbors()):
                    continue
                new_bt = bt_single
        if new_bt is None:
            continue
        rw = Chem.RWMol(mol)
        rw.GetBondWithIdx(bond.GetIdx()).SetBondType(new_bt)
        for idx in (a.GetIdx(), b.GetIdx()):
            x = rw.GetAtomWithIdx(idx)
            x.SetNoImplicit(False)
            if not x.GetIsAromatic():
                x.SetNumExplicitHs(0)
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


@lru_cache(maxsize=2048)
def _parse_seed(smiles: str) -> tuple[Chem.Mol | None, str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, ""
    return mol, Chem.MolToSmiles(mol)


def apply_edit(smiles: str, edit: Edit) -> set[str]:
    """All products of `edit` on `smiles` (canonical SMILES), excluding the seed itself."""
    mol, seed_canon = _parse_seed(smiles)
    if mol is None:
        return set()
    if edit.kind == "attach":
        out = set(attach(mol, _GROUP[edit.target]))
    elif edit.kind == "detach":
        out = {s for s, _ in detach(mol, _GROUP[edit.target])}
    elif edit.kind == "move":
        group = _GROUP[edit.target]
        out = set()
        seen_stripped: set[str] = set()
        for s, _ in detach(mol, group):
            if s in seen_stripped:
                continue
            seen_stripped.add(s)
            stripped = Chem.MolFromSmiles(s)
            if stripped is not None:
                out.update(attach(stripped, group))
    else:
        out = set(redox(mol, edit.target))
    out.discard(seed_canon)
    return out
