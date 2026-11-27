"""Exact conserved-core edits on cached drawn graphs in native atom order."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from rdkit import Chem


@dataclass(frozen=True, slots=True)
class Edit:
    """One rooted residue exchange and its equivalent donor modification masks."""

    descriptor: str
    signature: str
    masks: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _Cut:
    bond: int
    anchor: int
    root: int
    edit_mask: int


@dataclass(frozen=True, slots=True)
class _Core:
    smiles: str
    anchor_class: int | None
    residue: str
    edit_mask: int


def _classes(mol: Chem.Mol) -> tuple[int, ...]:
    return tuple(Chem.CanonicalRankAtoms(
        mol, breakTies=False, includeChirality=False, includeIsotopes=False, includeAtomMaps=False,
    ))


def _identity(mol: Chem.Mol, root: int = -1) -> str:
    return Chem.MolToSmiles(mol, rootedAtAtom=root, isomericSmiles=False)


class _Drawing:
    def __init__(self, mol: Chem.Mol):
        self.mol = mol
        self.n = n = mol.GetNumAtoms()
        self.inventory: dict[tuple[int, int], list[_Cut | None]] = defaultdict(list)
        self._cores: dict[_Cut, _Core | None] = {}
        self._whole: _Core | None = None
        self._class_masks: dict[int, tuple[int, ...]] | None = None
        atoms = tuple(mol.GetAtoms())
        if not 2 <= n <= 128 or any(a.GetAtomicNum() <= 1 or a.GetIsotope() for a in atoms):
            return
        tokens, capped = [], []
        for a in atoms:
            element, charge, aromatic = a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsAromatic()
            hydrogen, degree = a.GetTotalNumHs(), a.GetDegree()
            tokens.append(hash((element, charge, aromatic, hydrogen, degree)))
            capped.append(hash((element, charge, aromatic, hydrogen + 1, degree - 1)))
        graph: list[list[tuple[int, int]]] = [[] for _ in atoms]
        cuts: set[int] = set()
        for b in mol.GetBonds():
            i, j, bond = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetIdx()
            graph[i].append((j, bond))
            graph[j].append((i, bond))
            if b.GetBondType() == Chem.BondType.SINGLE and not b.IsInRing():
                cuts.add(bond)
        all_atoms = (1 << n) - 1
        total = sum(tokens)
        visited = 0

        def scan(atom: int) -> tuple[int, int]:
            nonlocal visited
            mask, value = 1 << atom, tokens[atom]
            visited |= mask
            for child, bond in graph[atom]:
                if (visited >> child) & 1:
                    continue
                part, subtotal = scan(child)
                mask |= part
                value += subtotal
                if bond not in cuts:
                    continue
                for anchor, root, side, side_sum in (
                    (atom, child, part, subtotal), (child, atom, all_atoms ^ part, total - subtotal),
                ):
                    kept = n - side.bit_count()
                    if kept >= 2 and kept * 2 >= n:
                        # Hash only screens allowable atoms. The sanitized graph
                        # still has to agree exactly on the conserved core.
                        signature = total - side_sum + capped[anchor] - tokens[anchor]
                        self.inventory[kept, signature].append(_Cut(bond, anchor, root, side | (1 << anchor)))
            return mask, value

        scan(0)
        self.whole_key = n, total
        if visited == all_atoms:
            self.inventory[self.whole_key].append(None)
        else:
            self.inventory.clear()

    def core(self, cut: _Cut | None) -> _Core | None:
        if cut is None:
            if self._whole is None:
                self._whole = _Core(_identity(self.mol), None, "[H]", 0)
            return self._whole
        if cut not in self._cores:
            self._cores[cut] = self._cut_core(cut)
        return self._cores[cut]

    def _cut_core(self, cut: _Cut) -> _Core | None:
        parts: list[tuple[int, ...]] = []
        try:
            broken = Chem.FragmentOnBonds(self.mol, [cut.bond], addDummies=False)
            mols = Chem.GetMolFrags(broken, asMols=True, fragsMolAtomMapping=parts)
        except (ValueError, RuntimeError):
            return None
        keep = 0 if cut.anchor in parts[0] else 1
        remove = 1 - keep
        core, residue = mols[keep], mols[remove]
        anchor = parts[keep].index(cut.anchor)
        root = parts[remove].index(cut.root)
        return _Core(_identity(core), _classes(core)[anchor], _identity(residue, root), cut.edit_mask)

    def class_masks(self, kind: int) -> tuple[int, ...]:
        if self._class_masks is None:
            by_class: dict[int, list[int]] = defaultdict(list)
            for i, rank in enumerate(_classes(self.mol)):
                by_class[rank].append(1 << i)
            self._class_masks = {rank: tuple(masks) for rank, masks in by_class.items()}
        return self._class_masks.get(kind, ())


class EditBook:
    """Index each cached drawing once; inspect exact cores only on an invariant match."""

    def __init__(self):
        self._drawing = lru_cache(maxsize=4096)(self._new_drawing)

    @staticmethod
    def _new_drawing(_identity, mol: Chem.Mol) -> _Drawing:
        return _Drawing(mol)

    def compare(self, candidate_id, candidate_mol: Chem.Mol, donor_id, donor_mol: Chem.Mol) -> Edit | None:
        if candidate_id == donor_id:
            return None
        cand = self._drawing(candidate_id, candidate_mol)
        donor = self._drawing(donor_id, donor_mol)
        common = sorted(cand.inventory.keys() & donor.inventory.keys(), reverse=True)
        best_size = 0
        witnesses: dict[tuple[str, int, str, str], set[int]] = defaultdict(set)
        for size, invariant in common:
            if best_size and size < best_size:
                break
            for c_cut in cand.inventory[size, invariant]:
                c = cand.core(c_cut)
                if c is None:
                    continue
                for d_cut in donor.inventory[size, invariant]:
                    d = donor.core(d_cut)
                    if d is None or c.smiles != d.smiles:
                        continue
                    if c_cut is None and d_cut is None:
                        return None
                    if c_cut is not None and d_cut is not None and c.anchor_class != d.anchor_class:
                        continue
                    site = c.anchor_class if d_cut is None else d.anchor_class
                    masks = donor.class_masks(site) if d_cut is None else (d.edit_mask,)
                    if not masks:
                        continue
                    if c.residue == d.residue:
                        return None
                    best_size = size
                    witnesses[c.smiles, site, d.residue, c.residue].update(masks)
        if len(witnesses) != 1:
            return None
        ((_, _, removed, added), choices), = witnesses.items()
        masks = tuple(sorted(choices))
        return Edit(f"{removed}>{added}", ":".join(f"{mask:x}" for mask in masks), masks)
