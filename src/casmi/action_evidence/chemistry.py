"""Atom-corresponding construction moves; no truth or spectrum enters enumeration."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import metric_key


def canonical_molecule(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("requires a valid connected molecule")
    # Canonicalize before assigning correspondence; input SMILES order is immaterial.
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolFromSmiles(Chem.MolToSmiles(mol, canonical=True))


@dataclass(frozen=True)
class Relocation:
    parent_smiles: str
    product_smiles: str
    mapped_parent: str
    mapped_product: str
    removed_bond: tuple[int, int]
    added_bond: tuple[int, int]
    moved_atoms: tuple[int, ...]
    affected_atoms: tuple[int, ...]
    formula: str

    def record(self) -> dict:
        return asdict(self)


def relocate(smiles: str, max_moved_atoms: int = 8) -> list[Relocation]:
    """Move one non-ring, singly attached subtree without changing any atom identities.

    First support is neutral closed-shell C/N/O/S parents without specified stereochemistry.
    Stereo-bearing parents are unsupported, rather than silently discarding stereochemistry.
    Sanitization, formula, connectivity and metric identity are checked after each move.
    Maps are 1-based canonical-parent atom IDs and survive product canonicalization.
    """
    parent = canonical_molecule(smiles)
    if (any(a.GetFormalCharge() or a.GetNumRadicalElectrons() or a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
            for a in parent.GetAtoms())
            or any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in parent.GetBonds())):
        return []
    formula = CalcMolFormula(parent)
    parent_smiles = Chem.MolToSmiles(parent)
    parent_key = metric_key(parent_smiles)
    for atom in parent.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    mapped_parent = Chem.MolToSmiles(parent)
    found: dict[str, Relocation] = {}
    for bond in parent.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        cut = Chem.RWMol(parent)
        cut.RemoveBond(u, v)
        sides = Chem.GetMolFrags(cut.GetMol())
        for root, old_anchor in ((u, v), (v, u)):
            moved = next(side for side in sides if root in side)
            if len(moved) > max_moved_atoms:
                continue
            for target in parent.GetAtoms():
                t = target.GetIdx()
                if (t in moved or t == old_anchor or target.GetSymbol() not in {"C", "N", "O", "S"}
                        or target.GetTotalNumHs() == 0):
                    continue
                rw = Chem.RWMol(parent)
                rw.RemoveBond(root, old_anchor)
                rw.AddBond(root, t, Chem.BondType.SINGLE)
                try:
                    product = rw.GetMol()
                    Chem.SanitizeMol(product)
                except (ValueError, RuntimeError):
                    continue
                if CalcMolFormula(product) != formula or len(Chem.GetMolFrags(product)) != 1:
                    continue
                mapped_product = Chem.MolToSmiles(product)
                for atom in product.GetAtoms():
                    atom.SetAtomMapNum(0)
                product_smiles = Chem.MolToSmiles(product)
                key = metric_key(product_smiles)
                if key is None or key == parent_key:
                    continue
                # Symmetry can give several legal maps to one product. Retain one
                # deterministic construction witness, never use it as a physical label.
                witness = Relocation(parent_smiles, product_smiles, mapped_parent, mapped_product,
                                     (root + 1, old_anchor + 1), (root + 1, t + 1),
                                     tuple(a + 1 for a in moved),
                                     tuple(sorted({root + 1, old_anchor + 1, t + 1})), formula)
                found.setdefault(key, witness)
    return sorted(found.values(), key=lambda action: action.product_smiles)


def relation_features(member: np.ndarray) -> np.ndarray:
    """Pairwise overlap/containment/complement relations, independent of atom ordering."""
    m = member.astype(np.float32)
    overlap = m @ m.T
    size = m.sum(1)
    union = size[:, None] + size[None, :] - overlap
    n_atoms = np.count_nonzero(m.any(0))
    return np.stack([overlap / np.maximum(union, 1),
                     (overlap == np.minimum(size[:, None], size[None, :])).astype(np.float32),
                     ((overlap == 0) & (union == n_atoms)).astype(np.float32)], -1)


def selected_fragments(lo, hi, cuts, limit: int) -> np.ndarray:
    """Query-independent quantiles of canonical-mask order; preserve atom-level aliases.

    No observed spectrum, truth label or formula collapse participates. Canonical
    parent SMILES is required before constructing masks. Small cut-count strata
    are not guaranteed retained; measure this finite-support limitation separately.
    """
    if limit < 1:
        raise ValueError("fragment limit must be positive")
    # Interleaved quantiles of canonical (cuts,lo,hi) order keep the complete support
    # when affordable and cover the full bounded support otherwise.
    order = np.lexsort((hi, lo, cuts))
    if len(order) <= limit:
        return order
    return order[np.linspace(0, len(order) - 1, limit).astype(np.int64)]
