"""Skeletal-formula molecules from SMILES, as manim mobjects.

    caf = Molecule("Cn1c(=O)c2c(ncn2C)n(C)c1=O")     # RDKit coordinates, kekulized
    self.play(Create(caf.bonds), FadeIn(caf.labels))
    self.play(caf.fragment([0, 1, 12, 13]).animate.set_color(RED))   # the atoms CH3NCO leaves with
    caf.atom_pos(3)                                                # scene point of atom 3

Carbons are bare vertices; heteroatoms are coloured labels with their implicit hydrogens
(OH, NH2) and bonds stop short of them. Atom indices are RDKit's, i.e. SMILES order, so a
scene can address the same atoms the chemistry talks about.
"""

from __future__ import annotations

import numpy as np
from manim import Dot, Line, VGroup
from rdkit import Chem
from rdkit.Chem import rdDepictor

from .style import ELEMENT, INK, SANS, T

rdDepictor.SetPreferCoordGen(True)


def _label_text(atom: Chem.Atom) -> str:
    sym = atom.GetSymbol()
    h = atom.GetTotalNumHs()
    text = sym + ("H" if h == 1 else f"H{h}" if h > 1 else "")
    charge = atom.GetFormalCharge()
    if charge:
        text += ("+" if charge > 0 else "−") * abs(charge)
    return text


class Molecule(VGroup):
    def __init__(
        self,
        smiles: str,
        bond_length: float = 0.55,
        stroke_width: float = 3.5,
        color=INK,
        label_size: float | None = None,
        show_carbons: bool = False,
        coords: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"bad SMILES: {smiles}")
        Chem.Kekulize(mol, clearAromaticFlags=True)
        self.smiles = smiles
        self.rdmol = mol
        if coords is None:
            rdDepictor.Compute2DCoords(mol)
            xy = mol.GetConformer().GetPositions()[:, :2]
        else:
            xy = np.asarray(coords, float)[:, :2]
        lengths = [
            np.linalg.norm(xy[b.GetBeginAtomIdx()] - xy[b.GetEndAtomIdx()]) for b in mol.GetBonds()
        ]
        scale = bond_length / (np.mean(lengths) if lengths else 1.0)
        xy = (xy - xy.mean(axis=0)) * scale
        self._xy0 = np.c_[xy, np.zeros(len(xy))]
        label_size = label_size or 44 * bond_length / 0.55 * 0.62

        # Atoms: a label for heteroatoms (and carbons if asked), an invisible anchor otherwise,
        # so atoms[i] always exists and tracks atom i through transforms.
        self.labeled = []
        atoms = []
        for a in mol.GetAtoms():
            p = self._xy0[a.GetIdx()]
            if a.GetSymbol() != "C" or show_carbons or a.GetDegree() == 0:
                lab = T(_label_text(a), label_size, ELEMENT.get(a.GetSymbol(), INK))
                # centre on the element letter, not on the H suffix
                first = lab[0] if len(lab) else lab
                lab.shift(p - first.get_center())
                atoms.append(lab)
                self.labeled.append(True)
            else:
                atoms.append(Dot(p, radius=0.0, fill_opacity=0))
                self.labeled.append(False)
        self.atoms = VGroup(*atoms)

        ring_centres = self._ring_centres()
        self.bond_index: dict[tuple[int, int], int] = {}
        bonds = []
        gap = bond_length * 0.30
        for k, b in enumerate(mol.GetBonds()):
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            self.bond_index[(min(i, j), max(i, j))] = k
            pi, pj = self._xy0[i].copy(), self._xy0[j].copy()
            u = (pj - pi) / np.linalg.norm(pj - pi)
            if self.labeled[i]:
                pi = pi + u * gap
            if self.labeled[j]:
                pj = pj - u * gap
            normal = np.array([-u[1], u[0], 0.0])
            order = b.GetBondTypeAsDouble()
            lines = [Line(pi, pj, stroke_width=stroke_width, color=color)]
            off = bond_length * 0.17
            if order == 2:
                centre = ring_centres.get(k)
                if centre is not None:
                    side = np.sign(np.dot(centre - (pi + pj) / 2, normal)) or 1.0
                    trim = (pj - pi) * 0.14
                    lines.append(
                        Line(pi + trim + side * off * normal, pj - trim + side * off * normal,
                             stroke_width=stroke_width, color=color)
                    )
                else:
                    lines = [
                        Line(pi + s * off / 2 * normal, pj + s * off / 2 * normal,
                             stroke_width=stroke_width, color=color)
                        for s in (-1, 1)
                    ]
            elif order == 3:
                lines += [
                    Line(pi + s * off * normal, pj + s * off * normal, stroke_width=stroke_width, color=color)
                    for s in (-1, 1)
                ]
            bonds.append(VGroup(*lines))
        self.bonds = VGroup(*bonds)
        self.labels = VGroup(*[m for m, lab in zip(self.atoms, self.labeled) if lab])
        self.add(self.bonds, self.atoms)

    def _ring_centres(self) -> dict[int, np.ndarray]:
        """For each ring bond, the centre of the smallest ring holding it (double-bond side)."""
        out: dict[int, np.ndarray] = {}
        rings = sorted(self.rdmol.GetRingInfo().BondRings(), key=len)
        atom_rings = {frozenset(r): r for r in self.rdmol.GetRingInfo().AtomRings()}
        for bring in rings:
            atoms = set()
            for k in bring:
                b = self.rdmol.GetBondWithIdx(k)
                atoms |= {b.GetBeginAtomIdx(), b.GetEndAtomIdx()}
            ring = atom_rings.get(frozenset(atoms), tuple(atoms))
            centre = self._xy0[list(ring)].mean(axis=0)
            for k in bring:
                out.setdefault(k, centre)
        return out

    # -- addressing -----------------------------------------------------------------------
    def atom_pos(self, i: int) -> np.ndarray:
        """Current scene position of atom i (follows moves and scales)."""
        return self.atoms[i].get_center()

    def bond(self, i: int, j: int) -> VGroup:
        return self.bonds[self.bond_index[(min(i, j), max(i, j))]]

    def fragment(self, atom_ids) -> VGroup:
        """Labels of these atoms plus every bond with both ends among them."""
        ids = set(atom_ids)
        parts = [self.atoms[i] for i in ids if self.labeled[i]]
        parts += [self.bonds[k] for (i, j), k in self.bond_index.items() if i in ids and j in ids]
        return VGroup(*parts)

    def cut_bonds(self, atom_ids) -> VGroup:
        """Bonds with exactly one end in atom_ids: what has to break to free that fragment."""
        ids = set(atom_ids)
        return VGroup(*[self.bonds[k] for (i, j), k in self.bond_index.items() if (i in ids) != (j in ids)])

    def formula(self) -> str:
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula

        return CalcMolFormula(self.rdmol)


def monoisotopic(smiles_or_formula: str) -> float:
    """Neutral monoisotopic mass of a SMILES."""
    from rdkit.Chem.Descriptors import ExactMolWt

    return ExactMolWt(Chem.MolFromSmiles(smiles_or_formula))


# Monoisotopic masses (most abundant isotope), in daltons; carbon-12 is 12 by definition.
ISOTOPE_MASS = {
    "H": 1.00782503, "C": 12.0, "N": 14.00307401, "O": 15.99491462, "S": 31.97207117,
    "P": 30.97376199, "F": 18.99840316, "Cl": 34.96885268, "Br": 78.9183376, "Na": 22.98976928, "K": 38.96370649,
}
ELECTRON = 0.00054858


def formula_mass(formula: str) -> float:
    """Neutral monoisotopic mass of a molecular formula such as "C8H10N4O2" (no charges, no brackets)."""
    import re

    parts = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if "".join(e + n for e, n in parts) != formula:
        raise ValueError(f"cannot parse formula: {formula}")
    return sum(ISOTOPE_MASS[e] * (int(n) if n else 1) for e, n in parts)


PROTON = 1.007276
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
__all__ = ["Molecule", "monoisotopic", "formula_mass", "ISOTOPE_MASS", "ELECTRON", "PROTON", "CAFFEINE", "SANS"]
