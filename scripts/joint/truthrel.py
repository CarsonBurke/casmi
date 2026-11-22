"""Structural relations between query truths: the label side of the joint line's relatedness measurement.

For a set of truth SMILES, computes once per structure (RDKit runs here, never per pair in a hot path):
Morgan r2 2048 fingerprints, the generic Murcko scaffold, and the formula vector. Pair relations:
- `tanimoto`: Morgan r2 Tanimoto;
- `same_scaffold`: generic Murcko scaffolds equal (and non-empty);
- `edit`: the formula difference is one tailoring step from `netseed.TAILORING` (or zero) and the smaller structure
  embeds in the larger with bonds generic (one tailoring added, or the same skeleton reduced/oxidised). For a zero
  difference (isomers) `edit` requires the same generic scaffold, since containment is then identity.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi.chem import formula_vector, parse_formula
from casmi.studies.netseed import TAILORING

RDLogger.DisableLog("rdApp.*")
TAILORING_VECTORS = {tuple(formula_vector(parse_formula(f)).tolist()): name for f, name in TAILORING.items()}
_GENERIC = Chem.AdjustQueryParameters.NoAdjustments()
_GENERIC.makeBondsGeneric = True


class Truths:
    """Per-structure arrays for a list of SMILES (None where RDKit cannot parse)."""

    def __init__(self, smiles: list[str]):
        self.mols = [Chem.MolFromSmiles(s) if s else None for s in smiles]
        self.fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m is not None else None for m in self.mols]
        self.scaffold = []
        for m in self.mols:
            try:
                core = MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m)) if m is not None else None
                self.scaffold.append(Chem.MolToSmiles(core) if core is not None and core.GetNumAtoms() else "")
            except Exception:  # noqa: BLE001 - RDKit raises on odd valences; no scaffold then
                self.scaffold.append("")
        self.formula = np.stack([
            formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(m))) if m is not None
            else np.full(len(formula_vector(parse_formula("C"))), -999) for m in self.mols
        ])
        self.heavy = np.array([m.GetNumHeavyAtoms() if m is not None else 0 for m in self.mols])
        self._query = {}

    def tanimoto(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out = np.full(len(a), np.nan)
        for k, (i, j) in enumerate(zip(a.tolist(), b.tolist(), strict=True)):
            if self.fps[i] is not None and self.fps[j] is not None:
                out[k] = DataStructs.TanimotoSimilarity(self.fps[i], self.fps[j])
        return out

    def tanimoto_matrix(self) -> np.ndarray:
        n = len(self.fps)
        out = np.full((n, n), np.nan, np.float32)
        ok = [i for i in range(n) if self.fps[i] is not None]
        for i in ok:
            out[i, ok] = DataStructs.BulkTanimotoSimilarity(self.fps[i], [self.fps[j] for j in ok])
        return out

    def same_scaffold(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.array([bool(self.scaffold[i]) and self.scaffold[i] == self.scaffold[j]
                         for i, j in zip(a.tolist(), b.tolist(), strict=True)])

    def delta_label(self, a: np.ndarray, b: np.ndarray) -> list[str | None]:
        """Tailoring name of the formula difference (either sign), 'isomer' for zero, else None."""
        out = []
        for i, j in zip(a.tolist(), b.tolist(), strict=True):
            d = self.formula[j] - self.formula[i]
            if (self.formula[i] < 0).any() or (self.formula[j] < 0).any():
                out.append(None)
            elif not d.any():
                out.append("isomer")
            else:
                out.append(TAILORING_VECTORS.get(tuple(d.tolist())) or TAILORING_VECTORS.get(tuple((-d).tolist())))
        return out

    def _generic(self, i: int):
        if i not in self._query:
            self._query[i] = Chem.AdjustQueryProperties(self.mols[i], _GENERIC)
        return self._query[i]

    def edit(self, a: np.ndarray, b: np.ndarray, labels: list[str | None] | None = None) -> np.ndarray:
        """One tailoring step apart: see the module docstring."""
        labels = self.delta_label(a, b) if labels is None else labels
        out = np.zeros(len(a), bool)
        for k, (i, j, lab) in enumerate(zip(a.tolist(), b.tolist(), labels, strict=True)):
            if lab is None:
                continue
            if lab == "isomer":
                out[k] = bool(self.scaffold[i]) and self.scaffold[i] == self.scaffold[j]
                continue
            small, large = (i, j) if self.heavy[i] <= self.heavy[j] else (j, i)
            out[k] = self.mols[large].HasSubstructMatch(self._generic(small))
        return out
