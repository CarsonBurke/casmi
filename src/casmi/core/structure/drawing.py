"""Bind a generated molecule to the spelling consumed by serving."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import MORGAN_BITS, MORGAN_RADIUS, metric_key_mol

_MORGAN = GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)


def mol_morgan(mol: Chem.Mol) -> bytes:
    """Spec2FP's big-endian bit order."""
    return np.packbits(_MORGAN.GetFingerprintAsNumPy(mol), bitorder="big").tobytes()


@lru_cache(maxsize=8192)
def drawing_morgan(smiles: str) -> tuple[bytes, int] | None:
    """Share the emission check with retrieval and joint packing. Cache no mutable molecules."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or not mol.GetNumAtoms():
        return None
    fp = mol_morgan(mol)
    count = int.from_bytes(fp, "big").bit_count()
    return (fp, count) if count else None


def product_smiles(mol: Chem.Mol, canonical: str, key: str, *, scored_fp: bytes | None = None) -> str | None:
    """Check only shortlisted products, never every intermediate edit.

    A sanitized aromatic graph can fail kekulization in the atom order of
    its canonical SMILES. Serialize the known graph with explicit bonds in
    that case. Never guess the structure of an unreadable input string.
    """
    expected = mol_morgan(mol) if scored_fp is None else scored_fp
    packed = drawing_morgan(canonical)
    if packed is not None and packed[0] == expected:
        return canonical
    try:
        explicit = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True, kekuleSmiles=True)
        recovered = Chem.MolFromSmiles(explicit)
        if (
            recovered is None
            or not recovered.GetNumAtoms()
            or CalcMolFormula(recovered) != CalcMolFormula(mol)
        ):
            return None
        if not key or metric_key_mol(recovered) != key:
            return None
        if not any(expected) or mol_morgan(recovered) != expected:
            return None
        return explicit
    except (ValueError, RuntimeError):
        return None
