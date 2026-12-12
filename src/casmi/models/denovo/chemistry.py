from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from casmi.core.chem import metric_key, parse_formula
from casmi.models.denovo.tokens import stereo_free


@dataclass
class _Candidate:
    smiles: str
    key: str
    score: float
    first: int


@lru_cache(maxsize=32768)
def _canonical_formula(smiles: str) -> tuple[str, tuple[tuple[str, int], ...]] | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    counts = tuple(sorted(parse_formula(rdMolDescriptors.CalcMolFormula(mol)).items()))
    return Chem.MolToSmiles(stereo_free(mol)), counts


@lru_cache(maxsize=32768)
def _canonical_key(canonical: str) -> str | None:
    return metric_key(canonical)


def formula_drawing(smiles: str, expected: str | tuple[tuple[str, int], ...]) -> tuple[str, str | None]:
    chemistry = _canonical_formula(smiles)
    if chemistry is None:
        return 'invalid', None
    counts = tuple(sorted(parse_formula(expected).items())) if isinstance(expected, str) else expected
    if chemistry[1] != counts:
        return 'formula_mismatch', None
    return 'valid', chemistry[0]


def classify_smiles(smiles: str, formula: str) -> tuple[str, str | None, str | None]:
    status, canonical = formula_drawing(smiles, formula)
    if canonical is None:
        return status, None, None
    key = _canonical_key(canonical)
    return ('valid' if key else 'metric_unsupported'), canonical, key


def select_valid(smiles_scores: dict[str, float], formula: str, limit: int) -> list[tuple[str, str, float]]:
    if limit == 0:
        return []
    expected = tuple(sorted(parse_formula(formula).items()))
    entries = [(smiles, score, i) for i, (smiles, score) in enumerate(smiles_scores.items())]
    finite = all(math.isfinite(score) for _, score, _ in entries)
    if finite:
        entries.sort(key=lambda row: (-row[1], row[2]))
    found: dict[str, _Candidate] = {}
    can_stop = finite and limit > 0
    for position, (smiles, score, ordinal) in enumerate(entries):
        chemistry = _canonical_formula(smiles)
        if chemistry is None or chemistry[1] != expected:
            continue
        canonical = chemistry[0]
        key = _canonical_key(canonical)
        if key is None:
            continue
        previous = found.get(key)
        if previous is None:
            found[key] = _Candidate(canonical, key, score, ordinal)
        else:
            previous.first = min(previous.first, ordinal)
            if score > previous.score:
                previous.smiles, previous.score = canonical, score
        if can_stop and len(found) >= limit:
            ordered = sorted(found.values(), key=lambda row: (-row.score, row.first))
            top = ordered[:limit]
            cutoff = top[-1].score
            unique_scores = len({row.score for row in top}) == limit
            unique_boundary = sum(row.score == cutoff for row in ordered) == 1
            if not unique_scores or not unique_boundary:
                can_stop = False
            elif position + 1 == len(entries) or entries[position + 1][1] < cutoff:
                return [(row.smiles, row.key, row.score) for row in top]
    ordered = (sorted(found.values(), key=lambda row: (-row.score, row.first)) if finite else
               sorted(found.values(), key=lambda row: row.score, reverse=True))
    return [(row.smiles, row.key, row.score) for row in ordered[:limit]]
