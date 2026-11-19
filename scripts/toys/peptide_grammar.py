"""Construct linear peptide SMILES and recognize their exact rooted residues in stored graphs."""

from collections import defaultdict
from functools import cache, lru_cache
from itertools import combinations_with_replacement, permutations

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import ELEMENT_INDEX, hill, parse_formula
from casmi.molstore import atom_features, bond_features
from casmi.structure.certify import certificate, csr

# Each block includes its peptide N and acyl carbon. The final O supplies the free acid.
BLOCKS = {
    "A": "NC(C)C(=O)",
    "C": "NC(CS)C(=O)",
    "D": "NC(CC(=O)O)C(=O)",
    "E": "NC(CCC(=O)O)C(=O)",
    "F": "NC(Cc1ccccc1)C(=O)",
    "G": "NCC(=O)",
    "H": "NC(Cc1cnc[nH]1)C(=O)",
    "I": "NC(C(C)CC)C(=O)",
    "K": "NC(CCCCN)C(=O)",
    "L": "NC(CC(C)C)C(=O)",
    "M": "NC(CCSC)C(=O)",
    "N": "NC(CC(=O)N)C(=O)",
    "P": "N1CCCC1C(=O)",
    "Q": "NC(CCC(=O)N)C(=O)",
    "R": "NC(CCCNC(=N)N)C(=O)",
    "S": "NC(CO)C(=O)",
    "T": "NC(C(O)C)C(=O)",
    "V": "NC(C(C)C)C(=O)",
    "W": "NC(Cc1c[nH]c2ccccc12)C(=O)",
    "Y": "NC(Cc1ccc(O)cc1)C(=O)",
}
ELEMENTS = ("C", "H", "N", "O", "S")
WATER = np.array([0, 2, 0, 1, 0])
CARBON, NITROGEN, OXYGEN = (ELEMENT_INDEX[k] for k in "CNO")


def write_sequence(seq):
    return "".join(BLOCKS[aa] for aa in seq) + "O"


def residue_parts(atoms, ends, types, *, skeleton=False):
    """Find a free acid terminus, walk peptide bonds toward N, and certify every component."""
    el = atoms[:, 0]
    if not len(el) or (not skeleton and np.any(atoms[:, 3] != 2)):
        return None
    adj = [[] for _ in el]
    for (a, b), t in zip(ends.tolist(), types.tolist(), strict=True):
        t = 1 if skeleton else t
        adj[a].append((b, t))
        adj[b].append((a, t))
    carbonyls = {
        a for a, ns in enumerate(adj) if el[a] == CARBON and any(el[b] == OXYGEN and t == 2 for b, t in ns)
    }
    if skeleton:
        carbonyls = {
            a
            for a, ns in enumerate(adj)
            if el[a] == CARBON and len(ns) == 3 and any(el[b] == OXYGEN and len(adj[b]) == 1 for b, _ in ns)
        }
    backbones = {}
    for acid in carbonyls:
        for alpha, t in adj[acid]:
            if t == 1 and el[alpha] == CARBON:
                for amine, t2 in adj[alpha]:
                    if t2 == 1 and el[amine] == NITROGEN and not atoms[alpha, 4]:
                        backbones.setdefault(acid, []).append(amine)
    for acid_end in backbones:
        hydroxyl = [b for b, t in adj[acid_end] if el[b] == OXYGEN and t == 1 and len(adj[b]) == 1]
        if len(hydroxyl) != (2 if skeleton else 1):
            continue
        path, blocked = [], {frozenset((acid_end, hydroxyl[0]))}
        acid = acid_end
        while acid is not None:
            if len(backbones[acid]) != 1 or any(old == acid for old, _ in path) or len(path) == 4:
                break
            amine = backbones[acid][0]
            path.append((acid, amine))
            prev = [b for b, t in adj[amine] if t == 1 and b in backbones]
            if len(prev) > 1:
                break
            acid = prev[0] if prev else None
            if acid is not None:
                blocked.add(frozenset((amine, acid)))
        else:
            seen = {hydroxyl[0]}
            parts = []
            for acid, amine in reversed(path):
                if acid in seen:
                    break
                component, stack = {acid}, [acid]
                while stack:
                    a = stack.pop()
                    for b, _ in adj[a]:
                        if b not in component and frozenset((a, b)) not in blocked:
                            component.add(b)
                            stack.append(b)
                if amine not in component or component & seen:
                    break
                seen.update(component)
                ids = sorted(component)
                local = {a: i for i, a in enumerate(ids)}
                pairs, labels = [], []
                for a in ids:
                    for b, t in adj[a]:
                        if a < b and b in component:
                            pairs.append((local[a], local[b]))
                            labels.append(t)
                atom_labels = el[ids].astype(np.int64)
                atom_labels[local[acid]] += 32
                atom_labels[local[amine]] += 64
                cert = certificate(atom_labels, *csr(len(ids), pairs, labels))
                if not len(cert):
                    break
                parts.append(cert.tobytes())
            else:
                if len(seen) == len(el):
                    return parts
    return None


@cache
def vocabulary(skeleton=False):
    signatures, formulas = {}, {}
    for aa in BLOCKS:
        mol = Chem.MolFromSmiles(write_sequence(aa))
        ends, bonds = bond_features(mol)
        (part,) = residue_parts(atom_features(mol), ends, bonds[:, 0], skeleton=skeleton)
        signatures[part] = aa
        counts = parse_formula(CalcMolFormula(mol))
        formulas[aa] = np.array([counts.get(k, 0) for k in ELEMENTS]) - WATER
    assert len(signatures) == 20
    return signatures, formulas


def recognize(atoms, ends, types, *, skeleton=False):
    signatures = vocabulary(skeleton)[0]
    parts = residue_parts(atoms, ends, types, skeleton=skeleton)
    if parts and 2 <= len(parts) <= 4 and all(p in signatures for p in parts):
        return "".join(signatures[p] for p in parts)
    return None


@lru_cache(maxsize=1)
def composition_index():
    by_formula = defaultdict(list)
    formulas = vocabulary()[1]
    for length in (2, 3, 4):
        for letters in combinations_with_replacement(BLOCKS, length):
            counts = WATER + sum(formulas[k] for k in letters)
            formula = hill(dict(zip(ELEMENTS, counts.tolist(), strict=True)))
            by_formula[formula].append(letters)
    return by_formula


@cache
def alternatives(formula):
    return sorted({"".join(p) for comp in composition_index().get(formula, ()) for p in permutations(comp)})
