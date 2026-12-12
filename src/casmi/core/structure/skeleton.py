from __future__ import annotations

import hashlib
import re

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolHash

from casmi.core.structure.certify import digest, skeleton_certificate
from casmi.core.structure.inchi import METAL

SKELETON = "certificate-v2"
SAME_AS = frozenset({SKELETON, "certificate-v1"})


def elementgraph_hash(mol: Chem.Mol) -> int:
    Chem.RemoveStereochemistry(mol)
    metal = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()
             if METAL[b.GetBeginAtom().GetAtomicNum()] or METAL[b.GetEndAtom().GetAtomicNum()]]
    if metal:
        mol = Chem.RWMol(mol)
        for i, j in metal:
            mol.RemoveBond(i, j)
        mol = mol.GetMol()
    if any(a.GetIsotope() for a in mol.GetAtoms()):
        mol = Chem.RWMol(mol)
        for a in mol.GetAtoms():
            a.SetIsotope(0)
        mol = Chem.RemoveHs(mol, sanitize=False)
    graph = rdMolHash.MolHash(mol, rdMolHash.HashFunction.ElementGraph)
    return int.from_bytes(hashlib.blake2b(graph.encode(), digest_size=8).digest(), "little")


def skeleton_of(mol: Chem.Mol) -> int:
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    place = {a: n for n, a in enumerate(heavy)}
    element = np.array([mol.GetAtomWithIdx(a).GetAtomicNum() for a in heavy], np.int64)
    ends = np.array([(place[b.GetBeginAtomIdx()], place[b.GetEndAtomIdx()]) for b in mol.GetBonds()
                     if b.GetBeginAtomIdx() in place and b.GetEndAtomIdx() in place], np.int64).reshape(-1, 2)
    cert = skeleton_certificate(element, ends)
    if len(cert):
        return int(digest(cert))
    plain = Chem.RWMol(mol)
    for a in sorted((a.GetIdx() for a in plain.GetAtoms() if a.GetAtomicNum() == 1), reverse=True):
        plain.RemoveAtom(a)
    return elementgraph_hash(plain.GetMol())


_DRAWN_H = re.compile(r"\[\d*H(?![a-z])")


def skeleton_digest(smiles: str) -> int:
    if _DRAWN_H.search(smiles) is None:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is not None:
            element = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], np.int64)
            ends = np.argwhere(np.triu(Chem.GetAdjacencyMatrix(mol))).astype(np.int64).reshape(-1, 2)
            cert = skeleton_certificate(element, ends)
            if len(cert):
                return int(digest(cert))
    mol = Chem.MolFromSmiles(smiles)
    return 0 if mol is None else skeleton_of(mol)


def check_skeleton(recorded: str | None, what: object) -> None:
    if recorded not in SAME_AS:
        raise ValueError(f"{what} holds skeletons of definition {recorded!r}, not {SKELETON!r}; rebuild it")
