"""The heavy-atom skeleton of a structure, as one 64-bit digest: what structures of one metric key, every drawing
and tautomer of one compound, share. The database's masks block a training structure by it, a generator names its
products' compounds by it, and `casmi.chem` keys only the structures whose skeleton could share a key.

`skeleton_of` / `skeleton_digest`: the digest of the skeleton's canonical certificate (`casmi.structure.certify`:
heavy atoms by atomic number, every bond alike, hydrogens left out, every bond to a metal cut), exact; RDKit's
ElementGraph hash of the same graph (`elementgraph_hash`) where the certificate search is refused.

Why it is shared within a metric key: stereo removal and tautomer canonicalisation move hydrogens, bond orders and
charges, never a heavy atom's neighbours; the InChI main layer the key hashes moves protons out and disconnects every
bond to a metal (`casmi.structure.inchi.METAL`), which the skeleton cuts too. So two structures of one key have one skeleton (the
converse does not hold: a skeleton holds every isomer that differs in bond orders or hydrogens alone).

`SKELETON` names this definition. Every stored skeleton records it (the isomer store's `meta.json`, its masks'
manifest, the pack's and the digest store's meta, reach's skeletons manifest) and every reader that compares
skeletons refuses a store of another (`check_skeleton`): digests of two definitions do not compare equal in
general, so a mix would silently match nothing. `certificate-v1` did not cut metal bonds; its digest is the same as
this one's for every graph without a bond to a metal, and no store built from the database, corpus or library holds
one (2026-11-21: 0 of the isomer store's 90.8M rows, the corpus's 274k and the library's 274k have a metal atom), so
`check_skeleton` reads its stores as this definition's. The digest store is the exception, and checks its own tag
exactly (`casmi.structure.digests.DigestStore.check`): its rows past the isomer store's include one with a bond to a
metal.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolHash

from casmi.structure.certify import digest, skeleton_certificate
from casmi.structure.inchi import METAL

SKELETON = "certificate-v2"
SAME_AS = frozenset({SKELETON, "certificate-v1"})  # definitions whose stores read as this one's (module docstring)


def elementgraph_hash(mol: Chem.Mol) -> int:
    """A 64-bit hash of a molecule's heavy-atom skeleton (elements and connectivity, bonds to a metal cut; no
    hydrogens, bond orders, charges, stereo or isotope labels: what the metric key's first block ignores too, so
    structures of one key share it), by RDKit's ElementGraph hash. Strips the molecule's stereo. `skeleton_of`'s
    fallback only: the certificate is the skeleton everywhere else."""
    Chem.RemoveStereochemistry(mol)  # the ElementGraph hash keeps stereo; the metric key does not
    metal = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()
             if METAL[b.GetBeginAtom().GetAtomicNum()] or METAL[b.GetEndAtom().GetAtomicNum()]]
    if metal:
        mol = Chem.RWMol(mol)
        for i, j in metal:
            mol.RemoveBond(i, j)
        mol = mol.GetMol()
    if any(a.GetIsotope() for a in mol.GetAtoms()):  # a labelled structure is its unlabelled one under the metric
        mol = Chem.RWMol(mol)
        for a in mol.GetAtoms():
            a.SetIsotope(0)
        mol = Chem.RemoveHs(mol, sanitize=False)  # [2H] was an atom of the graph
    graph = rdMolHash.MolHash(mol, rdMolHash.HashFunction.ElementGraph)
    return int.from_bytes(hashlib.blake2b(graph.encode(), digest_size=8).digest(), "little")


def skeleton_of(mol: Chem.Mol) -> int:
    """The skeleton digest of a molecule: the digest of the certificate of its heavy-atom skeleton (heavy atoms by
    element and their bonds, bonds to a metal cut, every hydrogen atom left out: one drawn as an atom of its own, isotope-labelled or
    kept by RDKit for a double bond's stereo, is a hydrogen as an implicit one is); `elementgraph_hash` of that
    graph where the certificate is refused. Two molecules have one exactly when their skeletons are one (the
    certificate is exact; RDKit's hash, for the rare refused graph, is a 64-bit hash of a canonical SMILES).
    Every drawing and tautomer of one metric key shares it."""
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


_DRAWN_H = re.compile(r"\[\d*H(?![a-z])")  # a hydrogen atom of its own in a SMILES ([H], [2H]; not [Hg])


def skeleton_digest(smiles: str) -> int:
    """`skeleton_of` the SMILES as RDKit reads it (0: it does not parse), without sanitising where the SMILES
    draws no hydrogen atom: the skeleton is the heavy atoms and their bonds, which sanitising does not change.
    For a SMILES RDKit parses unsanitised but cannot sanitise, the skeleton of what it drew: callers give
    structures RDKit sanitises (the store's rows)."""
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
    """Raises unless `recorded` (a store's skeleton tag; None: it records none) reads as `SKELETON` (`SAME_AS`)."""
    if recorded not in SAME_AS:
        raise ValueError(f"{what} holds skeletons of definition {recorded!r}, not {SKELETON!r}; rebuild it")
