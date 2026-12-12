"""Lazy conversion of exact, stereo-free graph certificates to actual output strings."""

import base64

import numpy as np
import polars as pl
from numba import njit
from rdkit import Chem

from casmi import cache
from casmi.structure import certify

STORE = cache.CACHE / "completion_drawings_v1"
SCHEMA = {"smiles": pl.String}


@njit(cache=True, nogil=True)
def skeletons(raw, ptr):
    """The metric's heavy skeleton prefilter. Zero requires an explicit fallback check."""
    result = np.zeros(len(ptr) - 1, np.uint64)
    for j in range(len(result)):
        code = raw[ptr[j] : ptr[j + 1]]
        n = code[0]
        atoms = code[1 : n + 1].astype(np.int64) & 255
        if (atoms < 2).any():
            continue
        edges = np.empty((len(code) - n - 1, 2), np.int64)
        for i, k in enumerate(code[n + 1 :]):
            edges[i, 0] = k // certify.BOND_LABELS // n
            edges[i, 1] = k // certify.BOND_LABELS % n
        cert = certify.skeleton_certificate(atoms, edges)
        if len(cert):
            result[j] = certify.digest(cert)
    return result


def key(code):
    return base64.b64encode(np.ascontiguousarray(code, dtype="<i4")).decode("ascii")


def spell(value):
    """One store build per distinct certificate. Reject altered chemistry."""
    code = np.frombuffer(base64.b64decode(value, validate=True), "<i4")
    n = int(code[0])
    if n < 1 or n + 1 > len(code):
        raise ValueError("invalid certificate")
    builder = Chem.RWMol()
    for v in code[1 : n + 1].tolist():
        a = Chem.Atom(v & 255)
        a.SetFormalCharge(((v >> 8) & 31) - 16)
        a.SetNumExplicitHs((v >> 13) & 31)
        a.SetNoImplicit(True)
        builder.AddAtom(a)
    kinds = (None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)
    for entry in code[n + 1 :].tolist():
        uv, b = divmod(entry, certify.BOND_LABELS)
        u, v = divmod(uv, n)
        if not (0 <= u < v < n and 1 <= b <= 4):
            return ""
        builder.AddBond(u, v, kinds[b])
        if b == 4:
            builder.GetAtomWithIdx(u).SetIsAromatic(True)
            builder.GetAtomWithIdx(v).SetIsAromatic(True)
    mol = builder.GetMol()
    try:
        Chem.SanitizeMol(mol)
        if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
            return ""
        text = Chem.MolToSmiles(mol, isomericSmiles=False)
        check = Chem.MolFromSmiles(text)
        if check is None or check.GetNumAtoms() != n:
            return ""
        atoms = list(check.GetAtoms())
        unused = np.zeros(n, np.int64)
        labels = certify.atom_label(
            np.array([a.GetAtomicNum() for a in atoms]),
            np.array([a.GetFormalCharge() for a in atoms]),
            np.array([a.GetTotalNumHs() for a in atoms]),
            unused,
            unused,
        )
        bonds = list(check.GetBonds())
        edges = np.array([(e.GetBeginAtomIdx(), e.GetEndAtomIdx()) for e in bonds], np.int64).reshape(-1, 2)
        order = np.array([4 if e.GetIsAromatic() else int(e.GetBondTypeAsDouble()) for e in bonds], np.int64)
        again = certify.certificate(labels, *certify.csr_of(n, edges, order))
        return text if np.array_equal(again, code) else ""
    except (RuntimeError, ValueError):
        return ""


def _compute(keys):
    return [(spell(v),) for v in keys]


def literals(raw, ptr, indices, workers):
    """Query via the persistent certificate store, including cached invalids."""
    if not len(indices):
        return []
    names = [key(raw[ptr[k] : ptr[k + 1]]) for k in indices]
    out = cache.cached_values(STORE, names, _compute, SCHEMA, workers, chunk=128, key="certificate")
    values = dict(out.iter_rows())
    return [values[name] for name in names]
