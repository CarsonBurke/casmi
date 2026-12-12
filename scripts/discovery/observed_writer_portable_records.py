"""One output string and exact graph per certificate in an isolated deployment cache."""

from __future__ import annotations

import base64

import numpy as np
import polars as pl
from rdkit import Chem

from casmi import cache
from casmi.inverse import completion_raw_export as export
from casmi.inverse import local_contacts
from casmi.structure import certify
from casmi.structure.graph import drawn_graph

SCHEMA = {"literal": pl.String, "atom": pl.Binary, "bond": pl.Binary, "bond_feat": pl.Binary}
MISS = ("", b"", b"", b"")
BOND = (None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)


def _literal(code):
    # Same sanitization and canonical spelling as completion_raw_export.spell.
    # Keep the final parsed molecule. Verify its certificate in batch from the native columns.
    n = int(code[0])
    if n < 1 or n + 1 > len(code):
        raise ValueError("invalid certificate")
    builder = Chem.RWMol()
    for v in code[1 : n + 1].tolist():
        atom = Chem.Atom(v & 255)
        atom.SetFormalCharge(((v >> 8) & 31) - 16)
        atom.SetNumExplicitHs((v >> 13) & 31)
        atom.SetNoImplicit(True)
        builder.AddAtom(atom)
    for entry in code[n + 1 :].tolist():
        uv, b = divmod(entry, certify.BOND_LABELS)
        u, v = divmod(uv, n)
        if not (0 <= u < v < n and 1 <= b <= 4):
            return MISS
        builder.AddBond(u, v, BOND[b])
        if b == 4:
            builder.GetAtomWithIdx(u).SetIsAromatic(True)
            builder.GetAtomWithIdx(v).SetIsAromatic(True)
    mol = builder.GetMol()
    try:
        Chem.SanitizeMol(mol)
        if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
            return MISS
        text = Chem.MolToSmiles(mol, isomericSmiles=False)
        check = Chem.MolFromSmiles(text)
        if check is None or check.GetNumAtoms() != n:
            return MISS
        atoms, bonds, states = drawn_graph(check)
        if len(atoms) != n:
            raise RuntimeError("unsupported canonical graph")
        return text, atoms.tobytes(), bonds.tobytes(), states.tobytes()
    except (RuntimeError, ValueError):
        return MISS


def _compute(keys):
    return [_literal(np.frombuffer(base64.b64decode(key, validate=True), "<i4")) for key in keys]


def _columns(rows):
    out = {"status": np.zeros(len(rows), np.uint8)}
    for j, (key, width, dtype) in enumerate(
        (("atom", 9, np.int8), ("bond", 2, np.uint8), ("bond_feat", 3, np.int8)), start=1
    ):
        if key != "bond_feat":
            offsets = np.zeros(len(rows) + 1, np.int64)
            sizes = np.fromiter((len(row[j]) // width for row in rows), np.int64, count=len(rows))
            np.cumsum(sizes, out=offsets[1:])
            out[key + "_off"] = offsets
        data = b"".join(row[j] for row in rows)
        out[key] = np.frombuffer(data, dtype).reshape(-1, width)
    return out


def read(raw, off, selected, workers):
    if not len(selected):
        return [], _columns([])
    keys = [export.key(raw[off[i] : off[i + 1]]) for i in selected]
    if len(set(keys)) != len(keys):
        raise ValueError("unexpected duplicate selected certificates")
    records = cache.cached_values(
        cache.CACHE / "writer_emission_v1", keys, _compute, SCHEMA, workers, chunk=128, key="certificate"
    )
    lookup = {k: row for k, *row in records.iter_rows()}
    rows = [lookup[k] for k in keys]
    del lookup, keys, records
    # Geometry on an empty graph is undefined. Compare only successful parses.
    valid = np.array([bool(row[0]) for row in rows])
    cols = _columns(rows if valid.all() else [row for row in rows if row[0]])
    verified = local_contacts.verify(
        raw,
        off,
        selected[valid],
        cols["atom_off"],
        cols["atom"],
        cols["bond_off"],
        cols["bond"],
        cols["bond_feat"],
    )
    valid[valid] = verified
    if not verified.all():
        cols = _columns([rows[i] for i in np.flatnonzero(valid)])
    return [row[0] if ok else "" for row, ok in zip(rows, valid, strict=True)], cols
