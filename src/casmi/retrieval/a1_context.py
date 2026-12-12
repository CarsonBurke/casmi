"""Versioned source flags and six log-count priors for whole-catalogue candidates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

A1_CONTEXT = "a1-counts-v1"
_COLUMNS = [
    "pc_literature",
    "pc_synonyms",
    "pc_patents",
    "pc_n_cids",
    "coconut_organisms",
    "lotus_organisms",
]
# Both the original index and the staged Kaggle assets were checked in job
# 36384. The shipped prior has no embedded keys or sidecar on Kaggle. Bind the
# array and its exact row identities together, even when a sidecar is present.
_N_ROWS = 90_821_723
_SHA256 = {
    "a1_priors_u8.npy": "73064c7aea8e9291409d22864a5db14a91890a9eba92dd1bd1b6df6babea6cfc",
    "flags.npy": "c73c5272175a52d0c54cd4ef1e6ff79a2b324b8e2c691e314b09fc081cebe495",
    "ik14.npy": "d9d07a5bb8f6f3d26c253647f7ab7405618e12509df278008e81fbf2d8568741",
    "np_likeness.npy": "d3a623ff3ffa50987734db902ab4a418b1b1f4463a01438d21034b21994ac562",
}
# casmi.e2s.isomers source bits. Keep its offline store builder out of the serving bundle.
_PUBCHEM, _COCONUT, _LOTUS = 1, 2, 4


def check_context(value: str | None) -> None:
    if value is not None and value != A1_CONTEXT:
        raise ValueError(f"Unknown A1 context policy {value!r}")


def load_np_likeness(index: Path, priors: Path | None) -> np.ndarray:
    """Validate the original, unmasked row space once before applying any exclusions."""
    if priors is None:
        raise ValueError(f"{A1_CONTEXT} requires A1 priors")
    sidecar = priors.with_name("a1_priors_meta.json")
    if sidecar.exists():
        meta = json.loads(sidecar.read_bytes())
        if (
            meta.get("format") != "casmi_a1_priors_u8_v1"
            or meta.get("columns") != _COLUMNS
            or meta.get("log_max") != 15.0
            or meta.get("n_rows") != _N_ROWS
            or meta.get("zero_pc_sids_verified") is not True
        ):
            raise ValueError("Unexpected A1 schema")
    for name, expected in _SHA256.items():
        path = priors if name == "a1_priors_u8.npy" else index / name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"{A1_CONTEXT} source or row order mismatch for {name}")
    return np.load(index / "np_likeness.npy", mmap_mode="r")


def populate(rows: list[dict], db) -> None:
    """Gather the same physical columns for selected declared and alternative precursors."""
    ids = np.fromiter((row["_isomer_row"] for row in rows), dtype=np.int64, count=len(rows))
    flags = db.flags[ids]
    npl = db.np_likeness[ids]
    if np.isinf(npl).any():
        raise ValueError("Infinite NP likeness")
    # The archives contain no cross-source organism identifiers. This is
    # summed abundance support, as in build_v31_full_slates, not unique taxa.
    literature, synonyms, patents, cids, coconut, lotus = db._u8_to_count[db.a1_u8[ids]].T
    for i, row in enumerate(rows):
        sources = int(flags[i])
        row.update(
            np_likeness=0.0 if np.isnan(npl[i]) else float(npl[i]),
            in_pubchem=float(bool(sources & _PUBCHEM)),
            in_coconut=float(bool(sources & _COCONUT)),
            in_lotus=float(bool(sources & _LOTUS)),
            in_coconut_or_lotus=float(
                bool(sources & (_COCONUT | _LOTUS)) or bool(row["in_coconut_or_lotus"])
            ),
            pc_lit=float(literature[i]),
            synonyms=float(synonyms[i]),
            n_cids=float(cids[i]),
            patents=float(patents[i]),
            organism_count=float(coconut[i] + lotus[i]),
        )
