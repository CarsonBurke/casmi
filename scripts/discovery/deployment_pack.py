"""Detach approved acquisition spans, retaining traceability only in a custody sibling."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl

from casmi import chem
from scripts.discovery import deployment_inputs as reader
from scripts.discovery import external_prior as base
from scripts.discovery import external_prior_copy as guard
from scripts.discovery import external_prior_family as family
from scripts.discovery import panel_spectra
from scripts.discovery.prospective_frame import require, sha

PINS = {**guard.physical.PHYSICAL, "ce": family.ancestry.PINS[base.LIB / "ce.npy"]}


def layout(scan, physical, keys, vectors, component):
    require(
        scan.shape == physical.shape
        and len(scan)
        and (scan[1:] > scan[:-1]).all()
        and (physical < len(keys)).all()
        and (physical >= 0).all(),
        "invalid approved roster",
    )
    _, first, ix, count = np.unique(
        keys[physical], return_index=True, return_inverse=True, return_counts=True
    )
    parent = physical[first]
    require(
        np.array_equal(vectors[parent[ix]], vectors[physical])
        and np.array_equal(component[parent[ix]], component[physical]),
        "unresolved identity or composition",
    )
    # Obscure source and metric-key sorting with a deterministic permutation
    # unrelated to chemistry, based solely on the first physical ordinal.
    permutation = np.argsort(scan[first].astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15), kind="stable")
    rank = np.argsort(permutation)[ix]
    order = np.argsort(rank, kind="stable")
    begin = np.r_[np.int64(0), np.cumsum(count[permutation], dtype=np.int64)]
    require(np.array_equal(order[begin[:-1]], first[permutation]), "inconsistent source order")
    return order, begin, parent[permutation], vectors[parent[permutation]]


@nb.njit(cache=True)
def _copy(start, offset, x, y, mz, intensity):
    # A ragged gather in native order without a 64-bit index per peak.
    for i in range(len(start)):
        s = start[i]
        for k in range(offset[i], offset[i + 1]):
            mz[k] = x[s]
            intensity[k] = y[s]
            s += 1


def write(path, array):
    with path.open("xb") as f:
        np.ascontiguousarray(array).tofile(f)
    return sha(path)


def project(folder, frame, vectors, keys, components, quorum):
    require(len(frame) == quorum["scans"], "missing admitted measurement")
    meta = pl.read_parquet(
        base.LIB / "meta.parquet",
        columns=["mol_id", "adduct_id", "lib_id", "domain_id", "precursor_mz", "spec_id"],
    )
    original = frame["scan"].to_numpy()
    acquisition = meta[original]
    require(acquisition["mol_id"].equals(frame["mol_id"]), "misaligned scan owners")
    selected = frame.hstack(acquisition.drop("mol_id"))
    vocab = tuple((base.LIB / "adducts.txt").read_text().splitlines())
    require(
        len(vocab) == len(set(vocab)) == 22
        and (selected["adduct_id"] >= 0).all()
        and selected["adduct_id"].max() < len(vocab)
        and pl.Series(vocab).gather(selected["adduct_id"]).equals(selected["adduct"])
        and np.array_equal(
            guard.match.modes(selected["mode"]),
            np.where(selected["adduct"].str.ends_with("+").to_numpy(), 1, -1),
        ),
        "unresolved polarity or adduct",
    )
    order, owners, parent, formula = layout(
        original,
        selected["mol_id"].to_numpy(),
        keys,
        vectors,
        components,
    )
    ordered = selected[order]
    physical = ordered["scan"].to_numpy()
    source = guard.physical._arrays(base.LIB, PINS)
    require(source.ce.shape == (base.N, 6) and len(source.mz) == len(source.intensity), "wrong recordings")
    native, spans = panel_spectra._coordinates(selected, source.peak_off, len(source.mz))
    lengths = ordered["n_peaks"].to_numpy()
    peak_off = np.r_[np.int64(0), lengths.cumsum(dtype=np.int64)]
    shape = len(parent), len(frame), int(peak_off[-1])
    require(len(parent) == quorum["keys"], "wrong metric projection")
    checks = reader.geometry(*shape)
    folder.mkdir()
    measurements = folder / "measurements"
    measurements.mkdir()
    provenance = folder / "provenance"
    provenance.mkdir()
    arrays = dict(
        formula=formula,
        owner_offsets=owners,
        peak_off=peak_off,
        adduct_id=ordered["adduct_id"].to_numpy(),
        precursor_mz=ordered["precursor_mz"].to_numpy(),
        ce=source.ce[physical],
    )
    files = {}
    for name, arr in arrays.items():
        dtype, size = checks[name]
        require(arr.dtype == np.dtype(dtype) and arr.shape == size, "wrong observation type")
        files[name] = write(measurements / name, arr)
    mz = np.memmap(measurements / "mz", mode="w+", dtype="<f8", shape=(shape[2],))
    power = np.memmap(measurements / "intensity", mode="w+", dtype="<f4", shape=(shape[2],))
    _copy(native[order], peak_off, source.mz, source.intensity, mz, power)
    mz.flush()
    power.flush()
    del mz, power
    files.update({k: sha(measurements / k) for k in ("mz", "intensity")})
    require(checks.keys() == files.keys(), "incomplete acquisition")
    ordered.write_parquet(provenance / "origin.parquet")
    return (
        dict(
            schema=reader.SCHEMA,
            policy=reader.ROLE,
            elements=list(chem.ELEMENTS),
            adducts=list(vocab),
            files=files,
            geometry=shape,
            producer=sha(__file__),
            reader=sha(reader.__file__),
        ),
        dict(
            role="custody",
            allow_training=False,
            allow_evaluation=False,
            allow_promotion=False,
            spans=spans,
            physical=PINS,
            origin=sha(provenance / "origin.parquet"),
            owners=base.digest(parent),
            producer=sha(__file__),
        ),
    )


def record(path, doc):
    raw = (json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with (Path(path) / "receipt.json").open("xb") as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()
