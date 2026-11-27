"""Measured support by structural cut order on the exact fixed Forward pair tapes."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.forward.data import I_H, I_O, MATCH_ABS, MATCH_PPM, N_LOSS, item_table
from casmi.forward.resident_data import sealed_stamp
from scripts.frontier_autopsy.physics import TIGHT_ABS, TIGHT_PPM, _support

NAME = "tmp/path_ion_fit_20261126"
SCORES = "tmp/forward_v31_20261126/peak-mono-scores"
PAIRS = ("bag_id", "qid")
STRUCTURE = ("max_cut", "deep_formula_frac", "nested_formula_frac")
TIC = ("deep_tic", "threecut_tic", "nested_deep_tic")
BOND_RADIX = np.int64(32769)


@njit(cache=True)
def _bond_key(bonds, row, depth, omit):
    """Pack one or two active cut IDs into a collision-free exact key."""
    first, second = np.int64(-1), np.int64(-1)
    for i in range(depth):
        if i == omit:
            continue
        if first < 0:
            first = bonds[row, i]
        else:
            second = bonds[row, i]
    if second < 0:
        return first + 1
    return min(first, second) + 1 + BOND_RADIX * (max(first, second) + 1)


@njit(cache=True)
def _nested(lo, hi, cuts, bonds):
    """Reachable through nested one-bond steps that retain all prior cut bonds."""
    reached = cuts == 1
    for depth in (2, 3):
        parents = np.flatnonzero(reached & (cuts == depth - 1))
        if not len(parents):
            continue
        keys = np.empty(len(parents), np.int64)
        for i, row in enumerate(parents):
            keys[i] = _bond_key(bonds, row, depth - 1, -1)
        order = np.argsort(keys)
        keys = keys[order]
        parents = parents[order]
        for child in np.flatnonzero(cuts == depth):
            for omit in range(depth):
                key = _bond_key(bonds, child, depth, omit)
                start = np.searchsorted(keys, key, side="left")
                end = np.searchsorted(keys, key, side="right")
                for parent in parents[start:end]:
                    if ((lo[parent] & lo[child]) == lo[child]
                            and (hi[parent] & hi[child]) == hi[child]
                            and (lo[parent] != lo[child] or hi[parent] != hi[child])):
                        reached[child] = True
                        break
                if reached[child]:
                    break
    return reached & (cuts >= 2)


def _metadata(data, panel, inputs):
    path = data / NAME / ("eval" if panel == "w1" else "eval-bounded") / panel
    marker_path = data / SCORES / f"{panel}.json"
    release = json.loads((data / SCORES / "scores.json").read_text())
    marker = json.loads(marker_path.read_text())
    if receipt.file_digest(marker_path) != release["panels"][panel] or (
        receipt.file_digest(path / "manifest.json") != marker["binding"]["stage"]
    ):
        raise ValueError(f"{panel}: held likelihood stage changed")
    meta = json.loads((path / "manifest.json").read_text())
    pack, = (Path(k) for k in meta["bindings"] if k.endswith("/packed/packed.json"))
    evidence, = (Path(k) for k in meta["bindings"] if k.endswith("/evidence.json"))
    for file in (pack, evidence):
        if receipt.file_digest(file) != meta["bindings"][str(file)]:
            raise ValueError(f"{panel}: packed graph or evidence changed")
    # The read-view pack shares the original graph arrays. Check exactly the
    # stamped arrays consumed below, preserving the historical row ordinals.
    graph = json.loads(evidence.read_text())
    graph_path = Path(graph["table"]) / "packed"
    graph_names = ("frag_off.npy", "formula_off.npy", "formula_mass.npy", "formulas.npy",
                   "frag_formula.npy", "frag_lo.npy", "frag_hi.npy", "frag_cuts.npy", "frag_cut_bonds.npy")
    for name in graph_names:
        stamp = graph["table_files"].get(f"packed/{name}")
        if stamp is not None and (sealed_stamp(graph_path / name) != stamp
                                  or (graph_path / name).resolve() != (pack.parent / name).resolve()):
            raise ValueError(f"{panel}: packed graph array changed: {name}")
    spec = Path(meta["spectra"])
    for name in ("off", "mz", "w", "kept", "charge", "precursor_mz", "carrier_mass", "carrier_h"):
        file = f"{name}.npy"
        if sealed_stamp(spec / file) != meta["spectra_stamps"][file]:
            raise ValueError(f"{panel}: packed acquisition array changed: {name}")
    for file in ("rows.parquet", "bags.parquet"):
        if sealed_stamp(path / file) != meta["outputs"][file]:
            raise ValueError(f"{panel}: packed identity table changed: {file}")
    if inputs is not None:
        for file in (marker_path, path / "manifest.json", pack, evidence):
            inputs.bind(file)
    return path, PackedStore(pack.parent), PackedSpectra.load(spec)


def _verify_identity(path, selected):
    endpoints = pl.concat([
        selected.select(*PAIRS, pl.col(f"{role}_row").alias("row"), pl.col(f"{role}_ik14").alias("ik14"))
        for role in ("truth", "rival")
    ]).unique()
    cols = (*PAIRS, "row", "ik14")
    rows = pl.scan_parquet(path / "rows.parquet").select(cols)
    if endpoints.lazy().join(rows.cast(endpoints.schema), on=list(cols), how="anti").collect().height:
        raise ValueError(f"{path.name}: fixed pair includes a candidate outside its signed drawing rows")
    source = pl.read_parquet(path / "bags.parquet", columns=[*PAIRS, "spectra"])
    bags = selected.select(*PAIRS, "spectra").unique()
    if bags.join(source.cast(bags.schema), on=[*PAIRS, "spectra"], how="anti").height:
        raise ValueError(f"{path.name}: fixed pair includes scans outside its signed acquisition bag")


def _fragment_profile(pack, row):
    formula, mass = pack.formula_table(row)
    lo, hi, cuts, cut_bonds, ids = pack.fragments(row)
    if len(formula) == 0 or len(cuts) == 0 or not np.all((ids >= 0) & (ids < len(formula))):
        raise ValueError(f"unsupported fragment/formula row: {pack.path}, {row}")
    if not np.all((cuts >= 0) & (cuts <= 3)):
        raise ValueError(f"packed cut count is beyond the native table cap: {pack.path}, {row}")
    depth = np.full(len(formula), 4, np.int8)
    np.minimum.at(depth, ids, cuts)
    if (depth == 4).any():
        raise ValueError(f"unused formula in the packed geometry: {pack.path}, {row}")
    flags = np.zeros(len(depth), dtype=np.bool_)
    if np.any(depth >= 2):
        reachable = _nested(lo, hi, cuts, cut_bonds)
        np.logical_or.at(flags, ids, reachable & (cuts == depth[ids]))
    summary = (int(cuts.max()), float((depth >= 2).mean()), float(flags.mean()))
    return formula, mass, depth, flags, summary


def _lattice(profile, charge, carrier_mass, carrier_h):
    formula, mass, depth, nested, _ = profile
    mz, valid = item_table(mass, formula[:, I_H], formula[:, I_O], charge, carrier_mass, carrier_h, N_LOSS - 1)
    return tuple(np.unique(mz[valid & selected[:, None]]) for selected in (
        np.ones(len(depth), dtype=np.bool_), depth <= 1, depth <= 2, nested,
    ))


def _scan(spectra, scan):
    if not spectra.kept[scan] or abs(spectra.charge[scan]) != 1:
        return None
    precursor = float(spectra.precursor_mz[scan])
    if not np.isfinite(precursor) or precursor <= 1:
        return None
    lo, hi = spectra.off[scan:scan + 2]
    mz, weight = spectra.mz[lo:hi], spectra.w[lo:hi]
    product = (mz > 1) & (mz < precursor - max(precursor * MATCH_PPM * 1e-6, MATCH_ABS)) & (weight > 0)
    if not product.any():
        return None
    linear = weight[product].astype(np.float64) ** 2
    carrier = float(spectra.carrier_mass[scan])
    condition = (int(spectra.charge[scan]), None if np.isnan(carrier) else carrier, int(spectra.carrier_h[scan]))
    return mz[product], linear / linear.sum(), precursor, condition


def _peak_min_cut(lattice, scan):
    mz, weight, precursor, _ = scan
    occupied, low, through_two, nested = (
        _support(ions, mz, precursor, TIGHT_PPM, TIGHT_ABS) for ions in lattice
    )
    deep = occupied & ~low
    return weight @ np.stack((deep, occupied & ~through_two, deep & nested), axis=1)


def add(frame, data=Path("data"), *, inputs=None):
    """Append exact fixed-pair geometry; abstain on absent measured product scans."""
    rows = frame.with_row_index("_cut_order")
    result = [None] * len(rows)
    for panel, in rows.select("panel").unique().iter_rows():
        selected = rows.filter(panel=panel)
        path, pack, spectra = _metadata(Path(data), panel, inputs)
        _verify_identity(path, selected)
        available = selected.select("truth_row", "rival_row").to_numpy()
        profiles = {row: _fragment_profile(pack, row) for row in np.unique(available)}
        scans = {s: _scan(spectra, s) for s in selected["spectra"].explode().unique().to_list()}

        @lru_cache(maxsize=96)
        def lattice(row, charge, carrier_mass, carrier_h, profiles=profiles):
            return _lattice(profiles[row], charge, np.nan if carrier_mass is None else carrier_mass, carrier_h)

        for cell, t, r, ids in selected.select("_cut_order", "truth_row", "rival_row", "spectra").iter_rows():
            active = [scans[s] for s in ids if scans[s] is not None]
            stats = {"geom_scans": len(active)}
            for side, row in (("truth", t), ("rival", r)):
                stats.update((f"{side}_{name}", val) for name, val in zip(STRUCTURE, profiles[row][-1], strict=True))
                values = np.mean([_peak_min_cut(lattice(row, *scan[-1]), scan) for scan in active], axis=0) if active else (
                    None, None, None,
                )
                stats.update((f"{side}_{name}", val) for name, val in zip(TIC, values, strict=True))
            result[cell] = stats
        lattice.cache_clear()
    return frame.hstack(pl.DataFrame(result, infer_schema_length=None))
