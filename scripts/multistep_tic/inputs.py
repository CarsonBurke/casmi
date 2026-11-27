"""Bind fixed frontier cases and NP500 controls to their physical stores."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.forward.refit import signed
from casmi.forward.resident_data import sealed_stamp
from casmi.spectra import SpectrumStore
from scripts.frontier_autopsy.physics import CASE_COLUMNS, _geometry
from scripts.modifinder_align.panels import AlignmentPanel, _check, _read_np500, _w1
from scripts.subspec.panels import H1_SPECTRA, _wide_panel

ROOT = Path("tmp/codex_multistep_tic_20261126")
FRONTIER = Path("tmp/codex_frontier_autopsy_20261126/copy-qualified")


@dataclass(frozen=True)
class Lane:
    panel: AlignmentPanel
    pack: PackedStore
    packed: PackedSpectra
    raw: SpectrumStore
    manifest: list[Path]
    arrays: dict


def lanes(data: Path, names: set[str]) -> Iterator[AlignmentPanel]:
    if any(n.startswith("np500") for n in names):
        yield from (p for p in _read_np500(data) if p.name in names)
    if "w1-disjoint" in names:
        yield _w1(data)
    if "h1-k128" in names:
        yield _check(_wide_panel(data, "h1-k128", 154, data / H1_SPECTRA))


def geometry(panel: AlignmentPanel, data: Path) -> Lane:
    pack_path, spec_path, manifest = _geometry(panel, data)
    raw = SpectrumStore(panel.spectra)
    packed = PackedSpectra.load(spec_path)
    if len(raw) != len(packed.kept):
        raise ValueError(f"{panel.name}: raw and packed scans differ")
    arrays = {}
    for kind, root, names in (
        ("molecule", pack_path, ("packed.json", "atom_feat.npy", "bonds.npy", "bond_feat.npy", "frag_cuts.npy",
                                 "frag_cut_bonds.npy", "frag_formula.npy", "formulas.npy", "formula_mass.npy", "status.npy",
                                 "atom_off.npy", "bond_off.npy", "frag_off.npy", "formula_off.npy")),
        ("packed", spec_path, ("mz.npy", "w.npy", "off.npy", "carrier_mass.npy", "precursor_mz.npy")),
        ("raw", panel.spectra, ("mz.npy", "intensity.npy", "peak_off.npy", "meta.parquet")),
    ):
        arrays[kind] = {n: sealed_stamp(root / n) for n in names if (root / n).is_file()}
    previous = data / FRONTIER / f"{panel.name}.json"
    if previous.exists():
        stamp = json.loads(previous.read_text())["config"]["physics_audit"]["array_binding"]
        for name, source in stamp.items():
            path = spec_path / name.removeprefix("packed/") if name.startswith("packed/") else pack_path / name
            if sealed_stamp(path) != source:
                raise ValueError(f"{panel.name}: fragment or observed peak tape changed after the frontier read")
        manifest.append(previous)
    return Lane(panel, PackedStore(pack_path), packed, raw, list(set([*manifest, *panel.inputs])), arrays)


def cases(lane: Lane, data: Path) -> tuple[pl.DataFrame, list[Path]]:
    path = data / FRONTIER / f"{lane.panel.name}.json"
    bound = json.loads(path.read_text())
    pairs = path.with_name(f"{lane.panel.name}-pairs.parquet")
    output = pl.read_parquet(signed(pairs, bound["inputs"]["outputs"][1])).filter(engine="consensus")
    candidates = lane.panel.rows.select("qid", "ik14", "key", "row", "formula", "smiles", "ok", "is_true")
    truth = (
        candidates.filter("is_true").sort("qid", "ok", "ik14", descending=[False, True, False])
        .unique("qid", keep="first").select("qid", t_row="row", t_formula="formula", t_smiles="smiles", t_key="key", t_ok="ok")
    )
    rival = candidates.select("qid", winner_ik14="ik14", winner_key="key", r_row="row", r_formula="formula", r_smiles="smiles", r_ok="ok")
    output = (
        output.join(truth, on="qid", how="left", validate="1:1")
        .join(rival, on=list(CASE_COLUMNS), how="left", validate="1:1")
        .join(lane.panel.queries.select("qid", "family", "spectra", "truth_key"),
              on="qid", how="left", validate="1:1")
        .sort("qid")
    )
    invalid = output.filter(
        pl.any_horizontal(pl.col("t_row", "r_row", "t_formula", "r_formula", "spectra", "truth_key").is_null())
        | ~pl.col("t_ok") | ~pl.col("r_ok") | (pl.col("t_key") != pl.col("truth_key"))
        | (pl.col("winner_key") == pl.col("truth_key"))
        | ((pl.col("t_formula") == pl.col("r_formula")) != pl.col("same_formula"))
        | (pl.col("physics_status") != "ok")
    )
    if invalid.height:
        raise ValueError(f"{lane.panel.name}: selected pairs do not reproduce both physical endpoints")
    return output, [path, pairs]


def pack_counts(pack: PackedStore, rows: np.ndarray) -> dict:
    rows = np.unique(rows)
    status = pack.status[rows]
    return {
        "distinct_drawings": len(rows),
        "packed_status": {int(k): int(n) for k, n in zip(*np.unique(status, return_counts=True), strict=True)},
        "formulas": int(np.diff(pack.formula_off)[rows].sum()),
        "fragments": int(np.diff(pack.frag_off)[rows].sum()),
        "max_fragments": int(np.diff(pack.frag_off)[rows].max(initial=0)),
    }
