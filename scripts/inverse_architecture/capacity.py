"""Full fit-capacity population audit of uncapped fragment alternatives (CPU/mlq).

Uses all candidate/acquisition pairs in the first 256 deterministic epoch-0
training plans, not a convenient subsample. It reports pre-collation coverage;
entry/graph packing may subsequently remove some pairs. No GPU is initialized.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

import casmi
from casmi.config import apply_overrides
from casmi.forward.ranking import sha256
from casmi.inverse.annotate import ion_deltas
from casmi.inverse.data import cross_top, spectrum_peaks, spectrum_sizes
from casmi.inverse.fragments import _record_fragments, alternatives
from casmi.inverse.train import (
    ContrastiveBatches,
    InverseTrainConfig,
    MoleculeData,
    fit_capacity,
    group_by_mol,
    usable_spectra,
)
from casmi.spectra import SpectrumStore
from casmi.studies.inverse_architecture_audit import capacity_report

ROOT = Path.cwd().resolve()
SOURCE_ROOT = Path(casmi.__file__).resolve().parents[2]
_AUDIT_SPECTRA = None
_AUDIT_GRAPHS = None


@lru_cache(maxsize=4096)
def cached_fragments(graph_row):
    offset = int(_AUDIT_GRAPHS.off[graph_row])
    return _record_fragments(_AUDIT_GRAPHS.data, offset, 2)


def audit_plan(task):
    index, spec, graph_rows, slots, candidates = task
    mz_array = np.zeros((len(spec), 65), np.float64)
    delta_array = np.empty((len(spec), 2), np.float64)
    n_mz = np.empty(len(spec), np.int64)
    for i, s in enumerate(spec):
        mz, intensity = spectrum_peaks(_AUDIT_SPECTRA, s, 128)
        keep = cross_top(intensity, 64)
        mz = np.r_[_AUDIT_SPECTRA.precursor_mz[s], mz[keep]]
        a = int(_AUDIT_SPECTRA.adduct_id[s])
        delta = ion_deltas(int(_AUDIT_SPECTRA.adducts.charge[a]), _AUDIT_SPECTRA.adducts.carrier_mass[a])
        mz_array[i, :len(mz)] = mz
        delta_array[i] = delta
        n_mz[i] = len(mz)
    unique_rows, pair_mol = np.unique(graph_rows, return_inverse=True)
    fragments = [cached_fragments(int(row)) for row in unique_rows]
    offsets = np.r_[0, np.cumsum([len(part[0]) for part in fragments])].astype(np.int64)
    combined = (offsets, *(np.concatenate([part[j] for part in fragments]) for j in range(3)))
    pair_spec = slots // candidates
    # The one-slot buffer is deliberately tiny: count still reports uncapped
    # full best support, so this does not sample or truncate the capacity audit.
    count = alternatives(combined, pair_mol, pair_spec, mz_array, n_mz, delta_array, 1)["count"]
    results = np.empty((len(graph_rows), 8), np.int64)
    results[:, 0] = index
    results[:, 1] = graph_rows
    results[:, 2] = np.asarray(spec)[pair_spec]
    results[:, 3] = slots % candidates == 0
    results[:, 4] = count.sum(1)
    results[:, 5] = count.max(1)
    results[:, 6] = (count > 1).sum(1)
    results[:, 7] = (count > 0).sum(1)
    return results


def main():
    global _AUDIT_SPECTRA, _AUDIT_GRAPHS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--audit", type=Path, default=ROOT / "data/tmp/inverse_architecture")
    parser.add_argument("--out", type=Path, default=ROOT / "data/tmp/inverse_architecture/training_capacity")
    parser.add_argument("--batches", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--submission-manifest", type=Path)
    args = parser.parse_args()
    if args.submission_manifest:
        submitted = json.loads(args.submission_manifest.read_text())
        for path, expected in submitted["file_sha256"].items():
            if sha256(Path(path)) != expected:
                raise ValueError(f"Queued source or bound input changed: {path}")
    if args.batches < 256:
        raise ValueError("Decisive capacity audit requires at least the complete 256-plan fit population")
    if (args.out / "report.json").exists():
        raise ValueError("Preserve completed capacity audit; choose a new output directory")
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = InverseTrainConfig()
    values = json.loads(args.config.read_text())
    values.pop("shape", None)
    apply_overrides(cfg, values)
    if cfg.max_peaks != 128 or cfg.model.cross_peaks != 64 or cfg.model.fragment_cuts != 2:
        raise ValueError("This capacity protocol is bound to baseline 128/64/two-cut support")
    cfg.splits = str(args.audit / "corrected_splits")
    held = np.load(Path(cfg.splits) / "train_excluded_mols.npy")
    protocol = json.loads((args.audit / "protocol.json").read_text())
    for name, item in protocol["negative_identity_audit"]["corrected_splits"].items():
        if sha256(Path(cfg.splits) / name) != item["sha256"]:
            raise ValueError(f"Prepared corrected split changed: {name}")
    spectra = _AUDIT_SPECTRA = SpectrumStore()
    mols = MoleculeData(held, graphs=True)
    for name, attribute in (("decoys", "decoy_ok"), ("foreign", "foreign_ok"), ("hard", "hard_ok")):
        mask_path = args.audit / f"corrected_negative_exclusions/{name}.npy"
        source = protocol["negative_identity_audit"]["sources"][name]
        if sha256(mask_path) != source["corrected_exclusion_mask"]["sha256"]:
            raise ValueError(f"Prepared corrected negative mask changed: {name}")
        if sha256(ROOT / source["table"]["path"]) != source["table"]["sha256"]:
            raise ValueError(f"Prepared negative table changed: {name}")
        mask = np.load(mask_path)
        eligible = getattr(mols, attribute)
        if len(mask) != len(eligible):
            raise ValueError(f"Corrected negative mask row mismatch: {name}")
        eligible &= ~mask
    _AUDIT_GRAPHS = mols.graphs
    train = usable_spectra(spectra, mols, cfg)
    train[np.isin(spectra.mol_id, held)] = False
    train[np.load(Path(cfg.splits) / "train_excluded_spectra.npy")] = False
    groups = group_by_mol(np.flatnonzero(train), spectra.mol_id)
    libs = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "libs"])
    down = libs.filter(pl.col("libs") == pl.lit(["enveda-180"]))["mol_id"].to_numpy()
    ds = ContrastiveBatches(groups, mols, cfg, cfg.seed, downsampled=down)
    fitted = fit_capacity(ds, lambda ids, drop=None: spectrum_sizes(spectra, ids, cfg.max_peaks, drop), args.batches)
    tasks = []
    candidates = 1 + cfg.decoys + cfg.foreign
    for b in range(min(args.batches, len(ds))):
        _, spec, src, rows, slots, drop = ds.plan(b)
        if drop is not None:
            raise ValueError("This baseline capacity audit requires peak_dropout=0")
        graph_rows = mols._per_source(mols.graph_rows, src, rows)
        tasks.append((b, spec, graph_rows, slots, candidates))
    records = []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        for b, values in enumerate(pool.map(audit_plan, tasks, chunksize=1)):
            records.append(values)
            print(f"capacity plans {b + 1}/{len(tasks)}, pairs={sum(len(v) for v in records)}", flush=True)
    values = np.concatenate(records)
    frame = pl.DataFrame(values, schema=["plan", "graph_row", "spec_id", "positive", "alternatives",
                                        "max_peak_alternatives", "ambiguous_peaks", "matched_peaks"], orient="row")
    path = args.out / "pairs.parquet"
    frame.write_parquet(path)
    report = {"version": 1, "status": "ready", "plans": len(tasks), "training_groups": len(groups),
              "requested_plans": args.batches, "available_full_batches": len(ds),
              "config": asdict(cfg), "config_input": {"path": str(args.config), "sha256": sha256(args.config)},
              "upstream_protocol_sha256": sha256(args.audit / "protocol.json"),
              "fit_capacity": {"entries": fitted[0], "spectrum_rows": fitted[1], "graph_rows": fitted[2]},
              "all": capacity_report(values[:, 4]),
              "positive": capacity_report(values[values[:, 3] == 1, 4]),
              "negative": capacity_report(values[values[:, 3] == 0, 4]),
              "per_peak_max": int(values[:, 5].max()),
              "pairs": {"path": str(path), "sha256": sha256(path)},
              "source_sha256": {str(path.relative_to(SOURCE_ROOT)): sha256(path)
                                for path in sorted((SOURCE_ROOT / "src/casmi").rglob("*.py"))},
              "implementation_sha256": sha256(Path(__file__)),
              "limitations": ["Pre-collation planned support; entry/graph packing may remove pairs.",
                              "First 256 epoch-0 plans bound fit population, not unseen later-epoch tail guarantee.",
                              "Corrected heldout exclusion masks applied identically to planned positives and negatives."]}
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
