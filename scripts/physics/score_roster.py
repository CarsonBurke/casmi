"""Prepare and score the c2-rank roster in bounded physical-view shards.

Preparation is CPU only. The score stage loads the two frozen assignment heads,
runs on GPU and writes directly to c2-rank's external-arm directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.cache import random_access, read_ahead
from casmi.e2s.explain import CONTACT_WIDTH, PEAK_WIDTH, FragmentExplanation, PeakExplanationHead, scan_peaks
from casmi.e2s.kpack import PackedSpectra, ranges
from casmi.forward.spectrum_subset import SpectrumSubset
from casmi.molstore import MolStore, mol_cache
from casmi.receipt import file_digest
from casmi.spectra import CORPUS
from scripts.physics.export_arm import arm_scores

ARMS = ("physics", "sham")
STRUCTURE_COLUMNS = (
    ("formulas", "formula_off"), ("formula_mass", "formula_off"),
    ("atom_feat", "atom_off"), ("bonds", "bond_off"),
    ("frag_formula", "frag_off"), ("frag_cuts", "frag_off"), ("frag_cut_bonds", "frag_off"),
)


def physical_requests(roster):
    return (roster.lazy().filter(pl.col("fragment_status") == 0)
            .select("row", spectrum_row="spectrum_rows").explode("spectrum_row", empty_as_null=False)
            .drop_nulls().unique().sort("row", "spectrum_row").collect())


def shard_bounds(length, peak_budget):
    """Pack consecutive nonempty scans under the peak budget, without dropping a scan."""
    if peak_budget < 1 or (length < 1).any() or (length > peak_budget).any():
        raise ValueError("Each requested scan must have 1 to peak_budget nonprecursor peaks")
    off = np.r_[0, np.cumsum(length)]
    start = 0
    while start < len(length):
        end = np.searchsorted(off, off[start] + peak_budget, side="right") - 1
        yield start, end
        start = end


def prepare(roster_path, out, peak_budget):
    roster = pl.read_parquet(roster_path, columns=["row", "spectrum_rows", "fragment_status"])
    original = json.loads(roster_path.with_name("usage.json").read_text())
    cache = mol_cache()
    if (original["fragment_cache"], original["cache_generation"]) != (cache.root.name, cache.generation()):
        raise ValueError("The roster's shared fragment basis changed. Rebind the roster before preparation.")
    store = MolStore(cache)
    for name, _ in STRUCTURE_COLUMNS:
        random_access(store._mapped[name])
    physical = physical_requests(roster)
    if physical.is_empty():
        raise ValueError("The roster has no complete physical fragment requests")
    ids, scan_index = np.unique(physical["spectrum_row"].to_numpy(), return_inverse=True)
    path = CORPUS / "spectra_store"
    vocab_hash = hashlib.sha256((path / "adducts.txt").read_bytes()).hexdigest()
    spectra = SpectrumSubset(path, ids, expected_vocabulary_sha256=vocab_hash)
    known = np.flatnonzero(spectra.adduct_id >= 0)
    known = known[np.abs(spectra.adducts.charge[spectra.adduct_id[known]]) == 1]
    packed = PackedSpectra.build(spectra, known)
    mz, query, weight = zip(*(scan_peaks(packed, i) for i in range(len(ids))), strict=True)
    length = np.array([len(x) for x in mz])
    valid = packed.kept & np.array([len(w) > 0 and np.isfinite(w).all() for w in weight])
    keep = valid[scan_index]
    n_unsupported = int((~keep).sum())
    physical = physical.filter(pl.Series(keep))
    scan_index = scan_index[keep]
    rows = physical["row"].to_numpy()
    if not len(rows):
        raise ValueError("No complete physical drawing/scan requests")
    if (store.status[rows] != 0).any():
        raise ValueError("A frozen roster row no longer has a complete fragment record")
    query_data = np.concatenate([np.column_stack((q, w)).astype(np.float16) for q, w in zip(query, weight, strict=True)])
    scan_off = np.r_[0, np.cumsum(length)]
    np.save(out / "query.npy", query_data)
    np.save(out / "scan_off.npy", scan_off)
    np.save(out / "scan_index.npy", scan_index)
    physical.write_parquet(out / "requests.parquet")
    last_draw, explanation = -1, None
    shards = []
    boundaries = list(shard_bounds(length[scan_index], peak_budget))

    def prefetch(start, end):
        draws = np.unique(rows[start:end])
        for column, offset in STRUCTURE_COLUMNS:
            off = getattr(store, offset)
            read_ahead(store._mapped[column], off[draws], off[draws + 1])

    prefetch(*boundaries[0])
    for number, (start, end) in enumerate(boundaries):
        if number + 1 < len(boundaries):
            prefetch(*boundaries[number + 1])
        rel_off = np.r_[0, np.cumsum(length[scan_index[start:end]])]
        relations = np.empty((rel_off[-1], CONTACT_WIDTH), dtype=np.float16)
        for i in range(start, end):
            row, s = rows[i], scan_index[i]
            if row != last_draw:
                explanation = FragmentExplanation(store, row)
                last_draw = row
            result = explanation.match(mz[s], packed.precursor_mz[s], packed.charge[s],
                                       packed.carrier_mass[s], packed.carrier_h[s], packed.adduct_id[s])
            relations[rel_off[i - start]:rel_off[i - start + 1]] = result
        np.save(out / f"contact-{number:05d}.npy", relations)
        shards.append([start, end, int(rel_off[-1])])
    return {
        "roster": file_digest(roster_path), "fragment_cache": cache.root.name, "cache_generation": cache.generation(),
        "vocabulary_sha256": vocab_hash, "requests": file_digest(out / "requests.parquet"),
        "scanned_views": len(physical), "unsupported_views": n_unsupported, "shards": shards,
    }


def score(pack, weights, roster, arms, *, measured_control=False):
    import torch

    prep = json.loads((pack / "prepare.json").read_text())
    training = json.loads((weights / "usage.json").read_text())
    own_trained = training.get("training") == "own-spectrum writes"
    if not own_trained and not measured_control:
        raise ValueError("Placement scoring requires a fitted own-spectrum-negative arm")
    if own_trained and measured_control:
        raise ValueError("The measured-control flag requires weights from the assignment-only fit")
    if prep["roster"] != file_digest(roster) or prep["requests"] != file_digest(pack / "requests.parquet"):
        raise ValueError("The prepared physical requests do not match the roster")
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    heads = []
    for name in ARMS:
        head = PeakExplanationHead()
        head.load_state_dict(torch.load(weights / f"{name}.pt", map_location="cpu", weights_only=True))
        heads.append(head.to(device).eval())
    query = torch.from_numpy(np.load(pack / "query.npy")).to(device)
    offsets = np.load(pack / "scan_off.npy")
    scan_index = np.load(pack / "scan_index.npy")
    values = np.empty((prep["scanned_views"], len(ARMS)), np.float32)
    with torch.inference_mode():
        for i, (start, end, n_peaks) in enumerate(prep["shards"]):
            data = np.load(pack / f"contact-{i:05d}.npy")
            if data.shape != (n_peaks, CONTACT_WIDTH):
                raise ValueError("Incomplete relation shard")
            q, n = ranges(offsets, scan_index[start:end])
            owner = np.repeat(np.arange(end - start), n)
            cursor = np.cumsum(n) - n
            rotated = cursor[owner] + (np.arange(len(q)) - cursor[owner] + n[owner] // 2) % n[owner]
            rel = torch.from_numpy(data).to(device).float()
            peaks = query[torch.from_numpy(q.astype(np.int32)).to(device)].float()
            own = torch.from_numpy(owner).to(device)
            result = torch.stack([
                heads[0](peaks[:, :PEAK_WIDTH], rel, peaks[:, PEAK_WIDTH], own, end - start),
                heads[1](peaks[:, :PEAK_WIDTH], rel[torch.from_numpy(rotated.astype(np.int32)).to(device)],
                         peaks[:, PEAK_WIDTH], own, end - start),
            ], dim=1)
            values[start:end] = result.cpu().numpy()
    physical = pl.read_parquet(pack / "requests.parquet").with_columns(
        pl.Series(name, values[:, i]) for i, name in enumerate(ARMS))
    candidates = pl.read_parquet(roster, columns=["qid", "drawing_id", "row", "spectrum_rows", "fragment_status"])
    candidates = candidates.with_columns(pl.when(pl.col("fragment_status") == 0).then("row").alias("row"))
    for name in ARMS:
        result = arm_scores(candidates, physical, name)
        label = f"{name}_measured_control" if measured_control else name
        result.select("qid", "drawing_id", "score").write_parquet(arms / f"{label}.parquet")
    return {"scores": len(physical), "peak_device_gib": torch.cuda.max_memory_allocated() / 2**30,
            "weights": {name: file_digest(weights / f"{name}.pt") for name in ARMS},
            "pack": file_digest(pack / "prepare.json"), "training": file_digest(weights / "usage.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("roster", type=Path)
    prep.add_argument("pack", type=Path)
    prep.add_argument("--shard-peaks", type=int, default=262144)
    run = sub.add_parser("score")
    for name in ("pack", "weights", "roster", "arms"):
        run.add_argument(name, type=Path)
    run.add_argument("--measured-control", action="store_true", help="Export assignment-only controls under separate arm names")
    args = parser.parse_args()
    out = args.pack if args.mode == "prepare" else args.arms
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "prepare" and any(out.iterdir()):
        parser.error("prepare requires an empty output directory")
    with usage.Scope() as scope:
        report = (prepare(args.roster, out, args.shard_peaks) if args.mode == "prepare"
                  else score(args.pack, args.weights, args.roster, out, measured_control=args.measured_control))
    report.update(scope=scope.report(), main=usage.process())
    # Completion receipt is outside arms/ so the c2-rank parquet glob only sees model outputs.
    if args.mode == "prepare":
        receipt = out / "prepare.json"
    else:
        label = "physics_measured_control_scores" if args.measured_control else "physics_scores"
        receipt = out.parent / f"{label}.json"
    receipt.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
