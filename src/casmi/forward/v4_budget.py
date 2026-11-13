"""CPU-only bounds for complete, identity-frozen atomic v4 groups."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from casmi.chem import ELEMENT_INDEX
from casmi.forward.data import ITEMS, N_LOSS, Collator, item_table
from casmi.forward.v4_data import TrainingData
from casmi.molstore import mol_cache
from casmi.receipt import file_digest

ROOT = Path(__file__).resolve().parents[3]
TARGET_RULE = "gaussian_observed_v2"


def verify_inventory_origin(manifest_path: Path, source_archive: Path | None = None) -> dict:
    """Keep old biological inputs bound while explicitly verifying archived code.

    Only an exact archived source can explain a changed live producer. This does
    not mutate, relabel or run the old producer; the resulting v2 packing manifest
    must bind the current producer separately.
    """
    manifest = json.loads(manifest_path.read_text())
    archive = json.loads(source_archive.read_text()) if source_archive is not None else {}
    for name, expected in manifest["inputs"].items():
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        if file_digest(path) != expected:
            raise ValueError(f"frozen biological input changed: {name}")
    parent = Path(manifest["parent"])
    parent = parent if parent.is_absolute() else ROOT / parent
    if file_digest(parent)["sha256"] != manifest["parent_sha256"]:
        raise ValueError("origin parent checkpoint changed")
    for name, expected in manifest["source_hashes"].items():
        path = ROOT / name
        if file_digest(path)["sha256"] == expected:
            continue
        entry = archive.get(name)
        if not entry or entry["sha256"] != expected:
            raise ValueError(f"changed origin producer needs its explicit source archive: {name}")
        saved = Path(entry["archive"])
        saved = saved if saved.is_absolute() else ROOT / saved
        if file_digest(saved)["sha256"] != expected:
            raise ValueError(f"archived origin producer changed: {name}")
    if mol_cache().generation() != manifest["cache_generation"]:
        raise ValueError("origin molecular-cache identity changed")
    return manifest


def gaussian_cell_bound(sigma, width: float = .01, cutoff: float = 8.) -> np.ndarray:
    """A length L interval intersects at most ceil(L/width)+1 fixed-grid cells."""
    if width <= 0 or cutoff <= 0 or np.any(np.asarray(sigma) < 0):
        raise ValueError("invalid Gaussian grid geometry")
    return np.ceil(2 * cutoff * np.asarray(sigma) / width).astype(np.int64) + 1


def inventory_atomic_cap(manifest_path: Path, out: Path, *, candidate_cap: int = 8_000_000,
                         seconds: float = 90., source_archive: Path | None = None) -> dict:
    """Certify all acquisitions, refining only groups whose coarse bound is large.

    The proposal was first written in the preserved
    data/tmp/forward_v4_20261107/atomic_budget_inventory.py script; its queued
    invocation was held before execution. This public implementation uses those
    same bounds, and reports bind their own exact source.
    """
    if candidate_cap <= 0 or seconds <= 0:
        raise ValueError("capacity and operational duration must be positive")
    started = time.monotonic()
    verify_inventory_origin(manifest_path, source_archive)
    data = TrainingData(manifest_path, allow_unready=True)
    reference = {k: np.asarray(v) for k, v in data.manifest["measurement_reference"].items()}
    sp, store = data.spectra, data.store
    sigma_ppm, sigma_abs = np.exp(reference["log_sigma_ppm"]), float(np.exp(reference["log_sigma_abs"]))
    formula_count = np.diff(store.formula_off)[data.molecules].sum(1)
    acquisition_counts = np.array([len(a) for a in data.acquisitions])
    owner_index = np.repeat(np.arange(len(data.owners)), acquisition_counts)
    acquisitions = np.concatenate(data.acquisitions)
    precursor = sp.precursor_mz[acquisitions]
    maximum_item = precursor + np.maximum(30e-6 * precursor, .003)
    sigmas = np.sqrt((maximum_item * sigma_ppm[sp.domain_id[acquisitions]] * 1e-6) ** 2 + sigma_abs ** 2)
    max_sigma, max_precursor, max_sigma_ppm = (np.zeros(len(data.owners)) for _ in range(3))
    np.maximum.at(max_sigma, owner_index, sigmas)
    np.maximum.at(max_precursor, owner_index, precursor)
    np.maximum.at(max_sigma_ppm, owner_index, sigma_ppm[sp.domain_id[acquisitions]])
    coarse = ITEMS * formula_count * gaussian_cell_bound(max_sigma)
    upper = coarse.copy()
    todo = np.flatnonzero(coarse > candidate_cap)
    todo = todo[np.argsort(-coarse[todo], kind="stable")]
    carrier_h = Collator(sp, None).carrier_h
    refined = []
    checkpoint = out.with_suffix(".npz")
    binding = json.dumps({"manifest": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                          "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          "source_archive": file_digest(source_archive) if source_archive else None,
                          "target_rule": TARGET_RULE}, sort_keys=True)
    if checkpoint.exists():
        prior = np.load(checkpoint)
        if (str(prior["binding"]) != binding or not np.array_equal(prior["owners"], data.owners)
                or not np.array_equal(prior["coarse"], coarse)):
            raise ValueError("atomic inventory source/roster/calibration changed; use a new output prefix")
        upper, refined = prior["upper"], prior["refined"].tolist()
    done = set(refined)
    for i in todo:
        if int(i) in done:
            continue
        if time.monotonic() - started >= seconds:
            break
        bound = 0
        for adduct in np.unique(sp.adduct_id[data.acquisitions[i]]):
            per_adduct = 0
            for molecule in data.molecules[i]:
                formula, mass = store.formula_table(int(molecule))
                mz, valid = item_table(mass, formula[:, ELEMENT_INDEX["H"]], formula[:, ELEMENT_INDEX["O"]],
                                       int(sp.adducts.charge[adduct]), float(sp.adducts.carrier_mass[adduct]),
                                       int(carrier_h[adduct]), N_LOSS - 1)
                valid &= mz <= max_precursor[i] + max(30e-6 * max_precursor[i], .003)
                sigma = np.sqrt((mz[valid] * max_sigma_ppm[i] * 1e-6) ** 2 + sigma_abs ** 2)
                per_adduct += int(gaussian_cell_bound(sigma).sum())
            bound = max(bound, per_adduct)
        # Combining max precursor/domain from different acquisitions can loosen
        # the second bound. Both remain valid, so their minimum is also valid.
        upper[i] = min(bound, int(coarse[i]))
        refined.append(int(i))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(checkpoint, owners=data.owners, coarse=coarse, upper=upper,
             refined=np.asarray(refined, np.int64), binding=binding)
    done = set(refined)
    remaining = [int(i) for i in todo if int(i) not in done]
    worst = np.argsort(-upper, kind="stable")[:20]
    bin_bound = 4 * np.ceil((max_precursor + 2) / .01).astype(np.int64)
    report = {"owners": len(data.owners), "acquisitions": len(acquisitions), "candidate_edge_cap": candidate_cap,
              "coarse_refinement_candidates": len(todo), "refined": len(refined), "remaining": len(remaining),
              "guaranteed_edge_upper_bound": int(upper.max()),
              "guaranteed_atomic_bin_upper_bound": int(bin_bound.max()),
              "candidate_cap_certified": bool(upper.max() <= candidate_cap), "refinement_complete": not remaining,
              "grid_width": .01, "cutoff_sigma": 8., "binding": json.loads(binding),
              "target_rule": TARGET_RULE,
              "scope": "All eligible acquisitions, not only epoch0; conservative owner max-domain/precursor bounds. No Gaussian probability buffers or neural execution.",
              "elapsed_seconds": time.monotonic() - started,
              "worst": [{"owner": int(data.owners[i]), "formula_rows": int(formula_count[i]),
                         "coarse": int(coarse[i]), "upper": int(upper[i]), "refined": int(i) in done,
                         "max_precursor": float(max_precursor[i])} for i in worst]}
    out.write_text(json.dumps(report, indent=2) + "\n")
    return report
