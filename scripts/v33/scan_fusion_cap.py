"""Measure extra fragment support at the serving scan limit on the pinned observations."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from casmi import usage
from casmi.v32.input import bag_to_serve_scans, load_test_bags
from casmi.v33.scan_fusion import ScanEvidence, scan_evidence, select_scans
from casmi.v33.serve_pipeline import ServeSpectraPacker
from scripts.v33.scan_fusion_read import INPUTS

CAP = 4


def _covered(ev: ScanEvidence, selected: np.ndarray) -> np.ndarray:
    """Which fragment bins have a selected supporting peak of the same source?"""
    return ev.same_source[:, selected] @ (ev.fragments[selected] > 0)


def _stats(ev: ScanEvidence) -> dict[str, float]:
    count = np.count_nonzero(ev.fragments.any(axis=1))
    if count == 0:
        raise ValueError("No measurable fragment evidence")
    support = {}
    for mode, selected in (
        ("first", np.arange(CAP)),
        ("greedy", select_scans(ev, CAP, primary=0)),
    ):
        seen = _covered(ev, selected)
        omitted = np.ones(len(ev.ce), dtype=bool)
        omitted[selected] = False
        missing = int(len(np.unique(ev.adduct)) - len(np.unique(ev.adduct[selected])))
        support[mode] = float((seen * ev.fragments).sum() / count)
        support[mode + ".omitted_loss"] = float(
            ((~seen[omitted]) * ev.fragments[omitted]).sum() / omitted.sum()
        )
        support[mode + ".lost_adducts"] = missing
        support[mode + ".channels"] = int(ev.same_source[:, selected].any(1).sum())
    cv = 0.0
    for half in (0, 1):
        held = np.arange(ev.full.shape[1]) % 2 == half
        choice = select_scans(ev, CAP, primary=0, visible=~held)
        cv += (_covered(ev, choice)[:, held] * ev.fragments[:, held]).sum() / count
    support["held"] = float(cv)
    for name in ("greedy", "held"):
        support[f"{name}.delta"] = support[name] - support["first"]
    return support


def _measure(path: Path, digest: str, expected: int) -> dict:
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Expected issued raw input")
    bags = load_test_bags(path)
    if len(bags) != expected:
        raise ValueError("Incomplete roster")
    large = [bag_to_serve_scans(b) for b in bags if len(b.scans) > CAP]
    spectra, rows, _, _ = ServeSpectraPacker().pack_chunk(large, max_scans_per_bag=max(map(len, large)))
    metrics = defaultdict(list)
    for ids in rows:
        if len(ids) <= CAP:
            continue
        for name, value in _stats(scan_evidence(spectra, ids)).items():
            metrics[name].append(value)
    result = {"owners": len(metrics["first"]), "rows_over_cap": sum(max(0, len(ids) - CAP) for ids in rows)}
    for key, values in metrics.items():
        result[key] = float(np.mean(values))
        if key.endswith(".delta"):
            val = np.asarray(values)
            result[key + ".half95"] = float(1.96 * np.std(val, ddof=1) / np.sqrt(len(val)))
            result[key + ".sign"] = [int((val > 1e-12).sum()), int((val < -1e-12).sum())]
        elif key.endswith("lost_adducts"):
            result[key + ".sum"] = int(sum(values))
    return result


if __name__ == "__main__":
    with usage.Scope(whole=True) as scope:
        for name, inputs in INPUTS.items():
            print(name, json.dumps(_measure(*inputs), allow_nan=False))
    print(usage.process(), scope.report())
