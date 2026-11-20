"""Verify the files handed to a bootstrap against the mining producers' own content receipts."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from casmi.receipt import file_digest


def validate_producers(
    bags_path: Path,
    observations_paths: Sequence[Path],
    binding_paths: Sequence[Path],
    excluded_keys_path: Path,
    excluded_spectra_path: Path,
) -> list[dict]:
    """Return each producer receipt in observation-file order, independent of file names.

    Every producer must bind its own observations to the exact admitted bags and excluded keys.
    The bag producer additionally certifies the acquired scan exclusions. Any other producer
    declaring scan exclusions must agree. Upstream archive/checkpoint receipts stay intact.
    """
    if not observations_paths or len(observations_paths) != len(binding_paths):
        raise ValueError("bootstrap needs one producer receipt per observation file")
    common = {"bags": file_digest(bags_path), "excluded_keys": file_digest(excluded_keys_path)}
    scans = file_digest(excluded_spectra_path)
    digests = [file_digest(p) for p in observations_paths]
    if len({d["sha256"] for d in digests}) != len(digests):
        raise ValueError("duplicate bootstrap observation file")
    by_digest = {}
    scan_policy = False
    for path in binding_paths:
        receipt = json.loads(Path(path).read_text())
        outputs = receipt.get("outputs") if isinstance(receipt, dict) else None
        if not isinstance(outputs, dict):
            raise ValueError(f"producer {path} must certify its outputs")
        for name, actual in common.items():
            if outputs.get(name) != actual:
                raise ValueError(f"bootstrap {name} differs from producer {path}")
        if "excluded_spectra" in outputs:
            if outputs["excluded_spectra"] != scans:
                raise ValueError(f"bootstrap excluded_spectra differs from producer {path}")
            scan_policy = True
        observation = outputs.get("observations")
        if observation not in digests or observation["sha256"] in by_digest:
            raise ValueError(f"producer {path} does not certify a distinct supplied observation file")
        by_digest[observation["sha256"]] = receipt
    if not scan_policy:
        raise ValueError("bootstrap excluded_spectra is missing a producer receipt")
    return [by_digest[d["sha256"]] for d in digests]
