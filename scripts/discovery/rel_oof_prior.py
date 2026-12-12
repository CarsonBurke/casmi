"""Recover integer counts independently from the OOF checkpoints' smoothed priors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from scripts.discovery import fit_projection, rel_oof
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "b79804b49111dd485c4960a86c0fdc8a4e547fa35b2930ac7b3ccc2097e1f94f"


def counts(bits, mask):
    matches = np.zeros(bits.shape[1] * 8, dtype=np.int64)
    for start in range(0, len(bits), 2048):
        sl = slice(start, start + 2048)
        packed = bits[sl][mask[sl]]
        matches += np.unpackbits(packed, axis=1, bitorder="big").sum(axis=0, dtype=np.int64)
    return matches


def verify():
    doc = read_receipt(rel_oof.ROOT / "fit.json", PIN)
    x = fit_projection.load()
    complete = fit_projection.fit_rows()
    routed = np.full(len(x.bits), 255, dtype=np.uint8)
    results = []
    total = counts(x.bits, np.ones(len(x.bits), bool))
    for i, fit in enumerate(doc["fits"]):
        artifact = Path(fit["parent"]["artifact"])
        rows = np.fromfile(artifact.parent / "fit.u32", dtype="<u4").reshape(-1, 2)
        owners = np.unique(rows[:, 1])
        keep = np.isin(x.spectra.owners, owners)
        require(
            keep.sum() == len(owners)
            and np.array_equal(complete[np.isin(complete[:, 1], owners)], rows)
            and (routed[~keep] == 255).all()
            and data.sha(rows) == fit["binding"]["pairs"]
            and data.digest(artifact) == fit["weights"],
            "crossing or altered complement",
        )
        routed[~keep] = i
        prior = torch.load(artifact, map_location="cpu", weights_only=True, mmap=True)["structure"]["prior"]
        odds = prior.numpy().astype(np.float64)
        recovered = (len(owners) + 1) / (1 + np.exp(-odds)) - 0.5
        expected = counts(x.bits, keep)
        error = float(np.abs(recovered - expected).max())
        require(np.array_equal(np.rint(recovered), expected), "prior encoded nonlocal counts")
        results.append(
            dict(
                n=len(owners),
                coordinates=len(expected),
                max_error=error,
                disagree_opposite=int((expected != total - expected).sum()),
            )
        )
    require(data.sha(routed) == doc["contract"]["routes"], "wrong opposite scoring role")
    return results


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = verify()
    print(json.dumps(dict(checks=report, process=usage.process(), scope=scope.report()), allow_nan=False))
