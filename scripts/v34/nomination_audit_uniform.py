"""Test the measured-weight signature control under uniform graph scheduling, no learned scores."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.v34 import nomination_audit as audit
from scripts.v34 import nomination_audit_replay as replay
from scripts.v34 import nomination_audit_weight as weights

PRIOR = "72bfea4429ecc3d95d31bac7a1535f45b6b28e9498e15dafa871f4b1d4c4d56b"
GRID = {
    "fit": "016779078d797e14abd91d26dd9d70cf68aa8566daa7fcdb818a59ec3cf74e4a",
    "held": "c803065d25ab3f39a9a60bb64c9da108f39ac8b944888fd40dfc5dd8a799a698",
}


def diagnostic(data, tags):
    start, off = data["start"], data["ion_off"]
    size = np.diff(start)
    owners = np.repeat(np.arange(len(size)), size)
    target = owners == data["candidate"]
    freq, common = weights.weight_counts(start, off, data["obs"][:, 7])
    shared, _ = weights.weight_counts(start, off, common)
    require(np.array_equal(shared, size[owners]), "weight replacement failed")
    outcomes = replay.payoffs(start, target, freq.astype(float))
    control = replay.payoffs(start, target, shared.astype(float))
    multi = size >= 4
    require(np.any(multi) and len(size) == len(tags), "population mismatch")
    report = {"multi": int(multi.sum()), "different": int((multi & (size != freq[target])).sum())}
    for j, key in enumerate(("rr", "top1")):
        a, b = outcomes[multi, j], control[multi, j]
        report[key] = dict(
            mode=float(a.mean()), uniform=float(b.mean()), **weights.summarize(a - b, tags[multi])
        )
    return report


def main():
    from scripts.v34 import nomination, nomination_grid, nomination_hold_grid
    from scripts.v35 import provenance

    dest = audit.ROOT / "uniform.json"
    require(not dest.exists(), "uniform already audited")
    with usage.Scope() as scope:
        prior = json.loads(checked(audit.ROOT / "weights.json", PRIOR).read_bytes())
        checked(Path(weights.__file__), prior["source"]["sha256"])
        pairs = pl.read_parquet(checked(nomination.PAIR_PATH, audit.COHORT))
        output = {}
        for role, sha in GRID.items():
            root = {"fit": nomination_grid.ROOT, "held": nomination_hold_grid.ROOT}[role]
            proof = json.loads(checked(root / "receipt.json", replay.GRIDS[role]).read_bytes())
            parent = proof["arrays"] if role == "fit" else proof["identity"]["axes"]
            data = provenance.load(role, sha)
            selected = pairs.filter((pl.col("fold") == 0) == (role == "held"))
            tags = np.repeat(selected["component"].to_numpy(), 2)
            for k, fields in (("scans", ("s", "t")), ("rows", ("row_x", "row_y"))):
                axis = selected.select(*fields).to_numpy().ravel().astype(np.int64)
                require(replay.digest(axis) == parent[k], "different owners")
            for k in ("start", "candidate", "ion_off"):
                require(replay.digest(data[k]) == parent[k], f"different {k}")
            report = diagnostic(data, tags)
            for key in ("rr", "top1"):
                require(abs(report[key]["uniform"] - prior[role][key]["uniform"]) < 1e-13, "changed baseline")
                report[key]["mixed"] = prior[role][key]["mode"]
            output[role] = report
            del data
    output.update(
        grids=GRID,
        prior=PRIOR,
        process=usage.process(),
        scope=scope.report(),
        sources={
            Path(p).name: receipt.file_digest(Path(p))
            for p in (__file__, provenance.__file__, weights.__file__, replay.__file__)
        },
    )
    receipt.write(dest, output)
    print(receipt.file_digest(dest), output)


if __name__ == "__main__":
    main()
