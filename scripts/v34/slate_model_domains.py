"""Apply the frozen physical slate model on corrected instrument rows only."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi.disk import clone
from casmi.usage import Scope, process
from scripts.v33 import issue_physical as physical
from scripts.v34 import slate_model
from scripts.v34 import slate_model_issue as original
from scripts.v34 import slate_physics_domains as domains
from scripts.v34.slate_physics import digest, receipt, require

PARENT = "0f796d600748992ae7da0bcb582f2b93f623cb30d84fa8c6cc9745b9890a1dbc"
OUTPUT = original.OUTPUT.with_name("model_domains")


def update(issuer, d, evidence, changed, arrays):
    """Project only contiguous runs of affected scans, preserving edge and node indices."""
    ids, rows, off = d["scan_ids"], d["rows"], d["off"]
    require(
        changed.ndim == 1
        and changed.dtype == np.bool_
        and np.array_equal(np.unique(ids), np.arange(len(changed)))
        and ((ids[1:] > ids[:-1]) | ((ids[1:] == ids[:-1]) & (rows[1:] > rows[:-1]))).all(),
        "unexpected acquisition or drawing order",
    )
    size = np.bincount(ids)
    node = np.r_[0, size.cumsum()]
    pair = np.r_[0, (size * (size - 1) // 2).cumsum()]
    raw, z, edges = (arrays[k] for k in ("forward.npy", "basis.npy", "edges.npy"))
    require(
        raw.shape == (node[-1],)
        and z.shape == (node[-1], len(issuer.names))
        and edges.shape == (pair[-1],)
        and raw.dtype == z.dtype == edges.dtype == np.float64
        and off.shape == (node[-1] + 1,)
        and off[0] == 0
        and off[-1] == len(evidence["obs"])
        and evidence["global"].shape == (node[-1], 4),
        "mismatched basis axes",
    )
    runs = np.flatnonzero(np.diff(np.r_[False, changed, False])).reshape(-1, 2)
    for s, t in runs:
        a, b = node[s], node[t]
        raw[a:b], z[a:b] = slate_model.basis(
            issuer,
            ids[a:b],
            rows[a:b],
            off[a : b + 1] - off[a],
            evidence["obs"][off[a] : off[b]],
            evidence["global"][a:b],
            margins=np.asarray(edges[pair[s] : pair[t]]),
        )
    values = slate_model.readout(issuer, raw, z)
    scores = {k: slate_model.aggregate(v, d["slot_off"], d["slot_instance"]) for k, v in values.items()}
    slot = slate_model.aggregate(changed[ids].astype(float), d["slot_off"], d["slot_instance"]) > 0
    report = dict(
        scans=int(changed.sum()),
        instances=int(size[changed].sum()),
        edges=int(np.diff(pair)[changed].sum()),
        slots=int(slot.sum()),
    )
    require(np.isfinite(edges).all(), "invalid conditional margins")
    return scores, slot, report


def authenticated_parent(slots):
    parent = receipt(original.OUTPUT, PARENT)
    require(
        parent["projection"] == original.PROJECTION
        and parent["slots"] == slots
        and parent["schema"] == original.SCHEMA
        and parent["physics"] == domains.PARENT
        and parent["calibration"] == physical.PACKAGE
        and parent["code"] == digest(Path(original.__file__))
        and parent["sources"]["slate_model.py"] == digest(Path(slate_model.__file__))
        and parent["sources"]["issue_physical.py"] == digest(Path(physical.__file__)),
        "changed control model",
    )
    return parent


def issue(physics_sha):
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with Scope() as scope, TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        d, slots = original.axes()
        parent = authenticated_parent(slots)
        evidence = domains.load(physics_sha, original.PROJECTION)
        changed = np.asarray(receipt(domains.ROOT, physics_sha)["domain_id"]) != 0
        issuer = physical.PhysicalIssuer.load(original.CALIBRATION)
        stage = Path(tmp) / "publish"
        stage.mkdir()
        arrays = {}
        for name, sha in parent["files"].items():
            clone(original.OUTPUT / name, stage / name)
            require(digest(stage / name) == sha, f"changed parent {name}")
            arrays[name] = np.load(stage / name, allow_pickle=False, mmap_mode="r+")
        scores, affected, report = update(issuer, d, evidence, changed, arrays)
        source = original.OUTPUT / "scores.npz"
        require(digest(source) == parent["predictions"], "changed original predictions")
        with np.load(source, allow_pickle=False) as control:
            report["changes"] = {}
            for k, v in scores.items():
                before = control[k]
                require(
                    np.array_equal(v[~affected], before[~affected], equal_nan=True), "unaffected slot changed"
                )
                delta = np.abs(v[affected] - before[affected])
                report["changes"][k] = dict(
                    changed=int((delta > 1e-11).sum()),
                    mean_abs=float(delta.mean()),
                    max_abs=float(delta.max()),
                )
        np.savez(stage / "scores.npz", **scores)
        result = dict(parent)
        result.update(
            parent=PARENT,
            physics=physics_sha,
            code=digest(Path(__file__)),
            sources={
                **parent["sources"],
                "slate_model_issue.py": parent["code"],
                "slate_physics_domains.py": digest(Path(domains.__file__)),
            },
            updated=report,
            predictions=digest(stage / "scores.npz"),
            files={name: digest(stage / name) for name in arrays},
            usage=process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        os.rename(stage, OUTPUT)
    print(json.dumps({"sha": digest(OUTPUT / "receipt.json"), **result}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physics-sha", required=True, help="Instrument-corrected physical receipt SHA-256")
    issue(parser.parse_args().physics_sha)
