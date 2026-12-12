"""Parity with frozen 36744 on the 9,212 independent FoldA transfer votes.

Reads the issued physical channels and vote layout only. No truth, eligibility
or decision arrays. Separate from the deployment module.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.v33 import issue_physical as issue
from scripts.v33 import physical_correction as pc
from scripts.v33 import physical_correction_judge as reference

ROOT = Path("data/tmp/v34_issue_physical_20261211")
PHYSICAL = Path("data/tmp/v34_physics_transfer_20261211")
TRANSFER = Path("data/tmp/v34_transfer_20261211")
PHYSICS_SHA = "8e8652b29982bac24e0511f31ff5a4c8c1a9753d97771979dc1d526901708672"
TRANSFER_SHA = "0165946e1283a3770082a9624e8d8c6cd6e5d8d7f836ed72787242e05850a6ff"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs():
    transfer = json.loads(checked(TRANSFER / "receipt.json", TRANSFER_SHA).read_bytes())
    layout = json.loads(checked(PHYSICAL / "receipt.json", PHYSICS_SHA).read_bytes())
    require(
        layout["transfer"] == layout["response"] == TRANSFER_SHA
        and layout["training"] == reference.fit.RECEIPT
        and layout["candidate_order"] == "Ordered candidate columns of transfer rows.npy"
        and tuple(layout["obs_channels"]) == pc.OBS == issue.OBS
        and tuple(layout["global_channels"]) == pc.GLOBAL == issue.GLOBAL,
        "wrong physical projection",
    )

    def load(root, receipt, name):
        path = checked(root / name, receipt["files"][name])
        a = np.load(path, mmap_mode="c", allow_pickle=False)
        require(
            list(a.shape) == receipt["shapes"][name] and str(a.dtype) == receipt["dtypes"][name],
            "wrong array",
        )
        return a

    obs, g = (load(PHYSICAL, layout, k) for k in ("obs.npy", "global.npy"))
    ids, rows, off = (load(TRANSFER, transfer, k) for k in ("scan_ids.npy", "rows.npy", "off.npy"))
    require(
        len(obs) == 355434 and len(g) == len(ids) == 9212 and rows.shape == (9212, 2),
        "changed transfer coverage",
    )
    return obs, g, off, ids, rows


def compare(expected, actual):
    require(actual.keys() == expected.keys(), "wrong arms")
    delta = {}
    for k, v in actual.items():
        require(v.dtype == np.float64 and v.shape == expected[k].shape and np.isfinite(v).all(), "bad margin")
        delta[k] = float(np.abs(v - expected[k]).max(initial=0))
        require(
            delta[k] <= (0.0 if k == "raw" else 1e-12) and np.array_equal(np.sign(v), np.sign(expected[k])),
            f"changed {k}",
        )
    return delta


def reordered(issuer, obs, g, off, predictions):
    rng = np.random.default_rng(36744)
    ids = rng.permutation(len(g))
    lengths = np.diff(off)[ids]
    bounds = np.r_[0, np.cumsum(lengths)]
    index = np.arange(len(obs)) + np.repeat(off[ids] - bounds[:-1], lengths)
    reverse = rng.integers(0, 2, len(ids)).astype(bool)
    a, b = obs[index], g[ids]
    flip = np.repeat(reverse, lengths)
    a[flip] = a[flip, ::-1]
    b[reverse] = b[reverse, ::-1]
    other = issuer.score(a, b, bounds)
    expected = {k: np.where(reverse, -v[ids], v[ids]) for k, v in predictions.items()}
    return compare(expected, other)


def run():
    require(not ROOT.exists(), "already issued")
    path = checked(reference.fit.MODEL, issue.FROZEN)
    model = json.loads(path.read_bytes())
    require(
        model["bindings"] == reference.fit.bindings() and model["bindings"]["forward"] == issue.FORWARD,
        "wrong source",
    )
    obs, g, off, ids, rows = inputs()
    issuer = issue.PhysicalIssuer.load(path)
    portable = issue.PhysicalIssuer(issuer.package)
    started = time.perf_counter()
    issued = portable.score(obs, g, off)
    elapsed = time.perf_counter() - started
    start = time.perf_counter()
    names, x, _, _ = reference.fit.extract(obs, g, off, np.arange(len(g)))
    original = reference.scores_and_removals(model, names, x)
    reference_elapsed = time.perf_counter() - start
    expected = {k: original["drop_unique" if k == "shared" else k] for k in issued}
    check = compare(expected, issued)
    shuffled = reordered(portable, obs, g, off, issued)
    distinct = len(np.unique(np.column_stack((np.repeat(ids, 2), rows.ravel())), axis=0))
    require(distinct == 10749, "different candidate census")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp)
        np.savez(stage / "signed.npz", **issued)
        (stage / "conditional.json").write_bytes(portable.package)
        report = dict(
            schema="casmi.v34.issue-physical.v1",
            predictions=sha(stage / "signed.npz"),
            package=sha(stage / "conditional.json"),
            transfer=TRANSFER_SHA,
            physics=PHYSICS_SHA,
            model=issue.FROZEN,
            code=sha(Path(issue.__file__)),
            issuer=sha(Path(__file__)),
            convention="column0-minus-column1",
            scans=len(ids),
            peaks=len(obs),
            distinct=distinct,
            arms=list(issued),
            max_abs=check,
            reordered_max_abs=shuffled,
            signs_changed=0,
            allow_promotion=False,
        )
        (stage / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        os.rename(stage, ROOT)
    print(report, sha(ROOT / "receipt.json"), elapsed, reference_elapsed, process())


if __name__ == "__main__":
    run()
