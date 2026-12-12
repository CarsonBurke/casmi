"""Physically addressed paired controls for a fixed, label-free projection."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import prospective_event_loss as incidence
from scripts.discovery.prospective_frame import require, sha

ROOT = Path("data/tmp/discovery_prospective_contrast_20261212")
OUT = ROOT / "controls"
REAL = "f400ba9a788c0b12a5804edcbe76b031deabd1738f083a8658312b7d4cc1a722"
OFFSET = 0.0112334


def binding():
    return dict(
        **incidence.prior.DENY,
        actual=REAL,
        source=sha(__file__),
        offset=OFFSET,
        role="descriptive public projection only",
        measure=incidence.provenance(),
    )


def support():
    root = incidence.ROOT
    require(sha(root / "receipt.json") == REAL, "wrong event inventory")
    doc = json.loads((root / "receipt.json").read_bytes())
    path = root / "support.npy"
    require(sha(path) == doc["support"] and doc["binding"] == incidence.provenance(), "stale incidence")
    z = np.load(path, mmap_mode="r", allow_pickle=False)
    require(z.shape == (4376, 128, 2, 12) and z.dtype == np.uint8, "incorrect visible support")
    return z


def eligible(mz, pmz, d):
    return (mz - d > 0) & (mz + d <= pmz - 0.55)


def shift(plan, t, b, d):
    """Keep precisely the same exposure and address, altering m/z before rounding."""
    ids = plan.occurrences
    mz = b.mz[ids]
    source = np.searchsorted(t.peaks[1:], ids, side="right")
    precursor = b.precursor_mz[source]
    keep = (ids >= 0) & eligible(mz, precursor, abs(d))
    moved = plan.measured.copy()
    moved[:, :, 0][keep] = (mz[keep] + d).astype(np.float32)
    moved[:, :, 1][keep] = (precursor[keep] - mz[keep] - d).astype(np.float32)
    require(
        np.array_equal(moved[:, :, 2:], plan.measured[:, :, 2:])
        and np.array_equal(moved[~keep], plan.measured[~keep]),
        "cross-branch perturbation",
    )
    return replace(plan, measured=moved), keep


def run(scope):
    ROOT.mkdir(exist_ok=True)
    require(not OUT.exists(), "already measured")
    proof = binding()
    real = support()
    x, b, t = incidence.measurements()
    v, two, _ = incidence.drawings(x)
    axis = incidence.pages.pages.plan(v, b, t)
    require(len(real) == len(x) + len(axis.occurrences), "unaligned control pages")
    audit = {}
    files = {}
    with TemporaryDirectory(dir=ROOT) as d:
        target = Path(d) / "out"
        target.mkdir()
        ok = None
        for key, delta in [("positive", OFFSET), ("negative", -OFFSET)]:
            shifted, keep = shift(axis, t, b, delta)
            require(ok is None or np.array_equal(ok, keep), "asymmetric support")
            ok = keep
            table, count, stats = incidence.masks(v, two, shifted, t)
            require(np.array_equal(table[: len(x)], real[: len(x)]), "different original measurements")
            active = np.packbits(keep, axis=1, bitorder="little")[:, None, None, :]
            require(not np.any((table[len(x) :] ^ real[len(x) :]) & ~active), "unmoved evidence changed")
            path = target / (key + ".npy")
            np.save(path, table[len(x) :], allow_pickle=False)
            files[key] = sha(path)
            audit[key] = dict(events=count.tolist(), **stats)
            del table
            print("Control", key, audit[key], flush=True)
        np.save(target / "eligible.npy", ok, allow_pickle=False)
        files["eligible"] = sha(target / "eligible.npy")
        require(proof == binding() and not OUT.exists() and not OUT.is_symlink(), "source changed")
        doc = dict(
            binding=proof,
            files=files,
            audit=audit,
            eligible=int(ok.sum()),
            process=usage.process(),
            scope=scope.report(),
        )
        (target / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        target.rename(OUT)
    print(sha(OUT / "receipt.json"), doc["eligible"], doc["process"], doc["scope"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
