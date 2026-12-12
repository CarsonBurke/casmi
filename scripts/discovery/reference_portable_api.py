"""Public measured-ion API. The caller supplies an unmodified candidate bank and decision energies."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.discovery import reference_portable_runtime as runtime


def load(root, pin):
    root = Path(root)
    raw = (root / "reference.json").read_bytes()
    runtime.require(hashlib.sha256(raw).hexdigest() == pin, "wrong reference package")
    doc = json.loads(raw)
    runtime.require(
        doc["schema"] == "measured.public.1" and doc["law"] == runtime.digest(root / "law.npz"),
        "invalid measured model",
    )
    for filename, value in doc["module"].items():
        runtime.require(runtime.digest(root / "measured" / filename) == value, "changed inference code")
    with np.load(root / "law.npz", allow_pickle=False) as f:
        law = SimpleNamespace(**dict(f))
    runtime.require(
        law.weight.shape == (36,)
        and np.isfinite(law.weight).all()
        and law.off[0] == 0
        and law.off[-1] == len(law.values)
        and len(law.off) == len(law.cuts) + 2
        and (np.diff(law.off) > 0).all(),
        "invalid calibration bins",
    )
    index = runtime.load_index(root / "index", doc["index"])
    return SimpleNamespace(index=index, law=law)


def inspect(assets, test):
    q = runtime.observations(test)
    table = runtime.measure(assets.index, q)
    base = runtime.scores(table, assets.law.weight)
    safe = runtime.constrained(table, base, assets.law)
    return SimpleNamespace(
        measurements=table, raw=base, safe=safe, ids=table.ids, keys=assets.index.key[table.key]
    )


def attach(assets, table, bank):
    slots = runtime.address(assets.index, table.measurements, bank)
    return SimpleNamespace(**vars(table), edges=slots)


def build(root, pin, bank, grid, test):
    """Open and attach without a model import. Grid coordinates are verified by the bank itself."""
    del grid
    assets = load(root, pin)
    return attach(assets, inspect(assets, test), bank)


def apply(table, chosen, energy, *, prior=0.04, calibrated=True):
    """Return additive energies for any physically addressed readout, including K2."""
    visible = table.safe if calibrated else table.raw
    return runtime.increment(table.measurements, visible, table.edges, chosen, energy, prior)
