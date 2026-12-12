"""Freeze the full 39743 tail events before measuring within-support residuals.

Only test input measurements and their issued physical menus are accepted.
Derived arrays remain bound to the entire projection and cannot be used for
fitting or adaptive changes to the deployed scores.
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import prospective_contrast_audit as audit
from scripts.discovery.prospective_frame import require, sha

inc = audit.incidence
PIN = "70214976d4b56f69c855c077fae315874ff5fa622a22ce9edda8ad12188dc74b"
ROOT = Path("data/tmp/discovery_prospective_precision_20261212")
OUT = ROOT / "events"
KINDS = ("k1", "k2")
KEYS = ("off", "hits", "isotope")


def binding():
    return dict(
        **inc.prior.DENY,
        role="public 400 tail events only",
        operator=sha(__file__),
        projection=PIN,
        inputs=audit.binding(),
    )


def arrays():
    require(
        sha(audit.OUT) == PIN and json.loads(audit.OUT.read_bytes())["binding"] == audit.binding(),
        "earlier read changed",
    )
    reference = audit.shadow.support()
    panel, batch, tail = inc.measurements()
    v, two, groups = inc.drawings(panel)
    axis = inc.pages.pages.plan(v, batch, tail)
    require(len(reference) == len(panel) + len(axis.occurrences), "unaligned physical address")
    return reference, v, two, groups, axis, tail, batch


def description(axis):
    costs = json.loads((inc.ROOT / "receipt.json").read_bytes())["cost"]
    spec = inc.pages.layout(
        costs["virtual_base"], costs["virtual_extra"], axis.index.shape[1], *costs["appended"]
    )
    return {p + "_" + k: spec[p + "_" + k] for p in KINDS for k in KEYS}


def assign(target, v, two, axis, reference, t):
    records = inc.pages.records(v, t, axis)
    shapes = description(axis)
    data = {
        key: np.memmap(target / key, dtype=dtype, shape=shape, mode="w+")
        for key, (dtype, shape) in shapes.items()
    }
    n = len(v.source.index)
    h = np.zeros_like(reference[n:], subok=False)
    active = np.zeros(h.shape[:2], np.uint8)
    width = axis.index.shape[1]
    pos = [0, 0]
    start = process_time()
    for s, first, second, _ in inc.pages._parts(v, two, axis, records):
        for j, (offsets, hits, label) in enumerate((first, second)):
            k = KINDS[j]
            lo = pos[j]
            hi = lo + len(hits)
            require(lo == data[k + "_off"][s.start * width], "broken offsets")
            data[k + "_off"][s.start * width : s.stop * width + 1] = offsets + lo
            data[k + "_hits"][lo:hi] = hits
            data[k + "_isotope"][lo:hi] = label
            inc._pack(h, active, axis.index[s], axis.origin[s], v.position, axis.page[s], offsets, hits, j)
            pos[j] = hi
        if s.start == 0:
            print("Initial inventory", s.stop, pos, process_time() - start, usage.process(), flush=True)
    require(
        active.all()
        and np.array_equal(h, reference[n:])
        and all(pos[j] == len(data[k + "_hits"]) for j, k in enumerate(KINDS)),
        "prior incidence not reproduced",
    )
    for array in data.values():
        array.flush()
    return dict(files={key: sha(target / key) for key in shapes}, events=pos, sizes=shapes)


def load(pin, axis):
    path = OUT / "receipt.json"
    require(sha(path) == pin, "different incremental ledger")
    doc = json.loads(path.read_bytes())
    spec = description(axis)
    require(
        doc["binding"] == binding() and doc["sizes"] == json.loads(json.dumps(spec)), "wrong event schema"
    )
    arrays = {}
    for key, (dtype, shape) in spec.items():
        path = OUT / key
        require(sha(path) == doc["files"][key], "changed route values")
        arrays[key] = np.memmap(path, dtype=dtype, shape=shape, mode="r")
    return tuple(SimpleNamespace(**{part: arrays[p + "_" + part] for part in KEYS}) for p in KINDS)


def run(scope):
    ROOT.mkdir(exist_ok=True)
    proof = binding()
    require(not OUT.exists(), "already issued")
    reference, v, two, _, axis, t, _ = arrays()
    with TemporaryDirectory(dir=ROOT) as d:
        tmp = Path(d) / "events"
        tmp.mkdir()
        result = assign(tmp, v, two, axis, reference, t)
        doc = dict(binding=proof, **result, process=usage.process(), scope=scope.report())
        (tmp / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        require(not OUT.exists() and not OUT.is_symlink() and proof == binding(), "changed namespace")
        tmp.rename(OUT)
    print(sha(OUT / "receipt.json"), doc["events"], doc["process"], doc["scope"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
