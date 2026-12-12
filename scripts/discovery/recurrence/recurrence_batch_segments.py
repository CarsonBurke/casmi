"""Dense segment addresses over the two useful projections of recurrent witnesses.

Distinct route aliases for one candidate and measured component collapse to
one family. Each observed displacement within that family is one bucket.
Both ids are local to the ordered candidate until offset by its span.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import recurrence_routes_release as rr
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_recurrence_batch_20261212")
PINS = {
    "fit": "1aeb11d3a993c75a2d64b1895068303ee8092bd9fdb09115b257f2c558e68c6c",
    "history": "24db63189c2cf34fc86578e1e78cc741bd1d5da7179be79801506fc5a608a1bd",
    "prospective": "b8a3f3b5d58dfe8a6fd9005089954f558b721ea091fd121c2837ae71b8ab5975",
}


def binding(role):
    return {
        "schema": "casmi.discovery.recurrence.segments.v1",
        "role": role,
        "routes": PINS[role],
        "producer": data.digest(__file__),
        "reader": data.digest(rr.__file__),
    }


@njit(cache=True, nogil=True)
def segments(owner, off, events, axis, support, span, local):
    """One linear scatter, with generation markers for sparse slots."""
    n = np.diff(axis).max()
    seen = np.full((n, 4), -1, np.int32)
    ordinal = np.empty_like(seen)
    count = np.zeros((n, 3), np.int32)
    families = buckets = 0
    span[0, 0] = span[0, 1] = 0
    for v, q in enumerate(owner):
        size = axis[q + 1] - axis[q]
        for p in range(v * 128, (v + 1) * 128):
            f = b = 0
            for j in range(off[p], off[p + 1]):
                group = events[j, 0] + 256 * np.int32(events[j, 1])
                phase = events[j, 5] & 3
                if phase >= 3 or group >= size:
                    raise ValueError("invalid support key")
                if seen[group, 3] != p:
                    seen[group, 3] = p
                    ordinal[group, 3] = f
                    f += 1
                if seen[group, phase] != p:
                    seen[group, phase] = p
                    ordinal[group, phase] = b
                    count[group, phase] += 1
                    b += 1
                local[j] = ordinal[group, 3] + (ordinal[group, phase] << 16)
            families += f
            buckets += b
            if b > 65536 or buckets >= 2**31:
                raise ValueError("segment coordinate overflow")
            span[p + 1, 0] = families
            span[p + 1, 1] = buckets
        if v + 1 == len(owner) or owner[v + 1] != q:
            for i in range(size):
                for k in range(3):
                    if count[i, k] != support[axis[q] + i, k]:
                        raise ValueError("changed distinct support")
                    count[i, k] = 0


def layout(size):
    return {"span": ("<i4", (size["v"] * 128 + 1, 2)), "local": ("<i4", (size["e"],))}


def issue(role):
    proof = binding(role)
    dest = ROOT / role
    require(not dest.exists(), "segments already issued")
    doc, cols = rr.columns(role, PINS[role])
    x = {
        c.path.name: c.read()[0] for c in cols if c.path.name in {"owner", "off", "axis", "events", "support"}
    }
    require(
        x["off"][0] == 0
        and x["off"][-1] == len(x["events"])
        and np.all(x["off"][1:] >= x["off"][:-1])
        and x["owner"][0] == x["axis"][0] == 0
        and x["owner"][-1] + 2 == len(x["axis"])
        and np.all(x["axis"][1:] >= x["axis"][:-1])
        and np.isin(np.diff(x["owner"]), [0, 1]).all()
        and x["axis"][-1] == len(x["support"]),
        "inconsistent recurrent axes",
    )
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)
        fields = layout(doc["size"])
        output = {k: np.memmap(stage / k, d, "w+", shape=s) for k, (d, s) in fields.items()}
        segments(**x, **output)
        span = output["span"]
        require(int(span[-1, 1]) == sum(doc["stats"]["support"]), "different bucket count")
        size = dict(families=int(span[-1, 0]), buckets=int(span[-1, 1]))
        del span, output
        files = {}
        for name in fields:
            path = stage / name
            path.chmod(0o444)
            with path.open("rb", buffering=0) as f:
                files[name] = hashlib.file_digest(f, "sha256").hexdigest()
        require(proof == binding(role), "changed segment implementation")
        receipt = stage / "receipt.json"
        payload = dict(binding=proof, size=doc["size"], totals=size, files=files)
        receipt.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")
        receipt.chmod(0o444)
        pin = data.digest(receipt)
        stage.rename(dest)
    print(role, pin, size, usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        for role in PINS:
            issue(role)
    print(scope.report(), flush=True)
