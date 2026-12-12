"""Measure label-free compression and movement on the released v8 observation axis."""

from __future__ import annotations

import hashlib
import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import common_e, uniform_spelling
from scripts.discovery import rival_ions as ions
from scripts.v35 import common_forward

NATIVE = "fa6c32786fac5e2382060c31311d3e5e04e9f3c33f98c6a604714c54b66cace2"


def inputs():
    d, sp = common_forward.load(ions.FORWARD)
    raw = common_e.load(NATIVE)
    formula = uniform_spelling._base().formula
    return SimpleNamespace(owner=d["owner"], start=d["start"]), dict(formula=formula), raw, d, sp


def stdev(values, menu):
    counts = np.bincount(menu.owner)
    centered = values - (np.add.reduceat(values, menu.start, axis=0) / counts[:, None])[menu.owner]
    return np.sqrt(np.mean(centered**2, axis=0))


if __name__ == "__main__":
    with usage.Scope() as scope:
        a = perf_counter()
        data = inputs()
        b = perf_counter()
        values, names = ions.transform(*data)
        c = perf_counter()
        sd = stdev(values, data[0])
    print(
        json.dumps(
            dict(
                load=b - a,
                compute=c - b,
                sd=dict(zip(names, sd, strict=True)),
                digest=hashlib.sha256(values).hexdigest(),
                process=usage.process(),
                scope=scope.report(),
            )
        )
    )
