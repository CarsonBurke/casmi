"""Storage bound for peak-local state; no answer or candidate identities opened."""

import json
from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery.refit_model_data import digest, require

ROOT = Path("data/tmp/discovery_peak_graph_competition_20261212")
PINS = {
    "fit": "60d222672c809ec0dca7cfb461a801bfb7d5c837ac8711977221f93bc007da5f",
    "held": "15311f5a69ae3c27c02337172e9974c150d62ecc35b00361e4081ca71e213a61",
}


def counts():
    for name, pin in PINS.items():
        path = ROOT / f"{name}.json"
        require(digest(path) == pin, "changed mark receipt")
        for role, report in json.loads(path.read_bytes())["values"].items():
            path = ROOT / f"{role}.f16"
            require(digest(path) == report["digest"], "changed signals")
            x = np.memmap(path, mode="r", dtype="<u2", shape=tuple(report["shape"]))
            n = np.concatenate([np.count_nonzero(x[j : j + 512], axis=(1, 2)) for j in range(0, len(x), 512)])
            print(role, n.sum(), n.min(), n.max(), np.quantile(n, [0.25, 0.5, 0.75, 0.99]))


if __name__ == "__main__":
    with usage.Scope() as scope:
        counts()
    print(scope.report(), usage.process())
