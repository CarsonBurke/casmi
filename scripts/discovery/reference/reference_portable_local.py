"""Isolated cold mount and API check on the permitted visible input only."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

PIN = "cc79258bace01b92a872231c954dfc711578da5ba04618a4d61dfdfd1747059b"
ROOT = Path("data/tmp/discovery_reference_portable_20261212")
TEST = Path("data/raw/competition/test.parquet")
TEST_SHA = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"


def mounted():
    import importlib

    path = ROOT / "portable"
    if hashlib.sha256((path / "reference.json").read_bytes()).hexdigest() != PIN:
        raise ValueError("unknown package")
    sys.path.insert(0, str(path.resolve()))
    try:
        measured = importlib.import_module("measured")
    finally:
        sys.path.pop(0)
    if Path(measured.__file__).resolve().parent != (path / "measured").resolve():
        raise ValueError("wrong package import")
    return measured, measured.load(path, PIN)


def profile():
    start = perf_counter()
    if hashlib.sha256(TEST.read_bytes()).hexdigest() != TEST_SHA:
        raise ValueError("changed visible fixture")
    model, assets = mounted()
    opened = perf_counter()
    evidence = model.inspect(assets, TEST)
    done = perf_counter()
    if len(evidence.ids) != 400 or any(
        name.startswith(("scripts.discovery", "casmi.")) for name in sys.modules
    ):
        raise ValueError("unexpected project dependency or wrong fixture")
    # Import resource metering only after standalone execution has returned.
    import numpy as np

    from casmi import usage

    m = evidence.measurements
    report = dict(
        pin=PIN,
        n=len(m.ids),
        pairs=int(m.pairs.sum()),
        measurements=int(m.measurements.sum()),
        contacts=int(m.removed.sum()),
        direct=int(m.direct.sum()),
        entropy=int(m.entropy.sum()),
        vetoed_queries=int((m.removed > 0).sum()),
        keys=len(m.key),
        with_evidence=int(np.isfinite(evidence.raw.total).sum()),
        first=float(opened - start),
        score=float(done - opened),
        usage=usage.process(),
        admitted={
            name: int((getattr(evidence, name).total > np.log(24.0)).sum()) for name in ("raw", "safe")
        },
    )
    print(report, flush=True)
    with (ROOT / "visible.json").open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    profile()
