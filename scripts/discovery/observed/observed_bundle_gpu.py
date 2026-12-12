"""Instrument complete deployment without exposing a comparison until the CSV has closed."""

import functools
import hashlib
import io
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path("data/tmp/discovery_observed_bundle_20261212").resolve()
TEST = Path("data/raw/competition").resolve()
OFFLINE = Path("data/tmp/discovery_observed_transfer_20261212/scores").resolve()


def execute(root, pin, work):
    os.chdir(work)
    start = perf_counter()
    pins = runpy.run_path(str(root / "run.py"))["install"](root, pin, work)
    import torch

    from scripts.discovery import observed_bundle_runtime as serving
    from scripts.discovery import runtime

    torch.cuda.init()
    timing = dict(cold=perf_counter() - start)
    capture = {}
    print("cold", timing, torch.cuda.get_device_name(), flush=True)

    def watch(module, name):
        original = getattr(module, name)

        @functools.wraps(original)
        def audit(*args, **kwargs):
            now = perf_counter()
            value = original(*args, **kwargs)
            torch.cuda.synchronize()
            timing[name] = timing.get(name, 0.0) + perf_counter() - now
            if name == "sweep":
                capture["sweep"] = value[1]
            if name == "order":
                capture["scores"] = hashlib.sha256(args[2]).hexdigest()
                capture["menu"] = value[0]
            if name == "transfer":
                capture["energy"] = value.copy()
            print(name, timing[name], flush=True)
            return value

        setattr(module, name, audit)

    for module, names in (
        (serving, ("bank", "transfer", "project", "select", "fill_short", "read_smiles", "submit")),
        (runtime, ("restore",)),
        (runtime.issue, ("encode", "sweep")),
        (runtime.rank, ("order",)),
    ):
        for name in names:
            watch(module, name)
    output = work / "submission.csv"
    serving.run(
        root,
        pins,
        TEST / "test.parquet",
        output,
        "evidence",
        "joint",
        "cross",
        TEST / "sample_submission.csv",
    )
    torch.cuda.synchronize()
    capture.update(
        timing=timing,
        seconds=perf_counter() - start,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        device=torch.cuda.get_device_name(),
        csv=output.read_bytes(),
    )
    for name, module in sys.modules.items():
        if (
            name.split(".")[0] in {"casmi", "scripts", "polars", "rdkit"}
            and getattr(module, "__file__", None)
            and not Path(module.__file__).resolve().is_relative_to(work)
        ):
            raise ValueError("external module " + name)
    return capture


def compare(capture):
    import numpy as np

    from scripts.discovery import observed_bundle_runtime as serving
    from scripts.discovery.observed_bundle import require, verified

    doc = json.loads(
        verified(OFFLINE / "receipt.json", "834d4d63f0b76ab0f2da8f3ef2705b71235da2032e0a43c87a45de34962f8891")
    )
    with np.load(
        io.BytesIO(verified(OFFLINE / "test.npz", doc["reports"]["test"]["sha256"])), allow_pickle=False
    ) as x:
        frozen = x["cross"][1, -1]
    order = capture.pop("menu")
    m = serving.menu(order, 1)
    fresh = capture.pop("energy")
    csv = capture.pop("csv")
    delta = np.abs(fresh - frozen)
    eq = serving.select(m, fresh) == serving.select(m, frozen)
    capture.update(
        max_abs=float(delta.max()),
        changed=int((delta != 0).sum()),
        same_first=int(eq[:, 0].sum()),
        same_pos=int(eq.sum()),
        sha256=hashlib.sha256(csv).hexdigest(),
    )
    expected = ROOT / "evidence.joint.cross.csv"
    match = csv == verified(expected, "a2663b9a16849a64c1a20027a08d98cedff058d5d3593f089a315527e034c133")
    capture["csv_equal"] = match
    print(json.dumps(capture), flush=True)
    require(
        capture["scores"] == "c51d30f051f3f18ee321e46a8d0ffb733450e2c232503e5c0a5645b49c6aa0c0",
        "changed Structure",
    )
    require(match and eq.all() and delta.max() < 0.00003, "changed joint")
    return capture


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/core/usage.py")
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        stats = compare(execute(ROOT / "bundle", sys.argv[1], Path(tmp)))
    stats.update(scope=scope.report(), usage=usage["process"](), pin=sys.argv[1])
    print(stats["usage"], stats["scope"])
    with (ROOT / "gpu.json").open("x") as stream:
        json.dump(stats, stream, allow_nan=False, indent=2)
