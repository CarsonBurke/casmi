"""Simulate only the replaceable CPU decision on untouched, restored competition placeholders."""

from __future__ import annotations

import hashlib
import io
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

BASE = runpy.run_path("scripts/discovery/observed/observed_product_mount.py")
DELTA = runpy.run_path("scripts/discovery/observed/observed_reprice_delta.py")
ROOT = Path("data/tmp/discovery_observed_reprice_20261212").resolve()
SOURCE = "e90ace4ee23de8af3e2ab4c442289348566f95903ef85609d219e3faf8b56878"
GATE = "1bcb4660e1dc8d387cec8de634b2dfdc190da47a87a686ca2d24eebf3b0dc57b"
PHYSICAL = "62cc26caad0132ff708b025b095bc7f06805256bfc6e39dfd5810bbb0a556a90"
ADAPTER = "95dad68b4d9c9d1000c9827205651319ad2268ad0bee75e9552159c7d987d5cb"
checked = BASE["checked"]
require = BASE["require"]


def mount(work):
    require(sys.flags.isolated and not {"casmi", "scripts"} & sys.modules.keys(), "expected isolation")
    folder = BASE["RELEASE"]
    release = json.loads(checked(folder / "release.json", BASE["LOCK"]))
    manifest = json.loads(checked(folder / "reader/manifest.json", release["manifest"]))
    pins = manifest["pins"]
    src = checked(folder / "reader/serve.zip", pins["source"])
    update = DELTA["bind"](src, ADAPTER)
    with ZipFile(io.BytesIO(src)) as original, ZipFile(io.BytesIO(update)) as revised:
        changed = [p for p in original.namelist() if original.read(p) != revised.read(p)]
        require(changed == [DELTA["SERVICE"]], "unrelated source drift")
        revised.extractall(work)
    os.environ.update(NUMBA_CACHE_DIR=str(work / "compiled"), CASMI_CACHE_ROOT=str(work / "empty"))
    os.chdir(work)
    sys.path.insert(0, str(work))
    return pins, dict(
        reader_src=pins["source"],
        patched_src=hashlib.sha256(update).hexdigest(),
        delta_bytes=len(update) - len(src),
    )


def compare(work):
    pins, metadata = mount(work)
    import numpy as np

    from scripts.discovery import observed_product_runtime as service

    compiled = service.observed_reprice
    for module in (service, compiled, compiled.conditional_native, compiled.conditional_innovation_price):
        require(Path(module.__file__).is_relative_to(work), "unsealed import")
    deployment = BASE["ROOT"]
    source = json.loads(checked(deployment / "visible/receipt.json", SOURCE))
    gate = json.loads(checked(deployment / "gate.json", GATE))
    chemistry = json.loads(checked(deployment / "physical.json", PHYSICAL))
    require(
        source["release"] == BASE["LOCK"]
        and source["visible_only"]
        and source["contract"] == pins["contract"]
        and gate["source"] == SOURCE == chemistry["exposure"]
        and gate["measured"]["coefficient"] == compiled.conditional_native.NATIVE,
        "different ordered measurements or input coefficient",
    )
    raw = checked(deployment / "visible/prices.npz", source["files"]["prices.npz"]["sha256"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        tape = dict(archive)
    g, native, base, d = (tape[k] for k in ("groups", "native", "base", "absolute"))
    require(np.all(g >= 0) and g.shape == (400, 128), "different eligible population")
    original = tape["prices"]
    require(np.array_equal(base + d, original), "different baseline")

    def price(name, settings):
        supplied = dict(pins, decision=dict(model=name, settings=settings))
        rule = service.contract(supplied, "products", "like", "absolute")["decision"]
        return compiled.price(g, native, base, d, rule)

    def order(x):
        return np.argsort(-x, axis=1, kind="stable")[:, :25]

    def counts(y):
        ordinals = order(y)
        changed = ordinals != initial
        entered = int((ordinals[:, :, None] != initial[:, None, :]).all(-1).sum())
        return dict(
            firsts=int(changed[:, 0].sum()),
            positions=int(changed.sum()),
            entered=entered,
            prices=hashlib.sha256(y).hexdigest(),
            addresses=hashlib.sha256(np.take_along_axis(tape["sid"], ordinals, axis=1)).hexdigest(),
        )

    initial = order(original)
    require(np.array_equal(price("native", "unchanged"), original), "changed control")
    start = perf_counter()
    half, cross = (price("native", k) for k in ("half", "cross"))
    pricing = perf_counter() - start
    expected = original - 0.5 * gate["measured"]["coefficient"] * native.astype(np.float64)
    require(
        np.array_equal(cross, expected)
        and np.array_equal(cross, price("innovation", [0.5, 0.5, 0.0]))
        and np.allclose(half, price("innovation", [0.5, 0.0, 0.0]), atol=1e-11, rtol=0),
        "inconsistent once-weighted scalar reduction",
    )
    delta = 0.0
    groups = 0
    for i, owner in enumerate(g):
        for key in np.unique(owner):
            groups += 1
            keep = owner == key
            drift = np.logaddexp.reduce(original[i, keep]) - np.logaddexp.reduce(half[i, keep])
            adjusted = half[i, keep] - cross[i, keep]
            delta = max(delta, abs(float(drift)), float(np.ptp(adjusted)))
    require(delta <= 1e-11, "formula mass or conditional structure mismatch")
    return dict(
        source=SOURCE,
        gate=GATE,
        physical=PHYSICAL,
        adapter=ADAPTER,
        new_bytes=metadata,
        offers=g.size,
        formula_groups=groups,
        seconds=pricing,
        half=counts(half),
        cross=counts(cross),
        maximum=delta,
    )


if __name__ == "__main__":
    marker = ROOT / "visible.json"
    ROOT.mkdir(exist_ok=True)
    usage = runpy.run_path("src/casmi/core/usage.py")
    driver = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    code = hashlib.sha256(Path("scripts/discovery/observed/observed_reprice_delta.py").read_bytes()).hexdigest()
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        require(not marker.exists(), "existing replay")
        report = compare(Path(tmp))
        report.update(source_code=code, producer=driver, usage=usage["process"](), scope=scope.report())
        with marker.open("x") as file:
            json.dump(report, file, indent=2, allow_nan=False)
    print(hashlib.sha256(marker.read_bytes()).hexdigest(), report, flush=True)
