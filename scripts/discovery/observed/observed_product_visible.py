"""Witness the isolated raw program once. Retain its proposal evidence for independent checks."""

from __future__ import annotations

import hashlib
import json
import os
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

MOUNT = runpy.run_path("scripts/discovery/observed/observed_product_mount.py")
ROOT = MOUNT["ROOT"]
RAW = MOUNT["RAW"]
VISIBLE = ROOT / "visible"
require = MOUNT["require"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def witness(work, stage):
    start = perf_counter()
    root, pins, _ = MOUNT["install"](work)
    import numpy as np
    import torch

    from scripts.discovery import observed_geometry_device as device
    from scripts.discovery import observed_product_runtime as program

    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "changed CUDA workspace")
    for module in (program, program.catalog, program.physical, device):
        require(Path(module.__file__).is_relative_to(work), "unsealed import")
    torch.cuda.init()
    timed = dict(cold=perf_counter() - start)
    data = {}
    gates = {}
    geometry = {}

    def watch(module, name):
        function = getattr(module, name)

        def wrapper(*args, **kwargs):
            stamp = perf_counter()
            result = function(*args, **kwargs)
            timed[name] = perf_counter() - stamp
            if name == "measurements":
                gates.update(ids=result[1].ids)
            elif name == "native":
                np.save(stage / "native.npy", result[0], allow_pickle=False)
            elif name == "search":
                gates.update(vars(result[0]))
            elif name == "exposure":
                v, pairs, graph = result
                geometry.update(index_raw=v.source.index, ions=v.source.values)
                for x, prefix, keys in (
                    (
                        v,
                        "",
                        "sid sites whole cut_off cuts mask owner position index values hits hit_off channel heavy isotope",
                    ),
                    (pairs, "two_", "ring_off ring group exposure hits off isotope"),
                    (graph, "graph_", "index words span degree"),
                ):
                    for k in keys.split():
                        geometry[prefix + k] = getattr(x, k)
            elif name == "__init__":
                pack, _, _, scan, directed, _ = args
                geometry.update(
                    scan=scan, count=directed.count, alias=directed.alias, moments=directed.moments
                )
                data["pack"] = pack
            elif name == "infer":
                data["network"] = args[1]
            elif name == "energies":
                gates.update(base=args[0], absolute=args[1], prices=result)
            print(name, round(timed[name], 3), flush=True)
            return result

        setattr(module, name, wrapper)

    for name in ("measurements", "native", "covariates", "search"):
        watch(program.catalog, name)
    for name in ("fixed", "exposure", "energies"):
        watch(program, name)
    watch(device.Pack, "__init__")
    watch(program.physical, "infer")
    spec = pins["contract"]
    csv = stage / "submission.csv"
    report = program.run(
        root,
        pins,
        RAW / "test.parquet",
        csv,
        "products",
        spec["arm"],
        spec["mode"],
        RAW / "sample_submission.csv",
    )
    elapsed = perf_counter() - start
    require(
        report["owners"] == 400
        and gates["prices"].shape == (400, 128)
        and report["fallback"]["positions"] == 0
        and np.array_equal(geometry["sid"][geometry["index_raw"]], gates["sid"]),
        "different physical measurement scope",
    )
    t = perf_counter()
    alternate = data["pack"].read(data["network"], "combined", native_bf16=False)
    from types import SimpleNamespace

    menu = SimpleNamespace(sid=gates["sid"])
    exact = program.catalog.submission.select(menu, gates["prices"])
    moved = exact != program.catalog.submission.select(menu, gates["base"] + alternate)
    require(
        (exact >= 0).all() and np.diff(np.sort(exact, axis=1), axis=1).min() > 0,
        "missing or repeated submission addresses",
    )
    timed["emulated"] = perf_counter() - t
    np.savez(stage / "geometry.npz", **geometry)
    np.savez(stage / "prices.npz", **gates)
    return dict(
        release=MOUNT["LOCK"],
        contract=spec,
        summary=report,
        timing=timed,
        elapsed=elapsed,
        portable=dict(
            maximum=float(np.abs(alternate - gates["absolute"]).max()),
            firsts=int(moved[:, 0].sum()),
            positions=int(moved.sum()),
        ),
        device=torch.cuda.get_device_name(),
        files={p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in stage.iterdir()},
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


def run():
    require(not VISIBLE.exists(), "existing visible release")
    publisher = digest(Path(__file__))
    installer = digest(Path("scripts/discovery/observed/observed_product_mount.py"))
    usage = runpy.run_path("src/casmi/core/usage.py")
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "visible"
        stage.mkdir()
        doc = witness(Path(tmp), stage)
        doc.update(
            publisher=publisher,
            installer=installer,
            visible_only=True,
            usage=usage["process"](),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
        stage.rename(VISIBLE)
    print(digest(VISIBLE / "receipt.json"), doc["portable"], doc["usage"], doc["scope"], flush=True)


if __name__ == "__main__":
    run()
