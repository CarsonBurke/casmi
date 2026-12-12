"""Validate the actual standalone entry from its unchanged search boundary to complete CSV."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

CPU = runpy.run_path("scripts/discovery/observed/observed_scalar_mount.py")
MOUNTED = "832ff65672544f0d0d698f6556af15565037a4c0e24ce37639684feac9c568ea"
ROOT, RAW, LOCK, require = (CPU[key] for key in ("ROOT", "RAW", "LOCK", "require"))


def inputs(service, source, tape):
    """Replay exact read-only array fields already computed by 40378, including all assigned profiles."""
    import numpy as np

    raw = CPU["arrays"](source, "geometry.npz")

    def view(fields, prefix=""):
        return SimpleNamespace(**{key: raw[prefix + key] for key in fields.split()})

    drawing = view("sid sites whole cuts cut_off mask")
    drawing.index = raw["index_raw"]
    drawing.values = raw["ions"]
    require(np.array_equal(drawing.sid[drawing.index], tape["sid"]), "different physical addresses")
    virtual = service.catalog.observed_bridge_channel.Conditional(
        source=drawing,
        **vars(view("owner position index values hits hit_off channel heavy isotope")),
    )
    pair = view("ring ring_off group exposure hits off isotope", "two_")
    graph = service.geometry.Graph(
        raw["graph_index"], raw["graph_words"], raw["graph_span"], int(raw["graph_degree"])
    )
    transitions = service.geometry.Transitions(raw["count"], raw["alias"], raw["moments"])
    candidate = SimpleNamespace(
        **{k: tape[k] for k in ("sid", "native", "positions", "groups", "scores", "gate")}
    )
    roster = SimpleNamespace(
        ids=tape["ids"],
        sid=range(source["summary"]["physical"]),
        search=SimpleNamespace(
            batch=None,
            observed=None,
            ions=SimpleNamespace(values=drawing.values),
            banned=service.catalog.observed_search.search.exclusions([]),
        ),
    )
    return candidate, roster, (virtual, pair, graph), transitions, raw["scan"]


def run(work, mounted):
    start = perf_counter()
    base, pins, source, tape, expected = CPU["install"](work)
    import numpy as np
    import torch

    from scripts.discovery import observed_geometry_device as device
    from scripts.discovery import observed_product_runtime as service

    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "workspace configuration")
    menu, bank, physical, transitions, scan = inputs(service, source, tape)
    grid = service.catalog.observed_search.catalogue(base)
    state = {}
    time_read = perf_counter()

    # Only inputs independent of the new reader are replayed. Membership and order were
    # checked independently at every proposal in 40410. Recompute density from the mount.
    service.catalog.measurements = lambda *_: (grid, bank)
    service.catalog.search = lambda *_: (menu, {"gate": "40410"})
    service.exposure = lambda *_: physical
    service.geometry.scans = lambda *a, **kw: scan
    service.geometry.transitions = lambda *a, **kw: transitions

    def watch(obj, key):
        function = getattr(obj, key)

        def wrapper(*args, **kwargs):
            result = function(*args, **kwargs)
            if key == "__init__":
                state["pack"] = args[0]
            elif key == "infer":
                state["net"] = args[1]
            elif key == "price":
                require(np.array_equal(args[2], tape["base"]), "density applied differently")
                state.update(absolute=args[3], prices=result)
            else:
                state["selected"] = result.copy()
            return result

        setattr(obj, key, wrapper)

    watch(device.Pack, "__init__")
    watch(service.physical, "infer")
    watch(service.observed_reprice, "price")
    watch(service.catalog.submission, "select")

    output = work / "submission.csv"
    report = service.run(
        base,
        pins,
        RAW / "test.parquet",
        output,
        "products",
        "scalar",
        "absolute",
        RAW / "sample_submission.csv",
    )
    end = perf_counter()
    with output.open(newline="") as f:
        names, *rows = csv.reader(f)
    require(
        names == ["molecule_id", "smiles"]
        and len(rows) == 400
        and CPU["seal"](rows) == mounted["order"]
        and report["fallback"]["positions"] == 0
        and report["profiles"] == source["summary"]["profiles"]
        and state["net"].calibration() == pins["decision"]["settings"],
        "different response, sample order or requested drawings",
    )
    for key, target in expected.items():
        require(np.array_equal(state[key], target), "different " + key)
    portable = state["pack"].read(state["net"], "combined", native_bf16=False)
    gap = np.abs(portable - expected["absolute"])
    alternate = service.observed_reprice.price(
        menu.groups, menu.native, tape["base"], portable, pins["decision"]
    )
    actual = service.catalog.submission.select(menu, alternate)
    original = expected["selected"]
    moved = actual != original
    return dict(
        release=LOCK,
        visible_only=True,
        mounted=MOUNTED,
        pins=pins["contract"],
        reader=pins["reader"],
        decision=pins["decision"],
        gate="40410",
        exposure=report["profiles"],
        exact={key: value.size for key, value in expected.items()},
        strings=mounted["strings"],
        output=hashlib.sha256(output.read_bytes()).hexdigest(),
        fallback=report["fallback"],
        portable=dict(
            maximum=float(gap.max()),
            rms=float(np.sqrt(np.mean(gap**2))),
            prices=float(np.max(np.abs(alternate - expected["prices"]))),
            positions=int(moved.sum()),
            firsts=int(moved[:, 0].sum()),
            entered=int((actual[:, :, None] != original[:, None, :]).all(-1).sum()),
        ),
        measured=dict(
            install_inputs=time_read - start, serve=end - time_read, emulation=perf_counter() - end
        ),
        device=torch.cuda.get_device_name(),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/core/usage.py")
    record = json.loads(CPU["checked"](ROOT / "mounted.json", MOUNTED))
    mount = Path(CPU["__file__"])
    require(
        hashlib.sha256(mount.read_bytes()).hexdigest() == record["producer"] and record["release"] == LOCK,
        "changed mount",
    )
    marker = ROOT / "visible.json"
    require(not marker.exists(), "duplicate replay")
    producer = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        result = run(Path(tmp), record)
        result.update(producer=producer, usage=usage["process"](), scope=scope.report())
    with marker.open("x") as f:
        json.dump(result, f, indent=2)
    print(hashlib.sha256(marker.read_bytes()).hexdigest(), result)
