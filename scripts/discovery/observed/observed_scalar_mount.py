"""Isolated two-output mount, inventory, checkpoint and independent output contract check."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

MOUNT = runpy.run_path("scripts/discovery/observed/observed_product_mount.py")
ROOT = Path("data/tmp/discovery_observed_scalar_20261212").resolve()
RELEASE = ROOT / "release"
LOCK = "5185362cc5615f459dbaf05c10e921d1d27dd44a591d2e0ab5f52440b025daf3"
RAW = MOUNT["RAW"]
checked, require = MOUNT["checked"], MOUNT["require"]


def install(work):
    parent = json.loads(checked(MOUNT["RELEASE"] / "release.json", MOUNT["LOCK"]))
    release = json.loads(checked(RELEASE / "release.json", LOCK))
    require(
        release["parents"]["balanced"] == MOUNT["LOCK"]
        and all(release[k] == parent[k] for k in ("inverse", "marker", "catalog"))
        and (RELEASE / "inverse").samefile(MOUNT["RELEASE"] / "inverse"),
        "unexpected private inputs",
    )
    base, pins, command = MOUNT["install"](work, release=RELEASE, seal=LOCK)
    import numpy as np

    from casmi.inverse import conditional_innovation
    from scripts.discovery import observed_geometry_device, observed_geometry_paths, observed_native_inventory
    from scripts.discovery import observed_product_runtime as program

    for module in (
        program,
        program.physical,
        program.catalog,
        program.observed_reprice,
        conditional_innovation,
        observed_geometry_device,
        observed_geometry_paths,
        observed_native_inventory,
    ):
        require(Path(module.__file__).is_relative_to(work), "unexpected import " + module.__name__)
    report = json.loads(checked(ROOT / "reference.json", release["parents"]["reference"]))
    source = json.loads(checked(MOUNT["ROOT"] / "visible/receipt.json", report["source"]))
    proof = json.loads(checked(MOUNT["ROOT"] / "gate.json", report["gate"]))
    cfg = program.contract(pins, "products", "scalar", "absolute")
    require(
        source["visible_only"]
        and source["release"] == MOUNT["LOCK"]
        and report["fit"] == release["parents"]["fit"]
        and proof["source"] == report["source"]
        and cfg["decision"] == dict(model="innovation", settings=report["settings"])
        and cfg["compact"] is False
        and cfg["density"] == "fixed"
        and command[command.index("--arm") + 1] == "scalar"
        and proof["measured"]["coefficient"] == program.observed_reprice.conditional_native.NATIVE,
        "different proposal or scalar settings",
    )
    with np.load(io.BytesIO(checked(ROOT / "reference.npz", report["witness"])), allow_pickle=False) as src:
        expected = dict(src)
    tape = arrays(source, "prices.npz")
    return base, pins, source, tape, expected


def arrays(source, name):
    import numpy as np

    file = MOUNT["ROOT"] / "visible" / name
    info = source["files"][name]
    with file.open("rb") as f:
        require(
            file.stat().st_size == info["bytes"]
            and hashlib.file_digest(f, "sha256").hexdigest() == info["sha256"],
            "changed installed inventory",
        )
        f.seek(0)
        with np.load(f, allow_pickle=False) as src:
            return dict(src)


def positions(ids, lines):
    mapping = dict(zip(ids, lines.tolist(), strict=True))
    with (RAW / "sample_submission.csv").open(newline="") as f:
        keys = [row["molecule_id"] for row in csv.DictReader(f)]
    require(len(mapping) == len(keys) == 400 and set(keys) == set(mapping), "wrong owner mapping")
    return [[identifier, ";".join(mapping[identifier])] for identifier in keys]


def seal(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def run(work):
    root, pins, source, tape, expected = install(work)
    import numpy as np

    from scripts.discovery import observed_product_runtime as service
    from scripts.discovery import runtime

    declared = pins["contract"]
    inverse = runtime.restore(root / "inverse.pt", pins["inverse"], "cpu")
    net = service.network(service.catalog.weight(root, pins, "reader"), declared["arm"])
    vocab = service.catalog.inverse_live.adducts(root / "adducts.txt")
    names, counts, _, batch = service.catalog.observed_search.read(RAW / "test.parquet", vocab=vocab)
    require(
        np.array_equal(names, tape["ids"])
        and np.diff(batch.owner_offsets).sum() == counts.sum()
        and not net.training
        and not inverse.training
        and np.allclose(net.calibration(), pins["decision"]["settings"], rtol=0, atol=6e-8),
        "weights or raw input mismatch",
    )
    prices = service.observed_reprice.price(
        tape["groups"], tape["native"], tape["base"], expected["absolute"], pins["decision"]
    )
    selected = expected["selected"]
    require(
        np.array_equal(prices, expected["prices"])
        and selected.shape == (400, 25)
        and np.diff(np.sort(selected, axis=1), axis=1).min() > 0
        and (selected >= 0).all(),
        "price or membership discrepancy",
    )
    lines = service.read_smiles(root / "identity", selected, pins["identity"])
    require(all(len(set(row)) == 25 and all(row) for row in lines.tolist()), "duplicate or missing output")
    return dict(
        release=LOCK,
        owners=len(names),
        scans=int(counts.sum()),
        inverse=sum(p.numel() for p in inverse.parameters()),
        response=sum(p.numel() for p in net.parameters()),
        strings=lines.size,
        order=seal(positions(names, lines)),
    )


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/core/usage.py")
    producer = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        result = run(Path(tmp))
        result.update(producer=producer, usage=usage["process"](), scope=scope.report())
    marker = ROOT / "mounted.json"
    with marker.open("x") as f:
        json.dump(result, f, indent=2)
    print(hashlib.sha256(marker.read_bytes()).hexdigest(), result)
