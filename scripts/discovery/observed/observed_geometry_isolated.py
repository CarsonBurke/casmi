"""Offline CP312 qualification against signed whole physical chemistry."""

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

ROOT = Path("data/tmp/discovery_observed_geometry_20261212").resolve()
CATALOGUE = Path("data/tmp/discovery_observed_physical_20261212/path/bundle").resolve()
RAW = Path("data/tmp/discovery_composition_evidence_20261212/orders").resolve()
REFERENCE = Path("data/tmp/discovery_trajectory_site_20261212/history").resolve()
ARCHIVE = "76cf9cc873ce508f61d3d4e42c22d68a42ec8d1742f79e293130e907fad092b3"
TOPOLOGY = "49bb7a7381977e11738d5e2930800515bcfb7d21769dd1d7751cba3e5b25d96d"
ORDERS = "a0865ede1cf68a84c504eb1b13138ad5e497d3d2ec50982d031d2e2ada5df44e"


def verified(file, digest):
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("changed artifact " + file.name)
    return raw


def install(work):
    if not sys.flags.isolated or {"scripts", "casmi"} & sys.modules.keys():
        raise ValueError("isolated interpreter required")
    os.chdir(work)
    with ZipFile(io.BytesIO(verified(ROOT / "geometry.zip", ARCHIVE))) as z:
        z.extractall(work)
    os.environ.update(CASMI_CACHE_ROOT=str(work / "empty"), NUMBA_CACHE_DIR=str(work / "compiled"))
    sys.path.insert(0, str(work))


def benchmark(work):
    start = perf_counter()
    install(work)
    import numpy as np

    from casmi.inverse import cooperative_cleavage
    from scripts.discovery import observed_geometry, observed_geometry_device, observed_geometry_paths
    from scripts.discovery.observed_bundle import require

    for module in (
        cooperative_cleavage,
        observed_geometry,
        observed_geometry_device,
        observed_geometry_paths,
    ):
        require(Path(module.__file__).is_relative_to(work), "repository import")
    table = json.loads(verified(RAW / "receipt.json", ORDERS))
    proof = json.loads(verified(REFERENCE / "receipt.json", TOPOLOGY))
    raw = verified(RAW / "history.npz", table["roles"]["history"]["checksum"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as orders:
        plans = table["binding"]["arms"]
        indexes = [plans.index("full"), plans.index("products")]
        sid = np.unique(np.r_[-1, orders["sid"][indexes].ravel()]).astype(np.int32)
    require(hashlib.sha256(sid).hexdigest() == proof["sid"], "different physical inventory")
    ready = perf_counter()
    print("inventory", len(sid), ready - start, flush=True)
    _, first, second, layout = observed_geometry_paths.drawings(
        CATALOGUE / "graph", sid, proof["binding"]["graph"]
    )
    end = perf_counter()
    require(
        len(first.cuts) == proof["k1"]
        and len(second.ring) == proof["k2"]
        and layout.degree == proof["degree"],
        "different physical axes",
    )
    for key in ("index", "words", "span"):
        require(hashlib.sha256(getattr(layout, key)).hexdigest() == proof[key], "incorrect " + key)
    return dict(
        archive=ARCHIVE,
        upstream=TOPOLOGY,
        proposals=ORDERS,
        bonds=proof["bonds"],
        pairs=proof["pairs"],
        drawings=len(sid) - 1,
        load=ready - start,
        projected=end - ready,
        total=perf_counter() - start,
        bytes=sum(x.nbytes for x in (layout.index, layout.words, layout.span)),
    )


if __name__ == "__main__":
    accounting = runpy.run_path("src/casmi/core/usage.py")
    producer = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with accounting["Scope"]() as account, TemporaryDirectory(dir=ROOT) as tmp:
        report = benchmark(Path(tmp))
    report.update(usage=accounting["process"](), scope=account.report(), producer=producer)
    path = ROOT / "layout.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), report)
