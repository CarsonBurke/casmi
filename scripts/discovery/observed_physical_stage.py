"""Build a self-contained inference package by reflinking the frozen raw catalogue."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import torch

from casmi import disk, usage
from scripts.discovery import event_fit, ion_hazard_fit
from scripts.discovery import observed_bundle_stage as base
from scripts.discovery import observed_search_deploy as products
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.observed_bundle_build import digest

ROOT = Path("data/tmp/discovery_observed_physical_20261212/environment")
PARENT = base.ROOT / "bundle"
MANIFEST = "a3cb0b6978fe1f0d41323aaed539a3156ce8b0749395fd4df87c5a85d79c7f42"
FIT = "ce88b2c304e79847750b618484cb70f4cdcfa06093660f595fc7d9f0bd808389"
WEIGHT = Path("data/tmp/discovery_composition_evidence_20261212/likelihood/products.npy")
D = base.DISCOVERY

MODULES = [
    *(
        "casmi/inverse/" + n
        for n in (
            "ion_hazard",
            "cleavage_environment",
            "cleavage",
            "cleavage_pack",
            "cleavage_features",
            "observed_search_lattice",
        )
    ),
    *(
        D + n
        for n in (
            "ion_bridge_match",
            "observed_bridge",
            "observed_bridge_channel",
            "observed_early",
            "observed_early_stream",
            "observed_early_apply",
            "observed_early_rank",
            "observed_search_deploy",
            "observed_physical_runtime",
        )
    ),
]
SLICES = {
    "casmi/inverse/observed_search_model": (
        "ARMS PRIOR PHYSICS COLUMNS columns build arm_view",
        "import torch\nfrom torch import Tensor\nfrom casmi.inverse.observed_search_lattice import FEATURES",
    ),
    D + "cleavage_fit": ("BATCH schedule", ""),
    D + "ion_bridge_graph": (
        "WIDTH WORDS Inventory _full _inside _whole _prepare _prefix _add_word _finish _prefetch _borrow _part",
        """import mmap
from time import perf_counter
from numba import njit
from casmi import cache, fragments
from casmi.fragments import DEBRUIJN, DEBRUIJN_INDEX, ONE
from scripts.discovery import rel_sites
from scripts.discovery.refit_model_data import require""",
    ),
    D + "observed_bundle_runtime": (
        "menu select submit _nearest complete fill_short",
        "import os,csv\nfrom types import SimpleNamespace\nfrom scripts.discovery.observed_bundle import require",
    ),
}


def replace_once(source, left, right):
    require(source.count(left) == 1, "changed lexical interface")
    return source.replace(left, right)


def code(pins):
    with ZipFile(io.BytesIO(verified(PARENT / "serve.zip", pins["source"]))) as archive:
        modules = {name: archive.read(name) for name in archive.namelist()}
    for name in MODULES:
        modules[name + ".py"] = base.source_file(name).read_bytes()
    for name, (defs, header) in SLICES.items():
        modules[name + ".py"] = base.selected(base.source_file(name), defs, header)
    names, header = base.SLICES["rel_ions_encode"]
    modules[D + "rel_ions_encode.py"] = base.selected(
        base.source_file(D + "rel_ions_encode"), "ADDUCTS " + names, header
    )
    name = D + "observed_early_rank.py"
    modules[name] = replace_once(modules[name], b"observed_issue_rank as rank", b"runtime as rank")
    # The lookup table has a module-level initialization loop. Include it verbatim.
    frag = base.source_file("casmi/fragments").read_text()
    start = frag.index("ONE = np.uint64(1)")
    stop = frag.index("@njit(cache=True)\ndef _cut_components", start)
    modules["casmi/fragments.py"] = (
        "import numpy as np\nfrom numba import njit\n" + frag[start:stop]
    ).encode()
    return modules


def launcher(pins):
    source = verified(PARENT / "run.py", pins["launcher"])
    for before, after in (
        (b'("native", "conditional", "evidence")', b'("full", "products")'),
        (b'("structure", "transfer", "provenance", "joint")', b'("environment",)'),
        (b'("cross", "preserve")', b'("cross",)'),
        (
            b"from scripts.discovery.observed_bundle_runtime import run",
            b'os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"\n        from scripts.discovery.observed_physical_runtime import run',
        ),
    ):
        source = replace_once(source, before, after)
    return source


def install(stage):
    baseline = json.loads(verified(PARENT / "manifest.json", MANIFEST))
    pins = baseline["pins"]
    modules = code(pins)
    for name, size in baseline["sizes"].items():
        path = PARENT / name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size == size, "changed parent")
        if name not in ("serve.zip", "run.py"):
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            disk.clone(path, stage / name, keep_times=True)
    declaration = event_fit.verify(ion_hazard_fit, FIT)
    state = torch.load(
        io.BytesIO(verified(Path(declaration["parent"]["artifact"]), declaration["weights"])),
        weights_only=True,
        map_location="cpu",
    )
    require(tuple(state) == ion_hazard_fit.ARMS, "wrong reader")
    torch.save(state["environment"], stage / "environment.pt")
    pins["environment"] = digest(stage / "environment.pt")
    disk.clone(WEIGHT, stage / "products.npy", keep_times=True)
    pins["products"] = products.SHA256
    products.weights(stage / "products.npy")
    with ZipFile(stage / "serve.zip", "x") as out:
        for name, source in sorted(modules.items()):
            compile(source, name, "exec")
            out.writestr(ZipInfo(name), source, compress_type=ZIP_DEFLATED)
    script = launcher(pins)
    compile(script, "run.py", "exec")
    (stage / "run.py").write_bytes(script)
    pins.update(launcher=hashlib.sha256(script).hexdigest(), source=digest(stage / "serve.zip"))
    sizes = {str(p.relative_to(stage)): p.stat().st_size for p in sorted(stage.rglob("*")) if p.is_file()}
    doc = dict(schema=baseline["schema"], pins=pins, sizes=sizes)
    (stage / "manifest.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(
        digest(stage / "manifest.json"),
        sum(sizes.values()),
        pins["source"],
        pins["launcher"],
        pins["environment"],
    )


def publish():
    root = ROOT / "bundle"
    require(not root.exists() and not root.is_symlink(), "already staged")
    ROOT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        install(stage)
        stage.rename(root)


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish()
    print(usage.process(), scope.report())
