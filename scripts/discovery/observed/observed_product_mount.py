"""Rehearse private mount discovery and standalone interpreter startup on local authenticated bytes."""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

ROOT = Path("data/tmp/discovery_observed_product_20261212").resolve()
RELEASE = ROOT / "release"
LOCK = "e0a9e54e7532031546df9f11f1a7a1ebb2c13e4e3d570ef7cfff527fe7658aeb"
CATALOGUE = Path("data/tmp/discovery_observed_physical_20261212/path/bundle").resolve()
MARKER = Path("data/tmp/discovery_mount_catalogue_20261212/delivery/mount.json").resolve()
RAW = Path("data/raw/competition").resolve()


def require(ok, name):
    if not ok:
        raise ValueError(name)


def checked(path, seal):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == seal, "changed " + path.name)
    return raw


def install(work, *, release=RELEASE, seal=LOCK):
    require(sys.flags.isolated and not {"casmi", "scripts"} & sys.modules.keys(), "unsealed imports")
    proof = json.loads(checked(release / "release.json", seal))
    kernel = release / "delivery/kernel"
    metadata = json.loads(checked(kernel / "kernel-metadata.json", proof["kernel"]))
    module = ModuleType("observed_product")
    script = checked(kernel / metadata["code_file"], proof["script"])
    exec(compile(script, metadata["code_file"], "exec"), vars(module))
    stamp = json.loads(checked(MARKER, proof["catalog"]))
    require(
        metadata["is_private"]
        and metadata["enable_gpu"]
        and not metadata["enable_internet"]
        and metadata["kernel_sources"] == stamp["outputs"]
        and metadata["dataset_sources"] == [stamp["id"], proof["inverse"]["id"], proof["reader"]["id"]],
        "wrong source or privacy",
    )
    inputs = work / "input"
    residual = inputs / "datasets" / stamp["id"] / "residual"
    presence, physical = [inputs / "notebooks" / slug for slug in stamp["outputs"]]
    for folder in (presence, physical, residual):
        folder.mkdir(parents=True)
    (inputs / module.COMPETITION).symlink_to(RAW)
    (residual / "mount.json").symlink_to(MARKER)
    # The old Structure file is present remotely. The mounted program must never load it.
    for key in module.WEIGHTS | {"structure.pt"}:
        (residual / key).symlink_to(CATALOGUE / key)
    for key in module.PHYSICAL:
        (physical / key).symlink_to(CATALOGUE / key)
    (presence / "presence").symlink_to(CATALOGUE / "presence")
    for name in ("inverse", "reader"):
        src = release / name
        directory = inputs / "datasets" / proof[name]["id"] / name
        directory.mkdir(parents=True)
        for key in {Path(p).parts[0] for p in proof[name]["members"]}:
            (directory / ("serve.bin" if key == "serve.zip" else key)).symlink_to(src / key)
    *mounts, doc, test = module.paths(inputs)
    run = module.assemble(*mounts, doc, work / "mounted")
    command = module.command(run, test, work / "submission.csv", doc)
    require(
        test.resolve() == RAW / "test.parquet"
        and command[command.index("--pin") + 1] == proof["manifest"]
        and command[command.index("--arm") + 1] == doc["pins"]["contract"]["arm"]
        and command[command.index("--transport") + 1] == doc["pins"]["contract"]["mode"]
        and command[command.index("--policy") + 1] == "products"
        and not (run.parent / "structure.pt").exists(),
        "misdirected release",
    )
    for key in set(doc["sizes"]) | {"manifest.json"}:
        source = (
            release / "reader"
            if key in proof["reader"]["members"]
            else release / "inverse"
            if key in proof["inverse"]["members"]
            else CATALOGUE
        )
        require((run.parent / key).samefile(source / key), "different mounted file " + key)
    os.chdir(work)
    pins = runpy.run_path(str(run))["install"](run.parent, proof["manifest"], work)
    require(pins == doc["pins"], "changed release in transit")
    return run.parent, pins, command


def probe(work):
    root, pins, command = install(work)
    import numpy as np

    from scripts.discovery import observed_geometry_device, observed_geometry_paths, runtime
    from scripts.discovery import observed_product_runtime as program

    for module in (program, program.physical, observed_geometry_device, observed_geometry_paths, runtime):
        require(Path(module.__file__).is_relative_to(work), "outside import")
    declared = program.contract(pins, "products", "like", "absolute")
    inverse = runtime.restore(root / "inverse.pt", pins["inverse"], "cpu")
    net = program.network(program.catalog.weight(root, pins, "reader"), declared["arm"])
    # Test raw acquisition schema and deployed adduct vocabulary only. Emit no predictions.
    vocab = program.catalog.inverse_live.adducts(root / "adducts.txt")
    names, counts, _, batch = program.catalog.observed_search.read(RAW / "test.parquet", vocab=vocab)
    require(
        len(names) == len(set(names)) == 400
        and np.diff(batch.owner_offsets).sum() == counts.sum()
        and not net.training
        and not inverse.training,
        "different deployment inputs",
    )
    print(
        "installed",
        pins["contract"],
        len(names),
        counts.sum(),
        sum(p.numel() for p in net.parameters()),
        sum(p.numel() for p in inverse.parameters()),
        command[command.index("--pin") + 1],
    )


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/core/usage.py")
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        probe(Path(tmp))
    print(usage["process"](), scope.report())
