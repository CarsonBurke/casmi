"""Install the signed writer in an isolated interpreter with Kaggle's nested mount names."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

MOUNT = runpy.run_path("scripts/discovery/observed/observed_product_mount.py")
checked, require = MOUNT["checked"], MOUNT["require"]
CATALOGUE, RAW, MARKER = MOUNT["CATALOGUE"], MOUNT["RAW"], MOUNT["MARKER"]
ROOT = Path("data/tmp/discovery_observed_writer_20261212").resolve()
RELEASE = ROOT / "release"
EXTRA = {
    "ancestors": ("parent", ROOT.parent / "discovery_analog_parent_20261212/parent"),
    "completion": ("completion", ROOT.parent / "discovery_analog_portable_20261212/completion"),
    "drawn": ("drawn", ROOT / "inventory/asset"),
}


def install(work, seal, *, release=RELEASE, inverse=None):
    if inverse is None:
        inverse = MOUNT["RELEASE"] / "inverse"
    require(sys.flags.isolated and not {"casmi", "scripts"} & sys.modules.keys(), "unsealed interpreter")
    proof = json.loads(checked(release / "release.json", seal))
    folder = release / "delivery/kernel"
    metadata = json.loads(checked(folder / "kernel-metadata.json", proof["kernel"]))
    module = ModuleType("observed_writer")
    source = checked(folder / metadata["code_file"], proof["script"])
    exec(compile(source, metadata["code_file"], "exec"), vars(module))
    stamp = json.loads(checked(MARKER, proof["catalog"]))
    expected = [
        stamp["id"],
        proof["inverse"]["id"],
        proof["reader"]["id"],
        *(proof["extras"][k]["id"] for k in EXTRA),
    ]
    model = proof.get("model")
    if model:
        expected.pop(1)
    require(
        metadata["model_sources"] == ([model] if model else [])
        and metadata["dataset_sources"] == expected
        and metadata["kernel_sources"] == stamp["outputs"]
        and metadata["is_private"]
        and not metadata["enable_internet"]
        and metadata["enable_gpu"]
        and metadata["docker_image"].endswith(
            "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
        ),
        "wrong assets or image",
    )
    inputs = work / "input"
    residual = inputs / "datasets" / stamp["id"] / "residual"
    presence, physical = [inputs / "notebooks" / slug for slug in stamp["outputs"]]
    for loc in (presence, physical, residual):
        loc.mkdir(parents=True)
    (inputs / module.COMPETITION).symlink_to(RAW)
    (residual / "mount.json").symlink_to(MARKER)
    for key in module.WEIGHTS | {"structure.pt"}:
        (residual / key).symlink_to(CATALOGUE / key)
    for key in module.PHYSICAL:
        (physical / key).symlink_to(CATALOGUE / key)
    (presence / "presence").symlink_to(CATALOGUE / "presence")
    for key, (archive, source) in EXTRA.items():
        directory = inputs / "datasets" / proof["extras"][key]["id"] / archive
        directory.mkdir(parents=True)
        for leaf in proof["extras"][key]["members"]:
            (directory / leaf).symlink_to(source / leaf)
    for key, src in (("reader", release / "reader"), ("inverse", inverse)):
        directory = inputs / "datasets" / proof[key]["id"] / key
        if model and key == "inverse":
            directory = inputs / "models" / model
        directory.mkdir(parents=True)
        for leaf in {Path(p).parts[0] for p in proof[key]["members"]}:
            (directory / ("serve.bin" if leaf == "serve.zip" else leaf)).symlink_to(src / leaf)
    *mounts, doc, test = module.paths(inputs)
    launcher = module.assemble(*mounts, doc, work / "mounted")
    command = module.command(launcher, test, work / "submission.csv", doc)
    require(
        command[command.index("--pin") + 1] == proof["manifest"] and test.resolve() == RAW / "test.parquet",
        "wrong authority",
    )
    os.chdir(work)
    pins = runpy.run_path(str(launcher))["install"](launcher.parent, proof["manifest"], work)
    require(pins == doc["pins"], "changed mounted weights")
    from casmi.structure import pickled
    from scripts.discovery import observed_writer_c_graph, observed_writer_records, runtime
    from scripts.discovery import observed_writer_runtime as service

    for mod in (
        service,
        service.scalar,
        service.completion,
        service.parent,
        service.joint,
        observed_writer_c_graph,
        observed_writer_records,
        runtime,
        pickled,
    ):
        require(Path(mod.__file__).is_relative_to(work), "unsealed dependency " + mod.__name__)
    return service, launcher.parent, pins, command


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seal")
    args = p.parse_args()
    with TemporaryDirectory(dir=ROOT) as tmp:
        service, folder, pins, command = install(Path(tmp), args.seal)
        print(pins["writer"], command, flush=True)
