"""Switch only the inverse transport to a private model and verify both mount conventions."""

from __future__ import annotations

import argparse
import json
import os
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

audit = runpy.run_path("scripts/discovery/observed/observed_duplex_verify.py")
mount = audit["mount"]
digest, require, check = audit["digest"], mount["require"], mount["checked"]
SOURCE = audit["RELEASE"]
MODEL = "marvintmb/casmi-discovery-inverse/pytorch/duplex/1"
EXTRA = b"""
        "casmi-discovery-inverse/*/duplex/1",
        "models/casmi-discovery-inverse/*/duplex/1",
        "models/*/casmi-discovery-inverse/*/duplex/1",
"""


def render(body):
    marker = b'        "kernels/*/*",\n'
    require(body.count(marker) == 1, "unexpected roots")
    return body.replace(marker, marker + EXTRA)


def build(stage, model):
    prior = json.loads(check(SOURCE / "release.json", audit["SEAL"]))
    original = SOURCE / "delivery/kernel"
    target = stage / "delivery/kernel"
    target.mkdir(parents=True)
    meta = json.loads(check(original / "kernel-metadata.json", prior["kernel"]))
    require(
        meta["dataset_sources"].pop(1) == prior["inverse"]["id"] and not meta["model_sources"],
        "changed inverse",
    )
    meta["model_sources"] = [model]
    metadata = target / "kernel-metadata.json"
    metadata.write_text(json.dumps(meta, sort_keys=True, indent=2))
    script = target / meta["code_file"]
    body = render(check(original / meta["code_file"], prior["script"]))
    script.write_bytes(body)
    module = ModuleType("duplex")
    exec(compile(body, str(script), "exec"), vars(module))
    for folder in ("reader", "inverse"):
        (stage / folder).symlink_to(SOURCE / folder)
    proof = dict(
        prior,
        model=model,
        parent=audit["SEAL"],
        producer=digest(Path(__file__)),
        kernel=digest(metadata),
        script=digest(script),
    )
    (stage / "release.json").write_text(json.dumps(proof, sort_keys=True, indent=2))
    return module, proof, digest(stage / "release.json")


def verify(work, stage, proof, module, seal):
    origin = Path.cwd()
    try:
        service, root, pins, command = mount["install"](work, seal, release=stage, inverse=stage / "inverse")
        service.scalar.contract(pins, "products", "scalar", "absolute")
        require(digest(root / "inverse.pt") == pins["inverse"], "wrong model")
        inputs = work / "input"
        nested = inputs / "models" / proof["model"]
        reference = module.paths(inputs)
        for name in (
            "casmi-discovery-inverse/PyTorch/duplex/1",
            "models/casmi-discovery-inverse/pytorch/duplex/1",
        ):
            legacy = inputs / name
            legacy.parent.mkdir(parents=True, exist_ok=True)
            nested.rename(legacy)
            paths = module.paths(inputs)
            require(
                paths[4] == legacy and paths[:4] + paths[5:] == reference[:4] + reference[5:],
                "changed inputs",
            )
            legacy.rename(nested)
        (legacy.parent / "1").symlink_to(nested)
        try:
            module.paths(inputs)
        except ValueError as exc:
            require("exactly one inverse.json" in str(exc), "unexpected duplicate error")
        else:
            raise AssertionError("accepted two model authorities")
        return command
    finally:
        os.chdir(origin)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--dest", default="model")
    args = p.parse_args()
    require(args.model.lower() == MODEL and args.dest.isidentifier(), "unexpected version")
    out = SOURCE.parent / args.dest
    require(not out.exists(), "already built")
    with TemporaryDirectory(dir=SOURCE.parent) as tmp, audit["usage"]["Scope"]() as scope:
        stage = Path(tmp) / "stage"
        work = Path(tmp) / "work"
        work.mkdir()
        module, proof, seal = build(stage, args.model)
        verify(work, stage, proof, module, seal)
        stage.rename(out)
    print(out, seal, proof["script"], proof["kernel"], scope.report(), audit["usage"]["process"]())
