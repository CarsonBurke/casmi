"""Rehearse the released split mount in an isolated process, under both immutable pins."""

from __future__ import annotations

import io
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType, ModuleType, SimpleNamespace

OLD = runpy.run_path("scripts/discovery/observed/observed_path_check.py")
ROOT = Path("data/tmp/discovery_observed_upgrade_20261212").resolve()
RAW = OLD["RAW"]
checked = OLD["checked"]


def mount(work, name, sha):
    if not sys.flags.isolated or "casmi" in sys.modules or "scripts" in sys.modules:
        raise ValueError("use an isolated interpreter")
    dest = ROOT / name
    proof = json.loads(checked(dest / "patch.json", sha))
    if proof["parent"] != OLD["PIN"] or proof["catalogue"] != OLD["PROOF"]:
        raise ValueError("unexpected parent release")
    module = ModuleType("launch")
    exec(compile(checked(dest / "launch.py", proof["launch"]), "launch.py", "exec"), vars(module))
    inputs = work / "input"
    base = inputs / "datasets/owner/catalogue"
    reader = inputs / "datasets/owner/reader"
    for subdir in (base, reader):
        subdir.mkdir(parents=True)
    (inputs / module.COMPETITION).symlink_to(RAW)
    for p in (OLD["PARENT"] / "environment/bundle").iterdir():
        if p.name not in OLD["READER"] | {"environment.pt"}:
            (base / p.name).symlink_to(p)
    for p in (dest / "bundle").iterdir():
        (reader / ("serve.bin" if p.name == "serve.zip" else p.name)).symlink_to(p)
    bulk, patch, doc, test = module.paths(inputs)
    run = module.assemble(bulk, patch, doc, work / "mounted")
    cmd = module.command(run, test, work / "submission.csv")
    contract = proof["contract"]
    if (
        doc["pins"]["contract"] != contract
        or test.resolve() != RAW / "test.parquet"
        or cmd[cmd.index("--pin") + 1] != proof["manifest"]
        or cmd[cmd.index("--arm") + 1] != contract["arm"]
        or cmd[cmd.index("--transport") + 1] != contract["mode"]
        or cmd[cmd.index("--policy") + 1] != "products"
    ):
        raise ValueError("assembled command disagrees with sealed model")
    os.chdir(work)
    pins = runpy.run_path(str(run))["install"](run.parent, proof["manifest"], work)
    return run.parent, pins, proof


def check(work, name, sha):
    root, pins, proof = mount(work, name, sha)
    import numpy as np
    import torch

    from casmi.inverse import cleavage_pack, cleavage_two_pack, path_fast, yield_reader
    from scripts.discovery import observed_upgrade_runtime as program
    from scripts.discovery.observed_bundle import require

    def load(path, pin):
        with np.load(io.BytesIO(checked(path, pin)), allow_pickle=False) as archive:
            return dict(archive)

    for module in (program, program.reader, program.catalog, path_fast, yield_reader):
        require(Path(module.__file__).is_relative_to(work), "imported code outside release")
    reader = program.reader
    catalog = program.catalog
    contract = reader.Contract(**pins["contract"])
    ref = OLD["PARENT"] / "reference"
    doc = json.loads(checked(ref / "receipt.json", OLD["PROFILE"]))
    data = load(ref / "profile.npz", doc["profile"])
    inv = load(ref / "drawing.npz", doc["inputs"]["sha256"])
    meta = json.loads(checked(OLD["ROOT"] / "secondary.json", OLD["SECONDARY"]))
    two = SimpleNamespace(**load(OLD["ROOT"] / "secondary.npz", meta["sha256"]))
    source = SimpleNamespace(index=data["raw"], values=data["ions"], **inv)
    fields = ("owner", "position", "index", "values", "hits", "hit_off", "channel", "heavy", "isotope")
    virtual = catalog.observed_bridge_channel.Conditional(source=source, **{k: data[k] for k in fields})
    first = cleavage_pack.Store(virtual, virtual.sites, "cpu")
    second = cleavage_two_pack.Store(first, virtual, two, virtual.sites)
    row = int((first.cost + second.cost).sum(axis=1).argmax())
    ids = torch.tensor([row], dtype=torch.int32)
    a = first.batch(ids, *map(int, first.cost[row]))
    b = second.batch(ids, int(first.cost[row, 0]), *map(int, second.cost[row]))
    peaks = torch.as_tensor(virtual.values[row : row + 1])
    model = reader.network(catalog.weight(root, pins, "reader"), contract.arm)
    with torch.no_grad():
        args = program.paths.arguments(
            a,
            b,
            peaks,
            torch.as_tensor(virtual.sites),
            torch.as_tensor(virtual.index[row : row + 1]),
            first.width,
            False,
        )
        portable = catalog._portable(model)
        portable.secondary_events = MethodType(path_fast.Reader.secondary_events, portable)
        result = reader.emission(portable, args, yield_reader.cache(peaks))
    require(
        result.shape == (2, 1, first.width) and torch.isfinite(result).all().item(),
        "invalid mounted result",
    )
    print("verified", proof, row, result.shape)


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/core/usage.py")
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        check(Path(tmp), *sys.argv[1:])
    print(usage["process"](), scope.report())
