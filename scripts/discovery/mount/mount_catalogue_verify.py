"""Replay the frozen offline preparation scripts against three local, immutable originals."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from casmi import usage
from casmi.compile_cache import grant

ROOT = Path("data/tmp/discovery_mount_catalogue_20261212")
SOURCE = ROOT / "delivery"
CAT = Path("data/kaggle/casmi-inverse-catalogue-v1")
FP = Path("data/kaggle/casmi-isomers-morgan2")
IDX = Path("data/e2s/isomers")
BUNDLE = Path("data/tmp/discovery_observed_physical_20261212/environment/bundle")
GRAPH = Path("data/tmp/discovery_mount_graph_20261212")
AUTHORITY = "d5fd5dcd0b75b0f4c35031e93ad8da4154fbf7b93b93bf3c580f124885d6e8f3"


def small(path, pin):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError("different source " + path.name)
    return data


def mock(base):
    def link(root, name, original):
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.symlink_to(original.resolve())

    owner = base / "datasets/marvintmb"
    raw = owner / CAT.name
    meta = "casmi-inverse-catalogue.json"
    link(raw, meta, CAT / meta)
    for j in range(92):
        leaf = f"shard-{j:03d}"
        link(raw, f"payload-{j // 2:03d}/{leaf}", CAT / leaf)
    link(owner, FP.name, FP)
    idx = owner / "casmi-isomers-index"
    idx.mkdir()
    # A basename-only marker. Every used data file is verified by SHA.
    (idx / "casmi-isomers-index.json").write_text("{}")
    for k in ("group_mass", "group_off", "group_formula", "group_rep", "smiles_heap", "smiles_off"):
        link(idx, k + ".npy", IDX / (k + ".npy"))
    target = owner / "casmi-discovery-residual/residual"
    link(target, "mount.json", SOURCE / "mount.json")
    who = json.loads((SOURCE / "mount.json").read_bytes())
    lib = next(Path(sys.prefix).glob("lib/python*/site-packages/pillow.libs/libzstd-*.so.1.5.7"))
    special = {
        "PREP/graph/restore.bin": GRAPH / "restore.bin",
        "PREP/zstd.bin": lib,
        "PREP/ZSTD-LICENSE": next(lib.parent.parent.glob("pillow-*.dist-info/licenses/LICENSE")),
    }
    for k in who["sizes"]:
        link(target, k, special.get(k, BUNDLE / k.removeprefix("PREP/")))


def verify(role, scope):
    index = SOURCE / "prepare"
    proof = json.loads((index / "signatures.json").read_bytes())[role]
    anchor = index / role
    config = json.loads(small(anchor / "kernel-metadata.json", proof["metadata"]))
    if (
        config["enable_gpu"]
        or config["enable_internet"]
        or not config["is_private"]
        or config["competition_sources"]
        or config["kernel_sources"]
        or len(config["dataset_sources"]) != 4
    ):
        raise ValueError("unsafe mount metadata")
    code = small(anchor / "prepare.py", proof["script"])
    # Prevent any fallback to a local scripts.* module inside the private notebook.
    sys.modules["scripts"] = None
    exec(compile(code, "prepare.py", "exec"), {"__name__": "local_preflight"})
    run = sys.modules["mount_catalogue_run"]
    start = perf_counter()
    with TemporaryDirectory(dir=ROOT) as d:
        source, out = Path(d) / "input", Path(d) / "working"
        out.mkdir()
        mock(source)
        sizes = run.prepare(role, source, out, workers=min(3, grant()), graph=False)
        if role == "physical":
            witness = json.loads(small(GRAPH / "addresses.json", AUTHORITY))
            whole = json.loads(small(GRAPH / "proof.json", witness["verified"]))
            if (
                witness["producer"] != proof["sources"]["mount_graph"]
                or whole["compressor"] != proof["sources"]["mount_zstd"]
                or whole["physical"] != witness["addresses"]
                or witness["calls"] != 92
                or whole["verified_frames"] != 1386
            ):
                raise ValueError("incomplete graph proof")
            module = sys.modules["mount_graph"]
            relative = "graph/identity.json"
            _, _, _, root = run.io.find(source)
            stamp = json.loads(run.io.signed(root / "mount.json", run.io.MOUNT))
            for k in (relative, *module.EXTRA):
                run.extract(root, stamp, k, out / k)
            doc, edits = module._inputs(out / "graph")
            if doc["bytes"] != whole["bytes"] or len(edits) != witness["edits"]:
                raise ValueError("wrong correction set")
            sizes["graph/native.zst"] = whole["bytes"]
            sizes[relative] = (out / relative).stat().st_size
            proof["graph"] = AUTHORITY
    source = json.loads((BUNDLE / "manifest.json").read_bytes())["sizes"]
    prefixes = ("presence/",) if role == "presence" else ("group_", "graph/", "identity/")
    if sizes != {k: v for k, v in source.items() if k.startswith(prefixes)}:
        raise ValueError("mismatching published members")
    result = dict(
        proof=proof, sizes=sizes, seconds=perf_counter() - start, scope=scope.report(), usage=usage.process()
    )
    dst = ROOT / (role + ".json")
    with dst.open("x") as file:
        json.dump(result, file, sort_keys=True, indent=2)
    print("Replayed", role, sum(sizes.values()), hashlib.sha256(dst.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("presence", "physical"))
    args = p.parse_args()
    with usage.Scope() as scope:
        verify(args.role, scope)
    print(usage.process(), scope.report())
