"""Mount a fixed catalogue and a replaceable discovery reader as one pinned offline release."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PIN = "698e43b8c78a1b2e83bd99944849d128eb8cd00c35b6d4f39116a3d0fc6dcf8c"
COMPETITION = "enveda-casmi26-molecule-id-mass-spectra"


def mounted(mount, leaf, archive):
    # Do not recursively traverse high-latency Kaggle mounts.
    for prefix in ("", "datasets/", "datasets/*/", "competitions/"):
        for folder in (prefix + "*/", prefix + "*/" + archive + "/"):
            yield from mount.glob(folder + leaf)


def unique(values, meaning):
    values = list(dict.fromkeys(values))
    if len(values) != 1:
        raise ValueError(f"Expected one {meaning}, found {len(values)}")
    return values[0]


def signature(path, expected):
    if not path.is_file() or path.stat().st_size > 1 << 20:
        raise ValueError("Invalid metadata " + path.name)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError("Changed release " + path.name)
    return content


def paths(mount):
    readers = (
        p
        for p in mounted(mount, "manifest.json", "reader")
        if p.is_file() and p.stat().st_size < 1 << 20 and hashlib.sha256(p.read_bytes()).hexdigest() == PIN
    )
    marker = unique(readers, "matching code and weights")
    doc = json.loads(signature(marker, PIN))
    # Presence receipt is an existing signed identity for the bulk mount.
    anchors = (
        p
        for p in mounted(mount, "presence/receipt.json", "catalogue")
        if p.is_file()
        and p.stat().st_size < 1 << 20
        and hashlib.sha256(p.read_bytes()).hexdigest() == doc["pins"]["presence"]
    )
    catalogue = unique(anchors, "matching catalogue").parent.parent
    tests = [p for p in mounted(mount, "test.parquet", "competition") if p.is_file()]
    named = [p for p in tests if p.parent.name.lower() == COMPETITION]
    return catalogue, marker.parent, doc, unique(named or tests, "competition input")


def assemble(base, reader, doc, root):
    # Only directories or their siblings are linked. Each mounted presence blob
    # stays a regular file so the signed bank loader can enforce its own policy.
    root.mkdir()
    roots = {Path(k).parts[0] for k in doc["sizes"]} | {"manifest.json"}
    for item in roots:
        patch = reader / ("serve.bin" if item == "serve.zip" else item)
        if patch.exists() and (base / item).exists():
            raise ValueError("ambiguous mount " + item)
        chosen = patch if patch.exists() else base / item
        if not chosen.exists() or item in (".", ".."):
            raise ValueError("Incomplete release " + item)
        (root / item).symlink_to(chosen.resolve(), target_is_directory=chosen.is_dir())
    for name, size in doc["sizes"].items():
        if not (root / name).is_file() or (root / name).stat().st_size != size:
            raise ValueError("Incorrect size " + name)
    signature(root / "run.py", doc["pins"]["launcher"])
    signature(root / "serve.zip", doc["pins"]["source"])
    return root / "run.py"


def command(launcher, test, output):
    return [
        sys.executable,
        "-I",
        "-u",
        str(launcher),
        "--root",
        str(launcher.parent),
        "--pin",
        PIN,
        "--test",
        str(test),
        "--policy",
        "products",
        "--arm",
        "environment",
        "--transport",
        "cross",
        "--output",
        str(output),
    ]


def main():
    base, reader, doc, test = paths(Path("/kaggle/input"))
    out = Path("/kaggle/working/submission.csv")
    env = dict(
        os.environ, POLARS_MAX_THREADS="2", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    with TemporaryDirectory(dir=out.parent) as work:
        launcher = assemble(base, reader, doc, Path(work) / "input")
        subprocess.run(command(launcher, test, out), check=True, env=env)


if __name__ == "__main__":
    main()
