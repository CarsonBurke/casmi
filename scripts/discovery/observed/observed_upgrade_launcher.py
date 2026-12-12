"""Resolve a signed reader plus two exact catalogue preparations in Kaggle input."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PIN = "{manifest_sha256}"
RESIDUAL = "{residual_sha256}"
COMPETITION = "enveda-casmi26-molecule-id-mass-spectra"
PHYSICAL = {"graph", "identity", "group_formula.npy", "group_mass.npy", "group_off.npy", "group_rep.npy"}
WEIGHTS = {"adducts.txt", "structure.pt", "transfer.pt", "wheels"}


def roots(mount):
    """Find only input roots. Avoid a recursive walk of competition or model contents."""
    for prefix in (
        "*",
        "datasets/*",
        "datasets/*/*",
        "competitions/*",
        "notebooks/*",
        "notebooks/*/*",
        "kernels/*",
        "kernels/*/*",
    ):
        yield from (path for path in mount.glob(prefix) if path.name != "PREP" and path.is_dir())


def unique(paths, kind):
    matches = set(paths)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {kind}, found {len(matches)}")
    return matches.pop()


def matches(path, target):
    return (
        path.is_file()
        and path.stat().st_size <= 1 << 20
        and hashlib.sha256(path.read_bytes()).hexdigest() == target
    )


def paths(mount):
    folders = list(roots(mount))

    def find(leaf, digest, subdir=None):
        choices = folders if subdir is None else [*folders, *(p / subdir for p in folders)]
        return unique((p for p in choices if matches(p / leaf, digest)), leaf)

    reader = find("manifest.json", PIN, "reader")
    doc = json.loads((reader / "manifest.json").read_bytes())
    pins = doc["pins"]
    presence = find("presence/receipt.json", pins["presence"])
    physical = find("graph/identity.json", pins["graph"])
    residual = find("mount.json", RESIDUAL, "residual")
    if not matches(physical / "identity/identity.json", pins["identity"]):
        raise ValueError("unexpected identity inventory")
    test = unique(
        (
            p / "test.parquet"
            for p in folders
            if p.name.lower() == COMPETITION and (p / "test.parquet").is_file()
        ),
        "competition input",
    )
    if not test.with_name("sample_submission.csv").is_file():
        raise ValueError("competition format unavailable")
    return reader, presence, physical, residual, doc, test


def assemble(reader, presence, physical, residual, doc, root):
    """Keep all leaves of the three immutable stores regular, under directory links."""
    root.mkdir()
    sources = {"presence": presence, **dict.fromkeys(PHYSICAL, physical), **dict.fromkeys(WEIGHTS, residual)}
    entries = {Path(k).parts[0] for k in doc["sizes"]} | {"manifest.json"}
    if not sources.keys() <= entries:
        raise ValueError("incomplete immutable catalogue")
    for name in sorted(entries):
        target = "serve.bin" if name == "serve.zip" else name
        source = sources.get(name, reader)
        files = {path / target for path in (presence, physical, residual, reader) if (path / target).exists()}
        if files != {source / target}:
            raise ValueError("missing or ambiguous source for " + name)
        (root / name).symlink_to((source / target).resolve())
    for name, size in doc["sizes"].items():
        if not (root / name).is_file() or (root / name).stat().st_size != size:
            raise ValueError("incorrect length " + name)
    for name, pin in (
        ("run.py", doc["pins"]["launcher"]),
        ("serve.zip", doc["pins"]["source"]),
        ("manifest.json", PIN),
    ):
        if not matches(root / name, pin):
            raise ValueError("changed release " + name)
    return root / "run.py"


def command(launcher, test, output, doc):
    config = doc["pins"].get("contract", {"arm": "independent", "mode": "cross"})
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
        config["arm"],
        "--transport",
        config["mode"],
        "--output",
        str(output),
    ]


def main():
    reader, presence, physical, residual, doc, test = paths(Path("/kaggle/input"))
    out = Path("/kaggle/working/submission.csv")
    env = dict(
        os.environ, POLARS_MAX_THREADS="2", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    with TemporaryDirectory(dir=out.parent) as work:
        launcher = assemble(reader, presence, physical, residual, doc, Path(work) / "input")
        subprocess.run(command(launcher, test, out, doc), check=True, env=env)


if __name__ == "__main__":
    main()
