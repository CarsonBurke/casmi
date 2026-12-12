"""Use from a network-disabled notebook with a mounted CASMI discovery asset."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def verified(path, pin):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("asset mismatch " + path.name)
    return raw


def install(root, pin, work):
    """Authenticated source and local wheels only. Read large objects directly from input."""
    doc = json.loads(verified(root / "manifest.json", pin))
    if doc["schema"] != "casmi.discovery.bundle.v1":
        raise ValueError("wrong discovery deployment")
    for name, size in doc["sizes"].items():
        if (root / name).stat().st_size != size:
            raise ValueError("changed length " + name)
    pins = doc["pins"]
    abi = f"cp{sys.version_info.major}{sys.version_info.minor}"
    n = 0
    for key, digest in pins["wheels"].items():
        if key.startswith("rdkit-"):
            if abi not in key:
                continue
            n += 1
        with ZipFile(io.BytesIO(verified(root / "wheels" / key, digest))) as wheel:
            wheel.extractall(work)
    if n != 1:
        raise ValueError("unsupported wheel ABI " + abi)
    with ZipFile(io.BytesIO(verified(root / "serve.zip", pins["source"]))) as code:
        code.extractall(work)
    sys.path.insert(0, str(work.resolve()))
    os.environ.update(CASMI_CACHE_ROOT=str(work / "chemistry"), NUMBA_CACHE_DIR=str(work / "compiled"))
    return pins


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument("--pin", required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--sample", type=Path)
    p.add_argument("--output", type=Path, default=Path("submission.csv"))
    p.add_argument("--policy", choices=("native", "conditional", "evidence"), required=True)
    p.add_argument("--arm", choices=("structure", "transfer", "provenance", "joint"), required=True)
    p.add_argument("--transport", choices=("cross", "preserve"), required=True)
    args = p.parse_args()
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        pins = install(args.root, args.pin, Path(tmp).resolve())
        from scripts.discovery.observed_bundle_runtime import run

        sample = args.sample or args.test.with_name("sample_submission.csv")
        run(args.root, pins, args.test, args.output, args.policy, args.arm, args.transport, sample)


if __name__ == "__main__":
    main()
