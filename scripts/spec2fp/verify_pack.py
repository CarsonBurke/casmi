"""Verify resident input bytes on the CPU before placing them on a CUDA lease."""

import argparse
import json
from pathlib import Path

from casmi import receipt
from scripts.spec2fp.pack import stamp


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path)
    args = p.parse_args()
    manifest = args.pack / "pack.json"
    binding = receipt.file_digest(manifest)
    outputs = json.loads(manifest.read_text())["outputs"]
    stamps = {}
    for name, expected in outputs.items():
        path = args.pack / name
        before = stamp(path)
        if receipt.file_digest(path) != expected or stamp(path) != before:
            raise ValueError(f"resident pack artifact changed: {path}")
        stamps[name] = before
    receipt.write(args.pack.with_suffix(".verified.json"), {"pack": binding, "stamps": stamps})


if __name__ == "__main__":
    main()
