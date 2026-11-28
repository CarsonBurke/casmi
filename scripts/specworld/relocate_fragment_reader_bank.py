"""Rewrite a sealed Arm A drawing or acquisition bank byte for byte into uncompressed btrfs extents.

The trainer reads both banks at random in pieces of a few KiB. Under zstd every 4 KiB fault decompresses its
whole 128 KiB extent and keeps one page, so collation waited on page faults for two thirds of its wall time
(`docs/experiments/2026-11-28_specworld_specreader-frag-quarter.md`). The copy keeps every byte, proves each
file's SHA-256 against its source, and reseals the file identities so `open_drawings` and `open_acquisitions`
accept the relocated bank, recording the source manifest it replaces.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from casmi import disk, receipt, usage
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed

# Manifest field holding each kind's physical file identities, and the directory they are relative to.
IDENTITIES = {
    "casmi-specreader-frag-quarter-drawings-v1": ("packed", "packed"),
    "casmi-specreader-frag-v4-drawings-v1": ("packed", "packed"),
    "casmi-specreader-frag-quarter-acquisitions-v1": ("files", "."),
    "casmi-specreader-frag-v4-acquisitions-v1": ("files", "."),
}
CHUNK = 64 << 20


def copy_file(src: Path, dst: Path) -> dict:
    """Stream `src` to `dst`, hashing what was read and then what landed."""
    read = hashlib.sha256()
    with open(src, "rb") as f, open(dst, "wb") as g:
        while block := f.read(CHUNK):
            read.update(block)
            g.write(block)
        g.flush()
        os.fsync(g.fileno())
    os.chmod(dst, src.stat().st_mode & 0o777)
    landed = receipt.file_digest(dst)
    if landed["sha256"] != read.hexdigest() or landed["bytes"] != src.stat().st_size:
        raise RuntimeError(f"relocated bytes differ from their source: {src}")
    return landed


def compressed_extents(path: Path) -> int:
    out = subprocess.run(["filefrag", "-v", str(path)], check=True, capture_output=True, text=True).stdout
    return sum("encoded" in line for line in out.splitlines())


def relocate(src: Path, dst: Path) -> dict:
    src, dst = check_unsealed(src), check_unsealed(dst)
    if dst.exists():
        raise FileExistsError(dst)
    seal = json.loads(check_unsealed(src / "manifest.json").read_text())
    field, base = IDENTITIES[seal["format"]]
    identities = seal[field]
    for name, identity in identities.items():
        if not receipt.matches_file_identity(src / base / name, identity):
            raise ValueError(f"the source bank changed before relocation: {name}")
    files = sorted(p.relative_to(src) for p in src.rglob("*") if p.is_file() and p.name != "manifest.json")
    if {str(Path(base) / name) if base != "." else name for name in identities} - {str(p) for p in files}:
        raise ValueError("the source bank lacks a sealed file")
    stage = disk.mkdir_uncompressed(dst.with_name(f".{dst.name}.partial"))
    try:
        for d in sorted({p.parent for p in files} - {Path(".")}):
            (stage / d).mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max(1, grant())) as pool:
            content = dict(zip(map(str, files), pool.map(lambda p: copy_file(src / p, stage / p), files), strict=True))
        packed = [p for p in files if (stage / p).stat().st_size >= CHUNK]
        if any(compressed_extents(stage / p) for p in packed):
            raise RuntimeError("btrfs compressed a relocated bank file despite the no-compression flag")
        if any(not receipt.matches_file_identity(src / base / name, identity) for name, identity in identities.items()):
            raise ValueError("the source bank changed during relocation")
        seal[field] = {name: receipt.file_identity(stage / base / name) for name in identities}
        seal["relocated"] = {"source": str(src.resolve()), "manifest": receipt.file_digest(src / "manifest.json"),
                             "content": content, "uncompressed": True}
        receipt.write(stage / "manifest.json", seal)
        stage.rename(dst)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return {"files": len(files), "bytes": sum(d["bytes"] for d in content.values()), "format": seal["format"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, nargs="+", help="source and destination bank directories, alternating")
    args = parser.parse_args()
    if len(args.pairs) % 2:
        parser.error("give source/destination pairs")
    with usage.Scope() as scope:
        done = [relocate(s, d) for s, d in zip(args.pairs[::2], args.pairs[1::2], strict=True)]
    print(json.dumps({"relocated": done, "usage": scope.report()}), flush=True)


if __name__ == "__main__":
    main()
