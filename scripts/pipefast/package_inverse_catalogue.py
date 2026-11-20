"""Package a sealed inverse catalogue for Kaggle's top-level file limit."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from casmi.inverse.catalogue import FORMAT, MANIFEST, archive_stem, shards_per_archive
from casmi.receipt import file_digest
from casmi.usage import Scope

METADATA = "dataset-metadata.json"


def write_member(archive: ZipFile, source: Path, path: Path, receipt: dict) -> None:
    digest = hashlib.sha256()
    with (source / path).open("rb") as inp, archive.open(path.as_posix(), "w", force_zip64=True) as out:
        for block in iter(lambda: inp.read(4 << 20), b""):
            digest.update(block)
            out.write(block)
    if digest.hexdigest() != receipt["sha256"]:
        raise ValueError(f"sealed catalogue payload changed: {path}")


def package(source: Path, destination: Path) -> dict:
    if destination.exists():
        raise FileExistsError(destination)
    manifest = json.loads((source / MANIFEST).read_text())
    if manifest["format"] != FORMAT or not manifest["shards"]:
        raise ValueError("expected a sealed inverse catalogue")
    files = defaultdict(list)
    for name, receipt in sorted(manifest["files"].items()):
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or (source / path).stat().st_size != receipt["bytes"]:
            raise ValueError(f"bad sealed payload path or size: {name}")
        files[path.parts[0]].append(path)
    shards = [entry["path"] for entry in manifest["shards"]]
    if set(files) != {*shards, "keys"}:
        raise ValueError("the manifest paths do not match the catalogue shard layout")

    per_archive = shards_per_archive(len(shards))
    groups = [shards[i:i + per_archive] for i in range(0, len(shards), per_archive)] + [["keys"]]
    source_bytes = sum(r["bytes"] for r in manifest["files"].values())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".inverse-upload-", dir=destination.parent) as tmp:
        directory = Path(tmp) / "dataset"
        directory.mkdir()
        for number, parts in enumerate(groups):
            output = directory / f"{archive_stem(number)}.zip"
            with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=1) as archive:
                for part in parts:
                    for path in files[part]:
                        write_member(archive, source, path, manifest["files"][path.as_posix()])
        shutil.copyfile(source / MANIFEST, directory / MANIFEST)
        shutil.copyfile(source / METADATA, directory / METADATA)
        upload_bytes = sum(p.stat().st_size for p in directory.iterdir() if p.name != METADATA)
        directory.rename(destination)
    return {"shards": len(shards), "archives": len(groups), "source_bytes": source_bytes,
            "upload_bytes": upload_bytes, "manifest": file_digest(destination / MANIFEST)}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    start = time.monotonic()
    with Scope() as scope:
        report = package(args.source, args.destination)
    print(json.dumps(report | {"wall_s": time.monotonic() - start, "scope": scope.report()}), flush=True)


if __name__ == "__main__":
    main()
