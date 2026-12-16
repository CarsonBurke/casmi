"""Fetch and verify the Kaggle inputs this submission ran on.

`fetch` downloads the GitHub release archives (model weights, configs and staged code) and unpacks each into
`DEST/<dataset>/`, mirroring the Kaggle dataset layout. `verify` checks every file of every attached dataset
against `release/kaggle/<dataset>.tsv` and prints the Kaggle command for whatever is still missing (bulk data that
only lives on Kaggle). Point the kernel at `DEST` with `CASMI_INPUT=DEST`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "assets.json").read_text())


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def slug(ref: str) -> str:
    return ref.split("/", 1)[1]


def listing(ref: str) -> list[tuple[str, int, str]]:
    rows = []
    for line in (HERE / "kaggle" / f"{slug(ref)}.tsv").read_text().splitlines():
        digest, size, rel = line.split("\t", 2)
        rows.append((rel, int(size), digest))
    return rows


def download(url: str, dst: Path, size: int, digest: str) -> None:
    if dst.is_file() and dst.stat().st_size == size and sha256(dst) == digest:
        print(f"cached   {dst.name}")
        return
    print(f"download {url}")
    part = dst.with_name(dst.name + ".part")
    with urllib.request.urlopen(url) as response, part.open("wb") as out:
        shutil.copyfileobj(response, out, 1 << 24)
    if part.stat().st_size != size or sha256(part) != digest:
        part.unlink()
        raise SystemExit(f"checksum mismatch for {url}")
    part.replace(dst)


def fetch(dest: Path, cache: Path, keep: bool, release_url: str) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    for ref, dataset in SPEC["datasets"].items():
        asset = dataset.get("github")
        if asset is None:
            continue
        archive = cache / asset["name"]
        download(f"{release_url}/{asset['name']}", archive, asset["bytes"], asset["sha256"])
        target = dest / slug(ref)
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tar:
            tar.extractall(target, filter="data")
        print(f"unpacked {asset['name']} -> {target}")
        if not keep:
            archive.unlink()


def verify(dest: Path) -> bool:
    complete = True
    for ref, dataset in SPEC["datasets"].items():
        root = dest / slug(ref)
        missing, bad, ok = [], [], 0
        for rel, size, digest in listing(ref):
            path = root / rel
            if not path.is_file():
                missing.append(rel)
            elif path.stat().st_size != size or sha256(path) != digest:
                bad.append(rel)
            else:
                ok += 1
        optional = dataset["role"] == "optional cache"
        state = "complete" if not missing and not bad else "optional" if optional and not bad else "INCOMPLETE"
        print(f"{state:10} {ref} v{dataset['version']} ({dataset['role']}): {ok} ok, {len(missing)} missing, {len(bad)} mismatched")
        for rel in bad:
            print(f"           mismatch {rel}")
        if missing or bad:
            complete = complete and optional and not bad
            print(f"           kaggle datasets download {ref} --unzip -p {root}")
    return complete


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("fetch", "verify"))
    parser.add_argument("--dest", type=Path, required=True, help="directory to lay the datasets out in")
    parser.add_argument("--cache", type=Path, help="where to keep downloaded archives (default: DEST/.archives)")
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--release-url", default=SPEC["release_url"], help="mirror of the GitHub release assets")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.dest, args.cache or args.dest / ".archives", args.keep_archives, args.release_url)
    sys.exit(0 if verify(args.dest) else 1)


if __name__ == "__main__":
    main()
