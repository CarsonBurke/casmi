"""Publish a qualified full catalogue and its pinned overlay as private Kaggle inputs."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

from casmi.inverse.catalogue import MANIFEST, payload_roots
from casmi.receipt import file_digest
from casmi.usage import Scope

OVERLAY = "casmi-overlay.json"
METADATA = "dataset-metadata.json"
REPLAY_INPUTS = (
    "src/casmi/cache.py",
    "src/casmi/inverse/catalogue.py",
    "src/casmi/inverse/score.py",
    "data/models/inverse.pt",
)


def kaggle(*args, capture=False, check=True):
    return subprocess.run(["kaggle", "datasets", *map(str, args)], check=check, text=True, capture_output=capture)


def dataset(path: Path) -> str:
    return json.loads((path / METADATA).read_text())["id"]


def wait_for_marker(slug: str, marker: Path, seconds: int) -> bool:
    expected = file_digest(marker)
    deadline = time.monotonic() + seconds
    with tempfile.TemporaryDirectory(prefix=".kaggle-verify-", dir=marker.parent.parent) as scratch:
        remote = Path(scratch) / marker.name
        while True:
            result = kaggle("download", slug, "-f", marker.name, "-p", scratch, "--force", "-q",
                            capture=True, check=False)
            if result.returncode == 0 and remote.is_file() and file_digest(remote) == expected:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(25, remaining))


def remote_files(slug: str) -> dict[str, int]:
    files, token = {}, None
    while True:
        args = () if token is None else ("--page-token", token)
        response = kaggle("files", slug, "--format", "json", "--page-size", 200, *args, capture=True)
        token_match = re.search(r"^Next Page Token = (.+)$", response.stderr + "\n" + response.stdout, re.MULTILINE)
        body = re.sub(r"^Next Page Token = .*\n", "", response.stdout, flags=re.MULTILINE)
        page = {row["name"]: row["size"] for row in json.loads(body)}
        if files.keys() & page.keys():
            raise ValueError("Kaggle repeated a catalogue file while paging")
        files.update(page)
        if token_match is None:
            return files
        token = token_match[1].strip()


def publish(package: Path, overlay: Path, parity: Path, catalogue: Path):
    marker = package / MANIFEST
    pin = file_digest(marker)["sha256"]
    qualified = json.loads(parity.read_text())
    if (qualified["queries"] != 40 or not qualified["byte_identical"] or qualified["catalogue_sha256"] != pin
            or qualified["inputs"] != {name: file_digest(overlay / name) for name in REPLAY_INPUTS}):
        raise ValueError("the full catalogue and overlay need a matching issued-list qualification")
    manifest = json.loads(marker.read_text())
    rows = manifest["rows"]
    binding = json.loads((overlay / OVERLAY).read_text())
    if (rows != manifest["catalogue_rows"] or manifest["row_cap"] is not None
            or marker.read_bytes() != (catalogue / MANIFEST).read_bytes() or binding["inverse_catalogue_sha256"] != pin):
        raise ValueError("package and overlay must bind the full sealed catalogue")
    slug, overlay_slug = dataset(package), dataset(overlay)
    if slug != manifest["dataset_id"]:
        raise ValueError("the Kaggle slug differs from the sealed catalogue")
    packed_bytes = sum(p.stat().st_size for p in package.iterdir() if p.name != METADATA)
    print(json.dumps({"dataset": slug, "rows": rows, "upload_bytes": packed_bytes, "manifest_sha256": pin}), flush=True)

    # Only add one version to the retained private transport pilot.
    state = json.loads(kaggle("status", slug, "--format", "json", capture=True).stdout)
    version = state["current_version_number"]
    if version == 1 and state["status"] == "ready":
        kaggle("version", "-p", package, "--keep-tabular", "--quiet", "-m", f"Full {rows:,}-row catalogue, SHA-256 {pin}")
    elif version != 2:
        raise ValueError(f"unexpected Kaggle catalogue state: {state}")
    versioned_slug = f"{slug}/2"
    if not wait_for_marker(versioned_slug, marker, seconds=3600):
        raise TimeoutError(f"Kaggle did not serve the pinned catalogue {versioned_slug}")

    # Kaggle expands each archive under its own stem. Validate every path and length after ingestion.
    roots = payload_roots(package, manifest["shards"])
    want = {f"{roots[name.split('/', 1)[0]].name}/{name}": f["bytes"] for name, f in manifest["files"].items()}
    want[MANIFEST] = marker.stat().st_size
    if remote_files(versioned_slug) != want:
        raise ValueError("Kaggle's expanded catalogue inventory differs from the pinned package")

    if not wait_for_marker(overlay_slug, overlay / OVERLAY, seconds=0):
        kaggle("create", "-p", overlay, "--keep-tabular", "--dir-mode", "zip", "--quiet")
        if not wait_for_marker(overlay_slug, overlay / OVERLAY, seconds=1800):
            raise TimeoutError(f"Kaggle did not serve the pinned overlay {overlay_slug}")
    return {"dataset": slug, "overlay": overlay_slug, "rows": rows, "upload_bytes": packed_bytes,
            "manifest_sha256": pin, "verified_payload_files": len(want)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "overlay", "parity", "catalogue"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    with Scope(interval=2) as scope:
        state = publish(args.package, args.overlay, args.parity, args.catalogue)
    print(json.dumps(state | {"scope": scope.report(), "wall_s": time.monotonic() - started}), flush=True)


if __name__ == "__main__":
    main()
