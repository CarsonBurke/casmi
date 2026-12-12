"""Receipts that a Kaggle bundle passed its local end-to-end run, and the check a push makes against them.

A bundle is the kernel file and the datasets it mounts. Its identity (`bundle_id`) is the SHA-256 of the kernel and of
each dataset's `casmi-release.json` (the manifest that pins every file's digest), keyed by the dataset's Kaggle id:
on Kaggle the slug the kernel attaches, locally the id in the staged copy's `dataset-metadata.json` (a local copy's
directory may have another name, e.g. `data/kaggle/assets` is `marvintmb/casmi-assets`).

- `write SCRATCH`: run by `local_e2e.sh` once the kernel exits 0. It requires the submission the run wrote to answer
  every row of the test cut's sample, then records the receipt at `RECEIPTS/<bundle id>.json`, or for a stress set
  (`STRESS_SET=NAME`, `STRESS`) at `RECEIPTS/<bundle id>.<NAME>.json`, once the run's test set is that set's pinned one.
- `check KERNEL_METADATA KERNEL_FILE`: run by `push_arm.sh` before it pushes. It downloads each attached dataset's
  `casmi-release.json` from Kaggle, the version the push would mount, and exits non-zero unless receipts hold that
  exact bundle: its e2e and every stress set's. A local copy that differs from the upload, or a dataset never uploaded,
  fails it.

Added after probe C (2026-11-22): its kernel was pushed while its local e2e (23157) was still queued. The e2e then
failed on omni's config validation, and the Kaggle run had already spent 2 T4-h on the same failure.

The stress sets were added after v7 (58747217): it passed this e2e and its commit run, then raised on the scoring
rerun's hidden set. They are `scripts/kaggle/stress_sets.py`'s, which regenerates them byte for byte:
- `ood`: hidden-like adducts and edge cases;
- `big`: 3x the visible size.
A stress run is a commit run, and a commit run with any stage fallen back fails (`casmi_w1_writer.py`). So a stress
receipt says the bundle answered the set with every stage it has.

usage: bundle_receipt.py write SCRATCH
       bundle_receipt.py check KERNEL_METADATA KERNEL_FILE
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RECEIPTS = Path("/home/marvin/Documents/repositories/casmi/data/kaggle/receipts")
RELEASE = "casmi-release.json"
# A sealed inverse catalogue (`casmi.inverse.catalogue`) carries no release manifest: its own manifest pins every
# shard file's digest, and the overlay pins that manifest's digest, so it is the catalogue's identity.
CATALOGUE = "casmi-inverse-catalogue.json"
COMPETITION = "competition"  # the competition mount, which is not a dataset of ours
DENSE_MORGAN = "marvintmb/casmi-isomers-morgan2"
COMPACT_MORGAN = Path("data/e2s/morgan_rows")
COMPACT_FILES = ("meta.json", "count.npy", "hash.npy", "block_start.npy", "gaps.bin")
DB = Path("data/db/structures.parquet")
STRESS_ROOT = RECEIPTS.parent.parent / "tmp/kaggle_stress"  # where `stress_sets.py` writes them
# Each stress set by the SHA-256 of its test.parquet, as `stress_sets.py` writes it.
STRESS = {"ood": "1819a6accdb73db1e3e6383cb19cd99b409b57e5e49d7b6bbdda2268165b54e1",
          "big": "ddb7d977c4ee5d2dafc8d9429b7f6f69091152700d3f9663c20ce4e0407a01b2"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matches_file(path: Path, receipt: dict) -> bool:
    if path.stat().st_size != receipt["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == receipt["sha256"]


def replace_dataset(sources: list[str], prefix: str, slug: str) -> list[str]:
    """Select a replacement for the one inherited dataset matched by prefix."""
    if not slug:
        return sources
    matched = [s for s in sources if s.startswith(f"marvintmb/{prefix}")]
    if len(matched) != 1:
        raise ValueError(f"expected one dataset with prefix {prefix}: {matched}")
    return [f"marvintmb/{slug}" if s == matched[0] else s for s in sources]


def prefer_compact_morgan(sources: list[str], root: Path) -> list[str]:
    """Omit the default dense attachment only for a locally sealed, database-bound compact overlay.

    The subsequent upload check still requires the exact dataset manifests and a passing e2e receipt.
    """
    overlay = [s.removeprefix("marvintmb/") for s in sources if s.startswith("marvintmb/casmi-overlay-")]
    if DENSE_MORGAN not in sources or len(overlay) != 1 or Path(overlay[0]).name != overlay[0]:
        return sources
    overlay = root / overlay[0]
    try:
        header = overlay / "casmi-overlay.json"
        marker = json.loads(header.read_text()).get("compact_morgan", {})
        if marker.get("format") != "morgan-rows-v1":
            return sources
        files = json.loads((overlay / RELEASE).read_text())["files"]
        db_bundle = overlay if (overlay / DB).is_file() else root / "assets"
        db = json.loads((db_bundle / RELEASE).read_text())["files"][DB.as_posix()]
        paths = [Path("casmi-overlay.json"), Path("src/casmi/models/generate/morgan_rows.py"),
                 *(COMPACT_MORGAN / name for name in COMPACT_FILES)]
        meta = json.loads((overlay / COMPACT_MORGAN / "meta.json").read_text())
        if (meta.get("format") != marker["format"] or meta.get("fingerprint") != "morgan2-2048 bits"
                or meta["source"]["database"]["sha256"] != db["sha256"]
                or marker["database_sha256"] != db["sha256"]
                or not all(matches_file(overlay / rel, files[rel.as_posix()]) for rel in paths)
                or not matches_file(db_bundle / DB, db)):
            return sources
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return sources
    return [source for source in sources if source != DENSE_MORGAN]


def bundle_id(kernel: str, datasets: dict[str, str]) -> str:
    """The identity of a kernel (its SHA-256) mounting `datasets` (name -> its release manifest's SHA-256)."""
    text = json.dumps({"kernel": kernel, "datasets": dict(sorted(datasets.items()))}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def answered(submission: Path, sample: Path) -> None:
    """Raises unless `submission` answers every row `sample` asks for."""
    with sample.open() as f:
        reader = csv.reader(f)
        key = next(reader)[0]
        wanted = {row[0] for row in reader}
    with submission.open() as f:
        reader = csv.DictReader(f)
        rows = {row[key]: row for row in reader}
    missing = wanted - rows.keys()
    blank = [k for k in wanted & rows.keys() if not all(v.strip() for v in rows[k].values())]
    if missing or blank:
        raise SystemExit(f"bundle_receipt: {submission} leaves {len(missing)} rows missing and {len(blank)} blank")


def write(scratch: Path) -> Path:
    inputs = scratch / "input"
    datasets = {}
    for mount in sorted(inputs.iterdir()):
        if mount.name == COMPETITION:
            continue
        release, meta = next((mount / n for n in (RELEASE, CATALOGUE) if (mount / n).is_file()), None), mount / "dataset-metadata.json"
        if release is None or not meta.is_file():
            raise SystemExit(f"bundle_receipt: {mount} has no {RELEASE} (or {CATALOGUE}) or dataset-metadata.json, so "
                             "its bundle has no identity")
        datasets[json.loads(meta.read_text())["id"]] = sha256(release)
    answered(scratch / "work/submission.csv", inputs / COMPETITION / "sample_submission.csv")
    kernel = sha256(scratch / "kernel.py")
    ident = bundle_id(kernel, datasets)
    test = sha256(inputs / COMPETITION / "test.parquet")
    stress = os.environ.get("STRESS_SET")
    if stress is not None and STRESS.get(stress) != test:
        raise SystemExit(f"bundle_receipt: the run's test set is not stress set {stress!r} "
                         f"({test[:16]} against {STRESS.get(stress, 'no such set')[:16]})")
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    out = RECEIPTS / (f"{ident}.json" if stress is None else f"{ident}.{stress}.json")
    out.write_text(json.dumps({"bundle": ident, "kernel": kernel, "datasets": datasets, "scratch": str(scratch),
                               "test": str((inputs / COMPETITION).resolve()), "test_sha256": test, "stress": stress,
                               "warm": os.environ.get("WARM", "0") == "1",
                               "passed": time.strftime("%Y-%m-%d %H:%M:%S %Z")}, indent=1) + "\n")
    print(f"bundle_receipt: passed bundle {ident[:16]} recorded at {out}", flush=True)
    return out


def kaggle_release(slug: str, scratch: Path) -> str:
    """The SHA-256 of `slug`'s current casmi-release.json on Kaggle (the version a push mounts), or of its
    `CATALOGUE` manifest for a sealed inverse catalogue."""
    out = scratch / slug.replace("/", "__")
    out.mkdir()
    tried = []
    for name in (RELEASE, CATALOGUE):
        run = subprocess.run(["kaggle", "datasets", "download", slug, "-f", name, "-p", str(out), "--force"],
                             capture_output=True, text=True)
        if not run.returncode and (out / name).is_file():
            return sha256(out / name)
        tried.append(f"{name}: {run.stdout}{run.stderr}")
    raise SystemExit(f"bundle_receipt: could not read {slug}'s {RELEASE} or {CATALOGUE} from Kaggle:\n" + "\n".join(tried))


def check(metadata: Path, kernel_file: Path) -> str:
    meta = json.loads(metadata.read_text())
    with tempfile.TemporaryDirectory(prefix="bundle-receipt-", dir=RECEIPTS.parent.parent / "tmp") as scratch:
        datasets = {slug: kaggle_release(slug, Path(scratch)) for slug in meta["dataset_sources"]}
    ident = bundle_id(sha256(kernel_file), datasets)
    receipt = RECEIPTS / f"{ident}.json"
    if not receipt.is_file():
        near = []
        for f in sorted(RECEIPTS.glob("*.json")):
            r = json.loads(f.read_text())
            if r.get("stress") is None and set(r["datasets"]) == set(datasets):
                diff = [n for n in datasets if r["datasets"][n] != datasets[n]]
                near.append(f"  {f.name[:16]} ({r['passed']}): differs in "
                            f"{', '.join(diff + (['kernel'] if r['kernel'] != sha256(kernel_file) else [])) or 'nothing'}")
        raise SystemExit(f"bundle_receipt: no passing local e2e for bundle {ident[:16]} "
                         f"({', '.join(sorted(datasets))} as uploaded, and this kernel). Run local_e2e.sh on it first."
                         + ("\nreceipts over the same datasets:\n" + "\n".join(near) if near else "")
                         + "\nA dataset version uploaded minutes ago can still download as its previous version after "
                           "`kaggle datasets status` says ready (C's overlay, 2026-11-22): retry before restaging.")
    r = json.loads(receipt.read_text())
    print(f"bundle_receipt: bundle {ident[:16]} passed its local e2e at {r['passed']} ({r['scratch']})", flush=True)
    missing = [name for name in STRESS if not (RECEIPTS / f"{ident}.{name}.json").is_file()]
    waived = os.environ.get("STRESS_WAIVED")
    if missing and waived:
        print(f"bundle_receipt: WAIVED stress set(s) {', '.join(missing)} for bundle {ident[:16]}: {waived}", flush=True)
    elif missing:
        raise SystemExit(f"bundle_receipt: bundle {ident[:16]} has not passed stress set(s) {', '.join(missing)}: "
                         f"run scripts/kaggle/stress_e2e.sh on it first")
    for name in (n for n in STRESS if n not in missing):
        stressed = json.loads((RECEIPTS / f"{ident}.{name}.json").read_text())
        print(f"bundle_receipt: bundle {ident[:16]} passed stress set {name} at {stressed['passed']}", flush=True)
    return ident


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "write":
        write(Path(sys.argv[2]).resolve())
    elif len(sys.argv) == 4 and sys.argv[1] == "check":
        check(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
