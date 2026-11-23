"""Receipts that a Kaggle bundle passed its local end-to-end run, and the check a push makes against them.

A bundle is the kernel file and the datasets it mounts. Its identity (`bundle_id`) is the SHA-256 of the kernel and of
each dataset's `casmi-release.json` (the manifest that pins every file's digest), keyed by the dataset's Kaggle id:
on Kaggle the slug the kernel attaches, locally the id in the staged copy's `dataset-metadata.json` (a local copy's
directory may have another name, e.g. `data/kaggle/assets` is `marvintmb/casmi-assets`).

- `write SCRATCH`: run by `local_e2e.sh` once the kernel exits 0. It requires the submission the run wrote to answer
  every row of the test cut's sample, then records the receipt at `RECEIPTS/<bundle id>.json`.
- `check KERNEL_METADATA KERNEL_FILE`: run by `push_arm.sh` before it pushes. It downloads each attached dataset's
  `casmi-release.json` from Kaggle, the version the push would mount, and exits non-zero unless a receipt holds that
  exact bundle. A local copy that differs from the upload, or a dataset never uploaded, fails it.

Added after probe C (2026-11-22): its kernel was pushed while its local e2e (23157) was still queued. The e2e then
failed on omni's config validation, and the Kaggle run had already spent 2 T4-h on the same failure.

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
COMPETITION = "competition"  # the competition mount, which is not a dataset of ours


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
        release, meta = mount / RELEASE, mount / "dataset-metadata.json"
        if not release.is_file() or not meta.is_file():
            raise SystemExit(f"bundle_receipt: {mount} has no {RELEASE} or dataset-metadata.json, so its bundle has "
                             "no identity")
        datasets[json.loads(meta.read_text())["id"]] = sha256(release)
    answered(scratch / "work/submission.csv", inputs / COMPETITION / "sample_submission.csv")
    kernel = sha256(scratch / "kernel.py")
    ident = bundle_id(kernel, datasets)
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    out = RECEIPTS / f"{ident}.json"
    out.write_text(json.dumps({"bundle": ident, "kernel": kernel, "datasets": datasets, "scratch": str(scratch),
                               "test": str((inputs / COMPETITION).resolve()),
                               "warm": os.environ.get("WARM", "0") == "1",
                               "passed": time.strftime("%Y-%m-%d %H:%M:%S %Z")}, indent=1) + "\n")
    print(f"bundle_receipt: passed bundle {ident[:16]} recorded at {out}", flush=True)
    return out


def kaggle_release(slug: str, scratch: Path) -> str:
    """The SHA-256 of `slug`'s current casmi-release.json on Kaggle (the version a push mounts)."""
    out = scratch / slug.replace("/", "__")
    out.mkdir()
    run = subprocess.run(["kaggle", "datasets", "download", slug, "-f", RELEASE, "-p", str(out), "--force"],
                         capture_output=True, text=True)
    if run.returncode or not (out / RELEASE).is_file():
        raise SystemExit(f"bundle_receipt: could not read {slug}'s {RELEASE} from Kaggle:\n{run.stdout}{run.stderr}")
    return sha256(out / RELEASE)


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
            if set(r["datasets"]) == set(datasets):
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
