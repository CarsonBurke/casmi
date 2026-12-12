"""Exercise the generated Compass script with a local mirror of the mounted release."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from casmi import usage
from scripts.kaggle import v13_compass_stub as stage

ROOT = stage.ROOT
TEMP = ROOT / "verify"
INPUT = TEMP / "input"
OUTPUT = TEMP / "output"
SOURCES = Path("data/kaggle").resolve()


def mount():
    INPUT.mkdir(parents=True)
    OUTPUT.mkdir()
    for dataset in (
        "assets",
        "casmi-torch-site",
        "casmi-overlay-s2o-nbl-mk-em1-fast-safe-fix",
        "casmi-writer-c2-slotfill-safe-nr",
        "casmi-isomers-morgan2",
    ):
        (INPUT / dataset).symlink_to(SOURCES / dataset)
    for name, path in (
        ("package-v7", "data/tmp/kaggle_c3_live_20261126/package-v7"),
        ("competition", "data/raw/competition"),
    ):
        (INPUT / name).symlink_to(Path(path).resolve())
    # The developer tree has untracked bytecode. Mirror only the signed Kaggle artifact names.
    source = stage.parent.DATA.resolve()
    doc = json.loads((source / "casmi-release.json").read_bytes())
    for relative in [*doc["files"], "casmi-release.json"]:
        out = INPUT / source.name / relative
        out.parent.mkdir(exist_ok=True, parents=True)
        out.symlink_to(source / relative)
    spec = stage.material()[0]
    target = INPUT / "models" / spec["mount"]
    target.parent.mkdir(parents=True)
    target.symlink_to(stage.COMPASS / "model")


def kernel():
    doc = json.loads((ROOT / "release.json").read_bytes())
    spec, _, body, original = stage.material()
    path = ROOT / "kernel/v13_discovery.py"
    raw = stage.parent._verified(path, doc["files"][path.name])
    if raw.decode() != stage.wrap(body, original, spec["weights"]):
        raise ValueError("staged script differs from build")
    os.environ.update(CASMI_TREE=str(TEMP / "tree"), CASMI_WORK=str(OUTPUT), CASMI_INPUT=str(INPUT))
    if "KAGGLE_IS_COMPETITION_RERUN" in os.environ:
        raise ValueError("visible test only")
    return path


def verify():
    mount()
    path = kernel()
    subprocess.run([sys.executable, "-I", "-B", str(path)], check=True)
    record = json.loads((OUTPUT / "commit_stub_receipt.json").read_bytes())
    csv = stage.sha((OUTPUT / "submission.csv").read_bytes())
    if csv != "210bb8deb556e8ac7b6ca1636775a01bc94d59c87c94fad5a3bdca164e70bb83":
        raise ValueError("different placeholder file")
    if set(p.name for p in OUTPUT.iterdir()) != {"commit_stub_receipt.json", "submission.csv"}:
        raise ValueError("unexpected persisted output")
    return dict(
        release=stage.sha((ROOT / "release.json").read_bytes()),
        stub=csv,
        record=record,
        receipt=stage.sha((OUTPUT / "commit_stub_receipt.json").read_bytes()),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = verify()
    result.update(scope=scope.report(), process=usage.process())
    with (ROOT / "integration.json").open("x") as dst:
        json.dump(result, dst, indent=2, sort_keys=True)
    print(result["scope"], flush=True)
    shutil.rmtree(INPUT)
