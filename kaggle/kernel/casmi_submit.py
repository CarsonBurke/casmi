"""Kaggle submission kernel: install pinned wheels, lay out the casmi tree with the private assets,
convert the (hidden, at scoring time) test set and write /kaggle/working/submission.csv.

Inputs are found by file name anywhere under the input root, since mount paths differ between
competition and dataset versions. CASMI_INPUT / CASMI_WORK / CASMI_TREE override the roots for
local testing.
"""

import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT = Path(os.environ.get("CASMI_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("CASMI_WORK", "/kaggle/working"))  # notebook output: submission.csv only
TREE = Path(os.environ.get("CASMI_TREE", "/tmp/casmi"))  # code and intermediate data
MODE = os.environ.get("CASMI_MODE", "ranker")


def find(name: str) -> Path:
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {INPUT}")
    return Path(hits[0])


def main() -> None:
    assets = find("casmi-assets.json").parent
    wheels = sorted(glob.glob(f"{assets}/wheels/*.whl"))
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True)

    tree = TREE
    shutil.copytree(assets / "src", tree / "src", dirs_exist_ok=True)
    for f in (assets / "data").rglob("*"):
        if f.is_file():
            dst = tree / f.relative_to(assets)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.unlink(missing_ok=True)
            dst.symlink_to(f)

    test = find("test.parquet")
    env = {**os.environ, "PYTHONPATH": str(tree / "src")}

    def run(*args: object) -> None:
        print("+", *args, flush=True)
        subprocess.run([sys.executable, "-m", *map(str, args)], check=True, env=env, cwd=tree)

    run("casmi.data.test_set", "--src", test)
    run("casmi.submit", "--mode", MODE, "--sample", test.parent / "sample_submission.csv",
        "--out", WORK / "submission.csv")


if __name__ == "__main__":
    main()
