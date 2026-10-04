"""Kaggle submission kernel: install pinned wheels, lay out the casmi tree with the private assets,
convert the (hidden, at scoring time) test set and write /kaggle/working/submission.csv.

An attached overlay dataset (`kaggle/build_assets.py --overlay`, marked by `casmi-overlay.json`)
replaces the assets' source tree, and their inverse model and ranker if it carries them.

Inputs are found by file name anywhere under the input root, since mount paths differ between
competition and dataset versions. CASMI_INPUT / CASMI_WORK / CASMI_TREE override the roots for
local testing.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT = Path(os.environ.get("CASMI_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("CASMI_WORK", "/kaggle/working"))  # notebook output: submission.csv only
TREE = Path(os.environ.get("CASMI_TREE", "/tmp/casmi"))  # code and intermediate data
MODE = os.environ.get("CASMI_MODE", "ranker")  # an overlay's "mode" takes precedence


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
    overlay = find("casmi-overlay.json").parent if glob.glob(f"{INPUT}/**/casmi-overlay.json", recursive=True) else None
    shutil.copytree((overlay or assets) / "src", tree / "src")
    own_models = overlay is not None and (overlay / "data/models").exists()
    for root in [assets] + ([overlay] if overlay else []):
        for f in (root / "data").rglob("*"):
            if not f.is_file() or (root == assets and own_models and "models" in f.relative_to(root / "data").parts[:1]):
                continue
            dst = tree / f.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.unlink(missing_ok=True)
            dst.symlink_to(f)
    mode = json.loads((overlay / "casmi-overlay.json").read_text()).get("mode", MODE) if overlay else MODE
    print("source:", overlay or assets, "mode:", mode, flush=True)
    print("models:", *sorted(str(p.relative_to(tree)) + " -> " + str(p.resolve()) for p in (tree / "data/models").rglob("*")
                             if p.is_symlink()), sep="\n  ", flush=True)

    test = find("test.parquet")
    env = {**os.environ, "PYTHONPATH": str(tree / "src")}

    def run(*args: object) -> None:
        print("+", *args, flush=True)
        subprocess.run([sys.executable, "-m", *map(str, args)], check=True, env=env, cwd=tree)

    run("casmi.data.test_set", "--src", test)
    run("casmi.submit", "--mode", mode, "--sample", test.parent / "sample_submission.csv",
        "--out", WORK / "submission.csv")


if __name__ == "__main__":
    main()
