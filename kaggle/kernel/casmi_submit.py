"""Kaggle submission kernel: install pinned wheels, lay out the casmi tree with the private assets,
convert the (hidden, at scoring time) test set and write /kaggle/working/submission.csv.

An attached overlay dataset (`kaggle/build_assets.py --overlay`, marked by `casmi-overlay.json`)
replaces the assets' source tree, and their inverse model and ranker if it carries them.

Inputs are found by file name anywhere under the input root, since mount paths differ between
competition and dataset versions. CASMI_INPUT / CASMI_WORK / CASMI_TREE override the roots for
local testing. If the pipeline fails, a valid submission of wrong answers is written (`write_fallback`).
"""

import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import traceback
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


# The visible placeholder test (400 molecules, 1,213 spectra copied from the training data), by its
# spectra. A commit run sees only this file; the pipeline's two hours there score nothing and delay the
# rerun on the hidden test, which the local rehearsal already covers (data/tmp/kaggle_dry/run.sh). The
# scoring rerun, which Kaggle marks in the environment, always runs the pipeline, whatever its test holds.
RERUN = "KAGGLE_IS_COMPETITION_RERUN"
PLACEHOLDER = "b75411f9612f0288b78658d86ca7a519561ddb03ab481f38697a485cfd602924"


def is_placeholder(test: Path) -> bool:
    import hashlib

    import pyarrow.parquet as pq

    rows = pq.read_table(test, columns=["molecule_id", "spectrum_id", "ms2_mzs"]).to_pylist()
    # Null-safe: a test with a null peak list or m/z (the placeholder has none) must not stop the notebook here.
    mzs = [[x for x in r["ms2_mzs"] or [] if x is not None] for r in rows]
    lines = sorted(f"{r['molecule_id']}|{r['spectrum_id']}|{len(m)}|{sum(m):.4f}" for r, m in zip(rows, mzs, strict=True))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest() == PLACEHOLDER


# Kaggle shows nothing of the scoring rerun but its outcome, and a notebook that leaves no valid file there
# fails as "incorrect format" whatever went wrong. So a failed pipeline still writes a valid submission whose
# every answer is wrong: a score of zero then says the pipeline failed on the hidden test, not the file.
FALLBACK = "CCO"


def write_fallback(sample: Path, out: Path) -> None:
    with sample.open(newline="") as f:
        ids = [row["molecule_id"] for row in csv.DictReader(f)]
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        w.writerows([i, FALLBACK] for i in ids)
    print(f"pipeline failed: wrote the fallback submission ({len(ids)} rows, every answer {FALLBACK})", flush=True)


def main() -> None:
    test = find("test.parquet")
    if not os.environ.get(RERUN) and not os.environ.get("CASMI_FULL") and is_placeholder(test):
        shutil.copy(test.parent / "sample_submission.csv", WORK / "submission.csv")
        print("placeholder test: the sample submission is written; the pipeline runs on the hidden test", flush=True)
        return
    try:
        pipeline(test)
    except Exception:  # noqa: BLE001  (the rerun's log is never shown: what failed can only surface as the score)
        traceback.print_exc()
        write_fallback(test.parent / "sample_submission.csv", WORK / "submission.csv")


def pipeline(test: Path) -> None:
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
    print("source:", overlay or assets, "mode:", mode, "rerun:", bool(os.environ.get(RERUN)), flush=True)
    print("models:", *sorted(str(p.relative_to(tree)) + " -> " + str(p.resolve()) for p in (tree / "data/models").rglob("*")
                             if p.is_symlink()), sep="\n  ", flush=True)

    env = {**os.environ, "PYTHONPATH": str(tree / "src")}

    def run(*args: object) -> None:
        print("+", *args, flush=True)
        subprocess.run([sys.executable, "-m", *map(str, args)], check=True, env=env, cwd=tree)

    run("casmi.data.test_set", "--src", test)
    run("casmi.submit", "--mode", mode, "--sample", test.parent / "sample_submission.csv",
        "--out", WORK / "submission.csv")


if __name__ == "__main__":
    main()
