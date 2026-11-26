"""Stage local C3 runtime assets by allowlist, without evaluation tapes or fit datasets."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from casmi import receipt
from casmi.isoformer.c3_router import FORMAT, READERS, model_paths

ROOT = Path("data/tmp/kaggle_c3_live_20261126")
WRITER = Path("data/tmp/writer_analog_20261124/runs/analog_v4_24k/best.pt")
FORMULA = Path("data/tmp/c3_formula_fit_20261125")
INDEX = Path("data/e2s/isomers")
HEAD = Path("runs/isoformer/stage3-v2clean-rag/ema_fixed.pt")
BASE = Path("runs/omni/omni-np/v2-clean/ema_9627.pt")
SOURCE = ("c3_analog.py", "c3_infer.py", "c3_pipeline.py")


def read(p: Path) -> dict:
    return json.loads(p.read_text())


def place(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.stat().st_size < 1 << 20:
        shutil.copyfile(src, dest)
    else:
        subprocess.run(["cp", "--reflink=always", "--", str(src.resolve()), str(dest)], check=True)


def stage(out: Path, bank: Path) -> None:
    lineage = ROOT / "lineage/analog_v4_24k_release.json"
    model = ROOT / "placement/placement.json"
    binding = read(lineage)
    if (binding["format"] != "c3-writer-v4-24k-release-v1" or
            receipt.file_digest(WRITER) != binding["inputs"]["checkpoint"]):
        raise ValueError("checkpoint is outside the independently audited v4 release")
    contract = read(bank / "analog-bank.json")
    if contract["config"]["cohort"] != binding["config"]["cohort_sha256"]:
        raise ValueError("donor bank is outside the audited v4 cohort")
    fit = read(FORMULA / "fit/manifest.json")
    model_name = f"{fit['config']['winner']}.txt"
    files = {
        "writer/run/best.pt": WRITER, "writer/lineage.json": lineage, "placement.json": model,
        "router/head.pt": HEAD, "router/backbone.pt": BASE,
        "formula/fit/manifest.json": FORMULA / "fit/manifest.json",
        f"formula/fit/{model_name}": FORMULA / "fit" / model_name,
        "formula/features/manifest.json": FORMULA / "features/manifest.json",
    }
    for name in ("meta.json", "group_mass.npy", "group_formula.npy"):
        files[f"formula/index/{name}"] = INDEX / name
    for name in (*contract["outputs"], "analog-bank.json"):
        if Path(name).name != name:
            raise ValueError("invalid guarded donor asset name")
        files[f"writer/bank/{name}"] = bank / name
    files.update({f"kaggle/writer/{name}": Path("kaggle/writer") / name for name in SOURCE})
    for name in ("build_analog_store_v4_clean.py", "stage1_guided_decode.py"):
        files[f"scripts/aligned/{name}"] = Path("scripts/aligned") / name
    out.mkdir(parents=True)
    for rel, path in files.items():
        place(path, out / rel)
    for path in sorted(Path("src/casmi").rglob("*.py")):
        place(path, out / path)
    receipt.write(out / "router/router.json", {
        "format": FORMAT, "ablation": "no-rag", "readers": list(READERS),
        "checkpoint": "head.pt", "backbone": "backbone.pt",
    })
    model_paths(out / "router")
    hashes = {p.relative_to(out).as_posix(): receipt.file_digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    receipt.write(out / "casmi-c3-local.json", {
        "format": "casmi-c3-local-v1", "status": "local-qualification",
        "checkpoint_sha256": binding["inputs"]["checkpoint"]["sha256"],
        "legacy_policy": {"top": 500, "weight": 2, "policy": "fused"},
        "files": hashes,
    })
    print({"files": len(hashes), "bytes": sum(d["bytes"] for d in hashes.values()), "staged": str(out)}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bank", type=Path, default=ROOT / "writer/bank_fit_only")
    args = ap.parse_args()
    stage(args.out, args.bank)
