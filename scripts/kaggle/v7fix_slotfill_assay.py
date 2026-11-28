"""Score a signed physical slice with the frozen C2 writer and v7-fix answer reader."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.kaggle.v7fix_clean_append import H1, PINNED
from scripts.kaggle.v7fix_clean_slotfill_h1 import ARMS, BUNDLE, BUNDLE_SHA
from scripts.specworld.read_union_incumbent import _artifact, _read

FORMAT = "casmi-v7fix-clean-slotfill-assay-v1"
ROOT = Path(__file__).resolve().parents[2]


def run(args: argparse.Namespace) -> None:
    if not os.environ.get("MLQ_JOB_ID"):
        raise ValueError("frozen C2 scoring requires mlq and gpuscope")
    if not 1 <= args.workers <= min(8, len(os.sched_getaffinity(0))):
        raise ValueError("workers must fit the admitted CPU affinity and native cap")
    if args.out.exists():
        raise FileExistsError(args.out)
    inputs = Inputs()
    plan = inputs.bind(args.plan)
    ranked, queries, offers = (
        inputs.bind(getattr(args, name), getattr(args, f"{name}_sha256"))
        for name in ("ranked", "queries", "offers")
    )
    bundle, mirror = args.data / BUNDLE, args.frozen
    release = _read(inputs, bundle / "casmi-release.json", BUNDLE_SHA)
    for name, expected in release["files"].items():
        path = mirror / "src-writer" / name.removeprefix("src/") if name.startswith("src/") else bundle / name
        inputs.bind(path, expected)
    for name in ("rank.py", "submit.py"):
        filename = f"src/casmi/{name}"
        inputs.bind(mirror / filename, PINNED[f"tree/{filename}"])
    writer = inputs.bind(ROOT / "kaggle/writer/v7fix_clean_slotfill.py")
    issuer = inputs.bind(ROOT / "scripts/kaggle/v7fix_clean_slotfill_h1.py")
    python = str(args.data / H1 / "venv/bin/python")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for name in ("CASMI_CACHE_ROOT", "CASMI_FAULT", "CASMI_LEDGER", "CASMI_WRITER_COMPILER_ARCHIVE",
                 "CASMI_WRITER_COMPILER_OUT"):
        env.pop(name, None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(prefix=".slotfill-assay-", dir=args.out.parent) as tmp:
        stage = Path(tmp) / "ready"
        source = str(mirror / "src-writer")
        env.update(PYTHONPATH=source, CASMI_SRC=source)
        subprocess.run([
            python, str(writer), "--ranked", str(ranked), "--queries", str(queries),
            "--offers", str(offers), "--offers-sha256", args.offers_sha256, "--spectra", str(args.spectra),
            "--bundle", str(bundle), "--out", str(stage), "--workers", str(args.workers), "--defer-issue",
        ], cwd=mirror, env=env, check=True, stdout=sys.stderr)
        result = _read(inputs, stage / "manifest.json")
        base = result["base"]
        decoded = base["written"]["decoded_queries"]
        if min(base["read_share_of_queries"], decoded / result["queries"]) < .5:
            raise ValueError("the original release would have fallen back from this writer run")
        for arm in ARMS:
            _artifact(inputs, stage, result, f"{arm}-answers.parquet")
        source = str(mirror / "src")
        env.update(PYTHONPATH=source, CASMI_SRC=source)
        subprocess.run([python, str(issuer), "_issue", "--out", str(stage), "--workers", str(args.workers)],
                       cwd=mirror, env=env, check=True)
        names = ("manifest.json", *(f"{arm}-issued.parquet" for arm in ARMS))
        receipt.write(stage / "scores.json", {
            "format": FORMAT, "plan": receipt.file_digest(plan), "slotfill_source": receipt.file_digest(writer),
            "issuer_source": receipt.file_digest(issuer),
            "overlay_submit": receipt.file_digest(mirror / "src/casmi/submit.py"), "usage": scope.report(),
            "outputs": {name: receipt.file_digest(stage / name) for name in names},
        })
        stage.rename(args.out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "frozen", "plan", "ranked", "queries", "offers", "spectra", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("ranked", "queries", "offers"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, check_unsealed(value))
    run(args)


if __name__ == "__main__":
    main()
