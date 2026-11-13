"""Compose the held-out rehearsal's runtime release: a released model set and package, plus the exclusion input.

The A3 LightGBM release (`--overlay`, on its base `--base`) is served exactly, except for the working tree's
versions of the modules that take the exclusion input (`EXCLUSION_SOURCES`, `casmi.exclusions`; absent, every
path is the release's). Only those are taken from the working tree, so unrelated edits in progress there never
enter the runtime. The release manifest is written afresh (`kaggle/build_assets.publish`), as `casmi.rehearsal`
verifies every declared byte and requires executing the release's own package. Those modules serve the reference
library (`casmi.data.library`), so its modules (`LIBRARY_SOURCES`) and data (`data/library`) come from the working
tree too. Files are reflinked where the filesystem allows.

    uv run python scripts/heldout_rehearsal/runtime.py --out data/tmp/heldout_rehearsal_20261108/runtime
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("casmi_build_assets", ROOT / "kaggle/build_assets.py")
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)

EXCLUSION_SOURCES = ("exclusions.py", "analogs.py", "eval/candidates.py", "eval/library.py", "forward/readout.py",
                     "rank.py", "rehearsal.py", "submit.py")
LIBRARY_SOURCES = ("spectra.py", "data/library.py")
# The overlay header's serving keys; the base header keeps the wheels and data lists.
SERVING = ("inverse", "ranker", "forward", "ranker_s2", "ranker_validation", "stage2", "stage1_guided", "guided_k",
           "guided_refs")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=ROOT / "data/kaggle/casmi-poe-assets-20261107")
    ap.add_argument("--overlay", type=Path, default=ROOT / "data/kaggle/casmi-a3-lgbm-20261108")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    base = json.loads((args.base / "casmi-assets.json").read_text())
    overlay = json.loads((args.overlay / "casmi-overlay.json").read_text())

    def build(out: Path) -> None:
        for rel in ("wheels", *base["data"]):
            assets.snapshot(args.base / rel, out / rel)
        assets.snapshot(args.overlay / "data/models", out / "data/models")
        assets.snapshot(args.overlay / "src/casmi", out / "src/casmi", exclude=("__pycache__",))
        for rel in (*EXCLUSION_SOURCES, *LIBRARY_SOURCES):
            assets.snapshot(ROOT / "src/casmi" / rel, out / "src/casmi" / rel)
        assets.snapshot(ROOT / "data/library", out / "data/library")
        assets._write_json(out / "casmi-assets.json", base | {key: overlay[key] for key in SERVING})
        assets._write_json(out / "dataset-metadata.json", {"title": "heldout-rehearsal-runtime"})

    assets.publish(args.out, build)


if __name__ == "__main__":
    main()
