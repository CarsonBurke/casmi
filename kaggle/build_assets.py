"""Stage the private Kaggle dataset `casmi-assets` that the submission kernel runs from.

Contents: the `casmi` source tree, pinned wheels the Kaggle image may lack or have at other versions,
and the data files the test-time pipeline reads, laid out as under the repository's `data/`. Large
files are hard-linked, not copied. Upload (first time / new version) with

    kaggle datasets create -p data/kaggle/assets --dir-mode zip
    kaggle datasets version -p data/kaggle/assets --dir-mode zip -m "..."

    uv run python kaggle/build_assets.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/kaggle/assets"
# Packages pinned to the versions the pipeline is developed with; the rest come from the Kaggle image.
WHEELS = ("polars==1.44.2", "polars-runtime-32==1.44.2", "duckdb==1.5.6", "rdkit==2026.3.3", "ms-entropy==1.5.2",
          "lightgbm==4.7.0")
DATA = (  # repository-relative files and directories the test-time pipeline reads
    "data/db/structures.parquet",
    "data/corpus/structures.parquet",
    "data/corpus/spectra_store",
    "data/models/inverse.pt",
    "data/models/ranker_stage1",
)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(ROOT / "src/casmi", OUT / "src/casmi", ignore=shutil.ignore_patterns("__pycache__", "studies"))
    for rel in DATA:
        src = ROOT / rel
        for f in sorted(src.rglob("*")) if src.is_dir() else [src]:
            if f.is_file():
                dst = OUT / f.relative_to(ROOT)
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.link(f.resolve(), dst)
    wheels = OUT / "wheels"
    wheels.mkdir()
    platforms = [a for p in ("manylinux_2_28_x86_64", "manylinux2014_x86_64") for a in ("--platform", p)]
    for req in WHEELS:
        subprocess.run(["uvx", "pip", "download", "--only-binary=:all:", "--no-deps", "--python-version", "3.12",
                        *platforms, "-d", str(wheels), req], check=True, capture_output=True)
    got = sorted(p.name for p in wheels.glob("*.whl"))
    missing = [w for w in WHEELS if not any(n.lower().startswith(w.split("==")[0].replace("-", "_") + "-") for n in got)]
    assert not missing, f"wheels not downloaded: {missing}"
    (OUT / "casmi-assets.json").write_text(json.dumps({"wheels": got, "data": DATA}, indent=1))
    (OUT / "dataset-metadata.json").write_text(json.dumps(
        {"title": "casmi-assets", "id": "marvintmb/casmi-assets", "licenses": [{"name": "other"}]}, indent=1))
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"staged {OUT}: {size / 1e9:.2f} GB; wheels {got}")


if __name__ == "__main__":
    main()
