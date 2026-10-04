"""Stage the private Kaggle dataset `casmi-assets` that the submission kernel runs from.

Contents: the `casmi` source tree, pinned wheels the Kaggle image may lack or have at other versions,
the data files the test-time pipeline reads, laid out as under the repository's `data/`, and one
inverse checkpoint with the ranker trained on its scores (`casmi.rank --model-out`), staged at
`casmi.submit`'s default model paths. Large files are hard-linked, not copied. Upload (first time / new version) with

    kaggle datasets create -p data/kaggle/assets --dir-mode zip
    kaggle datasets version -p data/kaggle/assets --dir-mode zip -m "..."

    uv run python kaggle/build_assets.py --inverse runs/inverse/v2_e7/best.pt --ranker data/models/ranker_v2_e7

`--overlay SLUG` stages the current source tree, and the model pair if given, as the small dataset `SLUG`
(data/kaggle/SLUG). When attached, the kernel runs its source instead of the assets', and its models
instead of the assets' models; code and model changes need no new 6 GB assets version. `--data` adds
repository-relative data files, which replace the assets' copies (e.g. a database with a new column).

An ensemble's further inverse models are given as `name=path` and staged as `inverse_<name>.pt`, where
`casmi.submit` finds them (their ranker was trained on `casmi.rank --scores name=...` tables).

`--forward` and `--ranker-s2` (together) stage the forward checkpoint and the stage-2 boosters trained on
its scores over `--ranker`'s shortlist (`casmi.rank --rerank`); `casmi.submit` runs stage 2 when they exist.

    uv run python kaggle/build_assets.py --overlay casmi-overlay-s2 --inverse runs/inverse/v3_frag/best.pt \
        --ranker data/models/ranker_v3_frag_hn_nosid --forward runs/forward/v2/best.pt \
        --ranker-s2 data/models/ranker_v3_frag_s2

    uv run python kaggle/build_assets.py --overlay casmi-overlay-np-prior --mode np-prior
    uv run python kaggle/build_assets.py --overlay casmi-overlay-x --inverse runs/inverse/a/best.pt \
        b=runs/inverse/b/best.pt --ranker data/models/ranker_x --data data/db/structures.parquet
"""

from __future__ import annotations

import argparse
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
)
MODELS = {"inverse": "data/models/inverse.pt", "ranker": "data/models/ranker",  # casmi.submit's defaults
          "forward": "data/models/forward.pt", "ranker_s2": "data/models/ranker_s2"}


def link(src: Path, dst: Path) -> None:
    for f in sorted(src.rglob("*")) if src.is_dir() else [src]:
        if f.is_file():
            out = dst / f.relative_to(src) if src.is_dir() else dst
            out.parent.mkdir(parents=True, exist_ok=True)
            os.link(f.resolve(), out)


def copy_source(out: Path) -> None:
    shutil.copytree(ROOT / "src/casmi", out / "src/casmi", ignore=shutil.ignore_patterns("__pycache__", "studies"))


def inverse_path(name: str | None) -> str:
    """Where `casmi.submit` looks for the inverse model of this ensemble name (None: the primary)."""
    return MODELS["inverse"] if name is None else MODELS["inverse"].replace("inverse.pt", f"inverse_{name}.pt")


def link_models(out: Path, inverse: dict[str | None, Path], ranker: Path, forward: Path | None,
                ranker_s2: Path | None) -> None:
    for name, ckpt in inverse.items():
        link(ckpt, out / inverse_path(name))
    link(ranker, out / MODELS["ranker"])
    if forward is not None:
        link(forward, out / MODELS["forward"])
        link(ranker_s2, out / MODELS["ranker_s2"])


def stage_overlay(slug: str, inverse: dict[str | None, Path] | None, ranker: Path | None, forward: Path | None,
                  ranker_s2: Path | None, mode: str, data: list[str]) -> None:
    out = ROOT / "data/kaggle" / slug
    if out.exists():
        shutil.rmtree(out)
    copy_source(out)
    if inverse is not None:
        link_models(out, inverse, ranker, forward, ranker_s2)
    for rel in data:
        link(ROOT / rel, out / rel)
    (out / "casmi-overlay.json").write_text(json.dumps(
        {"inverse": {str(k): str(v) for k, v in (inverse or {}).items()}, "ranker": str(ranker), "forward": str(forward),
         "ranker_s2": str(ranker_s2), "mode": mode, "data": data}, indent=1))
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": slug, "id": f"marvintmb/{slug}", "licenses": [{"name": "other"}]}, indent=1))
    print(f"staged {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inverse", nargs="+", help="inverse checkpoints the ranker's scores came from: path (the "
                    "primary) or name=path (an ensemble's further models)")
    ap.add_argument("--ranker", type=Path, help="fold boosters from casmi.rank --model-out")
    ap.add_argument("--forward", type=Path, help="forward checkpoint for stage 2")
    ap.add_argument("--ranker-s2", type=Path, help="stage-2 fold boosters (casmi.rank --rerank --model-out)")
    ap.add_argument("--overlay", metavar="SLUG", help="stage the source tree (and the model pair, if given) as the dataset SLUG")
    ap.add_argument("--mode", default="ranker", help="overlay: the casmi.submit mode the kernel runs")
    ap.add_argument("--data", nargs="*", default=[], help="overlay: repository-relative data files replacing the assets'")
    args = ap.parse_args()
    inverse = None if args.inverse is None else {n or None: Path(p) for n, _, p in (s.rpartition("=") for s in args.inverse)}
    assert inverse is None or None in inverse, "one inverse model is the primary (given without a name)"
    assert (args.inverse is None) == (args.ranker is None), "--inverse and --ranker go together"
    assert args.ranker is None or sorted(args.ranker.glob("fold*.txt")), f"no boosters in {args.ranker}"
    assert (args.forward is None) == (args.ranker_s2 is None), "--forward and --ranker-s2 go together"
    assert args.forward is None or args.ranker is not None, "stage 2 reranks a stage-1 ranker's shortlist"
    assert args.ranker_s2 is None or sorted(args.ranker_s2.glob("fold*.txt")), f"no boosters in {args.ranker_s2}"
    if args.overlay:
        stage_overlay(args.overlay, inverse, args.ranker, args.forward, args.ranker_s2, args.mode, args.data)
        return
    assert inverse is not None, "the assets need a model pair"
    assert not args.data, "the assets stage DATA; --data is for overlays"
    if OUT.exists():
        shutil.rmtree(OUT)
    copy_source(OUT)
    for rel in DATA:
        link(ROOT / rel, OUT / rel)
    link_models(OUT, inverse, args.ranker, args.forward, args.ranker_s2)
    wheels = OUT / "wheels"
    wheels.mkdir()
    platforms = [a for p in ("manylinux_2_28_x86_64", "manylinux2014_x86_64") for a in ("--platform", p)]
    for req in WHEELS:
        subprocess.run(["uvx", "pip", "download", "--only-binary=:all:", "--no-deps", "--python-version", "3.12",
                        *platforms, "-d", str(wheels), req], check=True, capture_output=True)
    got = sorted(p.name for p in wheels.glob("*.whl"))
    missing = [w for w in WHEELS if not any(n.lower().startswith(w.split("==")[0].replace("-", "_") + "-") for n in got)]
    assert not missing, f"wheels not downloaded: {missing}"
    (OUT / "casmi-assets.json").write_text(json.dumps({"wheels": got, "data": DATA, "inverse": {str(k): str(v) for k, v in inverse.items()}, "ranker": str(args.ranker),
                                                    "forward": str(args.forward), "ranker_s2": str(args.ranker_s2)}, indent=1))
    (OUT / "dataset-metadata.json").write_text(json.dumps(
        {"title": "casmi-assets", "id": "marvintmb/casmi-assets", "licenses": [{"name": "other"}]}, indent=1))
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"staged {OUT}: {size / 1e9:.2f} GB; wheels {got}")


if __name__ == "__main__":
    main()
