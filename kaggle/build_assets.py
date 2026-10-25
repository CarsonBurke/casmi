"""Stage the private Kaggle dataset `casmi-assets` that the submission kernel runs from.

Contents: the `casmi` source tree, pinned wheels the Kaggle image may lack or have at other versions,
the data files the test-time pipeline reads, laid out as under the repository's `data/`, and one
inverse checkpoint with the ranker trained on its scores (`casmi.rank --model-out`), staged at
`casmi.submit`'s default model paths. Files are independent snapshots (copy-on-write where supported), with content receipts. Upload (first time / new version) with

    kaggle datasets create -p data/kaggle/assets --dir-mode zip
    kaggle datasets version -p data/kaggle/assets --dir-mode zip -m "..."

    uv run python kaggle/build_assets.py --inverse runs/inverse/v2_e7/best.pt --ranker data/models/ranker_v2_e7 \
        --legacy-folds 5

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
        --ranker-s2 data/models/ranker_v3_frag_s2 --legacy-folds 5

Managed rankers require their completed content manifest. Older unreceipted fold directories require
`--legacy-folds N` from the actual fit recipe; this checks completeness, not historical provenance.
Staging writes a content manifest, preserves the prior staged directory, and never hard-links live inputs.
The current kernel requires these manifests for both base assets and overlays.

    uv run python kaggle/build_assets.py --overlay casmi-overlay-np-prior --mode np-prior
    uv run python kaggle/build_assets.py --overlay casmi-overlay-x --inverse runs/inverse/a/best.pt \
        b=runs/inverse/b/best.pt --ranker data/models/ranker_x --data data/db/structures.parquet
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path

from casmi.cache import locked
from casmi.ranker_artifact import CONTRACT, MANIFEST, load_boosters
from casmi.receipt import file_digest
from casmi.submit import inverse_models

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/kaggle/assets"
WHEELS = ("polars==1.44.2", "polars-runtime-32==1.44.2", "duckdb==1.5.6", "rdkit==2026.3.3", "ms-entropy==1.5.2",
          "lightgbm==4.7.0")
DATA = ("data/db/structures.parquet", "data/corpus/structures.parquet", "data/corpus/spectra_store")
MODELS = {"inverse": "data/models/inverse.pt", "ranker": "data/models/ranker",
          "forward": "data/models/forward.pt", "ranker_s2": "data/models/ranker_s2"}
RELEASE = "casmi-release.json"


def _identity(path: Path) -> tuple[int, ...]:
    # Include the link itself: retargeting and restoring a file symlink changes lstat ctime.
    stats = (path.lstat(), path.stat())
    return tuple(value for stat in stats
                 for value in (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


def _inventory(src: Path, exclude: tuple[str, ...]) -> dict[Path, tuple[int, ...]]:
    if not src.exists():
        raise FileNotFoundError(src)
    files = sorted(src.rglob("*")) if src.is_dir() else [src]
    inventory = {}
    for file in files:
        if any(part in exclude for part in file.relative_to(src).parts):
            continue
        if file.is_symlink() and file.is_dir():
            raise ValueError(f"release input contains a symlink directory: {file}")
        if file.is_file():
            inventory[file] = _identity(file)
        elif not file.is_dir():
            raise ValueError(f"release input is not a regular file: {file}")
    return inventory


def snapshot(src: Path, dst: Path, exclude: tuple[str, ...] = ()) -> None:
    """Independent inodes with CoW where supported; refuse changes anywhere in the input tree."""
    if src.is_symlink() and src.is_dir():
        raise ValueError(f"release input is a symlink directory: {src}")
    before = _inventory(src, exclude)
    directory = src.is_dir()
    for file in before:
        target = dst / file.relative_to(src) if directory else dst
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "--reflink=auto", "--", str(file.resolve()), str(target)], check=True)
        with target.open("rb") as stream:
            os.fsync(stream.fileno())
    if _inventory(src, exclude) != before:
        raise ValueError(f"release input changed while snapshotting: {src}")


def copy_source(out: Path) -> None:
    snapshot(ROOT / "src/casmi", out / "src/casmi", exclude=("__pycache__", "studies"))


def validate_ranker(path: Path, legacy_folds: int | None) -> dict:
    """Managed receipts prove completion; legacy exports require an explicit declared fold count."""
    managed = (path / CONTRACT).exists() or (path / MANIFEST).exists() or any(path.glob("fold*.json"))
    if not managed:
        if legacy_folds is None or legacy_folds < 1:
            raise ValueError(f"{path}: legacy weights need explicit --legacy-folds from their fit recipe")
        expected = {f"fold{fold}.txt" for fold in range(legacy_folds)}
        if {file.name for file in path.glob("fold*.txt")} != expected:
            raise ValueError(f"{path}: legacy ensemble does not have exactly the declared {legacy_folds} folds")
    boosters = load_boosters(path, allow_legacy=not managed)
    return {"folds": len(boosters), "kind": "managed" if managed else "legacy",
            "producer_provenance": "recorded" if managed else "unavailable; explicit fold count only"}


def inverse_path(name: str | None) -> str:
    if name is not None and (not name or "/" in name or "\\" in name or name in {".", ".."}):
        raise ValueError("inverse ensemble names must be nonempty labels without path separators")
    return MODELS["inverse"] if name is None else MODELS["inverse"].replace("inverse.pt", f"inverse_{name}.pt")


def snapshot_models(out: Path, inverse: dict[str | None, Path], ranker: Path, forward: Path | None,
                ranker_s2: Path | None, legacy_folds: int | None = None) -> dict:
    validation = {"stage1": validate_ranker(ranker, legacy_folds)}
    if forward is not None:
        validation["stage2"] = validate_ranker(ranker_s2, legacy_folds)
    for name, ckpt in inverse.items():
        snapshot(ckpt, out / inverse_path(name))
    snapshot(ranker, out / MODELS["ranker"])
    # Recheck copied artifacts, closing validation-to-copy mutation races.
    validate_ranker(out / MODELS["ranker"], legacy_folds)
    if forward is not None:
        snapshot(forward, out / MODELS["forward"])
        snapshot(ranker_s2, out / MODELS["ranker_s2"])
        validate_ranker(out / MODELS["ranker_s2"], legacy_folds)
    return validation


def _write_json(path: Path, value: dict) -> None:
    with path.open("w") as stream:
        json.dump(value, stream, indent=1)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def publish(out: Path, build: Callable[[Path], None]) -> None:
    """Publish fully staged payloads and retain the prior release as a sibling backup.

    Each rename is atomic, but the two directory moves are not an exchange: concurrent readers can
    briefly see no output root. An ordinary publication error restores it; process/power loss between
    moves leaves the prior release at its backup path, never replaced by a partial build.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    with (locked(out.parent / f".{out.name}.lock"),
          tempfile.TemporaryDirectory(prefix=f".{out.name}.staging-", dir=out.parent) as scratch):
        staging = Path(scratch)
        build(staging)
        payload = {}
        for file in sorted(staging.rglob("*")):
            if file.is_symlink() or (not file.is_file() and not file.is_dir()):
                raise ValueError(f"staged release contains a non-regular payload: {file}")
            if file == staging / RELEASE:
                raise ValueError("build must not supply a release manifest before publication")
            if file.is_file() and file != staging / "dataset-metadata.json":
                before = _identity(file)
                payload[str(file.relative_to(staging))] = file_digest(file)
                with file.open("rb") as stream:
                    os.fsync(stream.fileno())
                if _identity(file) != before:
                    raise ValueError(f"staged release changed while hashing: {file}")
        if not payload:
            raise ValueError("release has no payload files")
        _write_json(staging / RELEASE, {"format": "casmi.release.v1", "files": payload})
        backup = out.with_name(f"{out.name}.previous-{uuid.uuid4().hex}")
        if out.exists():
            out.rename(backup)
        try:
            staging.rename(out)
        except BaseException:
            if backup.exists() and not out.exists():
                backup.rename(out)
            raise
        descriptor = os.open(out.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        if backup.exists():
            print(f"preserved previous release at {backup}", flush=True)
    print(f"staged {out}", flush=True)


def stage_overlay(slug: str, inverse: dict[str | None, Path] | None, ranker: Path | None, forward: Path | None,
                  ranker_s2: Path | None, mode: str, data: list[str], legacy_folds: int | None = None) -> None:
    if not slug or Path(slug).name != slug or slug in {".", "..", "assets"}:
        raise ValueError("overlay slug must be a single dataset name other than assets")
    for rel in data:
        path = Path(rel)
        if (path.is_absolute() or ".." in path.parts or len(path.parts) < 2 or path.parts[0] != "data"
                or path.parts[1] in {"models", "kaggle"}):
            raise ValueError(f"overlay data must be repository-relative data paths outside models and kaggle: {rel}")

    def build(out: Path) -> None:
        copy_source(out)
        validation = snapshot_models(out, inverse, ranker, forward, ranker_s2, legacy_folds) if inverse else {}
        for rel in data:
            snapshot(ROOT / rel, out / rel)
        _write_json(out / "casmi-overlay.json",
                    {"inverse": {str(k): str(v) for k, v in (inverse or {}).items()}, "ranker": str(ranker),
                     "forward": str(forward), "ranker_s2": str(ranker_s2), "mode": mode, "data": data,
                     "ranker_validation": validation})
        _write_json(out / "dataset-metadata.json",
                    {"title": slug, "id": f"marvintmb/{slug}", "licenses": [{"name": "other"}]})

    publish(ROOT / "data/kaggle" / slug, build)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inverse", nargs="+", help="primary path and optional name=path checkpoints")
    ap.add_argument("--ranker", type=Path)
    ap.add_argument("--forward", type=Path)
    ap.add_argument("--ranker-s2", type=Path)
    ap.add_argument("--legacy-folds", type=int, help="explicit fold count from an unmanaged ranker's recipe; not provenance")
    ap.add_argument("--overlay", metavar="SLUG")
    ap.add_argument("--mode", default="ranker", choices=["ranker", "prior", "np-prior", "np-last"])
    ap.add_argument("--data", nargs="*", default=[])
    args = ap.parse_args()
    try:
        inverse = None if args.inverse is None else inverse_models(args.inverse)
    except ValueError as error:
        ap.error(str(error))
    if inverse is not None and None not in inverse:
        ap.error("one inverse model must be primary (given without a name)")
    if (inverse is None) != (args.ranker is None):
        ap.error("--inverse and --ranker go together")
    if (args.forward is None) != (args.ranker_s2 is None):
        ap.error("--forward and --ranker-s2 go together")
    if args.forward is not None and args.ranker is None:
        ap.error("stage 2 requires a stage-1 ranker")
    if args.overlay:
        stage_overlay(args.overlay, inverse, args.ranker, args.forward, args.ranker_s2, args.mode, args.data, args.legacy_folds)
        return
    if inverse is None or args.data:
        ap.error("base assets require a model pair and use DATA rather than --data")

    def build(out: Path) -> None:
        copy_source(out)
        validation = snapshot_models(out, inverse, args.ranker, args.forward, args.ranker_s2, args.legacy_folds)
        for rel in DATA:
            snapshot(ROOT / rel, out / rel)
        wheels = out / "wheels"
        wheels.mkdir()
        platforms = [a for p in ("manylinux_2_28_x86_64", "manylinux2014_x86_64") for a in ("--platform", p)]
        for req in WHEELS:
            subprocess.run(["uvx", "pip", "download", "--only-binary=:all:", "--no-deps", "--python-version", "3.12",
                            *platforms, "-d", str(wheels), req], check=True, capture_output=True)
        got = sorted(p.name for p in wheels.glob("*.whl"))
        missing = [w for w in WHEELS if not any(n.lower().startswith(w.split("==")[0].replace("-", "_") + "-") for n in got)]
        if missing:
            raise ValueError(f"wheels not downloaded: {missing}")
        _write_json(out / "casmi-assets.json", {"wheels": got, "data": DATA,
                    "inverse": {str(k): str(v) for k, v in inverse.items()}, "ranker": str(args.ranker),
                    "forward": str(args.forward), "ranker_s2": str(args.ranker_s2), "ranker_validation": validation})
        _write_json(out / "dataset-metadata.json",
                    {"title": "casmi-assets", "id": "marvintmb/casmi-assets", "licenses": [{"name": "other"}]})

    publish(OUT, build)


if __name__ == "__main__":
    main()
