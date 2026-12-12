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
Releases declare the data files their source reads at test time (`REQUIRED`, as `requires`). An overlay is staged
against the base assets it runs on (`--base`), and staging refuses one whose files neither holds; the kernel refuses
the same at admission, before any run. Source that serves the reference library (`casmi.data.library`) thus needs
assets staged with it (`DATA`) or an overlay that adds it (`--data data/library/structures.parquet
data/library/spectra_store`).

An ensemble's further inverse models are given as `name=path` and staged as `inverse_<name>.pt`, where
`casmi.submit` finds them (their ranker was trained on `casmi.rank --scores name=...` tables).

`--forward` and `--ranker-s2` (together) stage the forward checkpoint and the stage-2 artifact trained on
its scores over `--ranker`'s shortlist. Declare `--stage2-backend poe` for a production PoE artifact;
`lightgbm` retains the benchmark/legacy booster backend. The release declares this choice explicitly.
PoE artifacts using `fwd_readout` require `--readout` (the saved five-head checkpoint); `env_ratio`,
`env_np`, `env_np_min` or `env_seen` require `--envprior` (the fitted environment-count NPZ). These are snapshotted
and declared as feature-producer assets, never replaced with constant features.
`--ranker-guided` optionally stages the deployed-W1 guided Stage-1 LightGBM ensemble under the same
completion/fold-count checks as the base Stage-1 ranker, with explicit `--guided-k 20 --guided-refs 5`.

    uv run python kaggle/build_assets.py --overlay casmi-overlay-s2 --base data/kaggle/assets \
        --inverse runs/inverse/v3_frag/best.pt --ranker data/models/ranker_v3_frag_hn_nosid --forward runs/forward/v2/best.pt \
        --ranker-s2 data/models/ranker_v3_frag_s2 --legacy-folds 5

Managed rankers require their completed content manifest. Older unreceipted fold directories require
`--legacy-folds N` from the actual fit recipe; this checks completeness, not historical provenance.
Staging writes a content manifest, preserves the prior staged directory, and never hard-links live inputs.
The current kernel requires these manifests for both base assets and overlays.

    uv run python kaggle/build_assets.py --overlay casmi-overlay-np-prior --base data/kaggle/assets --mode np-prior
    uv run python kaggle/build_assets.py --overlay casmi-overlay-x --base data/kaggle/assets \
        --inverse runs/inverse/a/best.pt b=runs/inverse/b/best.pt --ranker data/models/ranker_x --data data/db/structures.parquet

`--writer SLUG --run RUN --weight W` stages a writer release (data/kaggle/SLUG, marked by `casmi-writer.json`): the
current source tree, RUN's best.pt and the arguments of its stage in a served ranking (`casmi.aligned.serve`: the
weight its likelihood takes, and `--stage KEY=VALUE` for any other, e.g. `policy=written draws=256`).
It is neither assets nor an overlay: the kernel `kaggle/writer` attaches it beside a frozen release, whose ranking
it reorders within formula, so the frozen release's own datasets stay the bytes that were scored.

    uv run python kaggle/build_assets.py --writer casmi-writer-c2 --run runs/aligned/c2 --weight 2

A slot-fill release (`casmi.aligned.serve --policy slot_fill`) also carries the independent writer's checkpoint
(`--aprime RUN`: `aprime/best.pt`), the scorer's weights (`--slot-fill WEIGHTS`: `slot_fill.json`) and, where those
read F0, F0's weights (`--f0 FILE`, `casmi.one.fserve export`'s: `f0/f0.pt`), named in its arguments relative to the
release:

    uv run python -m casmi.one.fserve export --run runs/one/forward/f0/step4737 \
        --out data/tmp/writer_20261120/f0_step4737.pt
    uv run python kaggle/build_assets.py --writer casmi-writer-c2-slotfill --run runs/aligned/c2 --weight 2 \
        --stage policy=slot_fill draws=512 insert=50 bias=-0.5 --aprime runs/aligned/ab/novel-z-a1 \
        --slot-fill data/tmp/writer_20261120/place_v3/weights_indep.json \
        --f0 data/tmp/writer_20261120/f0_step4737.pt

`--qualification SLUG --spec SPEC --runner COMMIT --bench COMMIT [--pin ARM=COMMIT ...]` stages gpufast's T4 serving
qualification (`stage_qualification`): the runner, the bench tree, and every input SPEC names, under a manifest
relative to itself (`casmi-t4-qualification.json`), which the writer kernel runs after its submission on the commit
run only:

    uv run python kaggle/build_assets.py --qualification casmi-t4-qualification \
        --spec data/tmp/gpufast_20261120/t4-serving/sm75-preflight/spec-rehearsal-pinned.json --runner 8188e0d \
        --bench 2d4fa1f --pin omni128=982efda omni512=982efda f0=f2cf390

`--runtime SLUG` stages the torch the project locks (uv.lock: torch and its closure on the Kaggle image, its CUDA 13
libraries and triton included), installed into one site directory and tarred, under `casmi-torch.json`. The writer
kernel unpacks it ahead of the image's torch when attached, so serving runs the torch dev measured;
scripts/kaggle/preflight.py fails a bundle that would not:

    uv run python kaggle/build_assets.py --runtime casmi-torch
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import uuid
import zlib
from collections.abc import Callable
from pathlib import Path
from urllib.parse import unquote
from urllib.request import urlopen

from packaging import tags
from packaging.markers import Marker
from packaging.utils import canonicalize_name, parse_wheel_filename

from casmi._moved import module_file
from casmi.cache import locked
from casmi.data import curated as curated_db
from casmi.data.catalogue_variants import FILENAME as VARIANT_FILENAME
from casmi.data.catalogue_variants import DrawingVariants
from casmi.data.domains import DOMAINS
from casmi.data.library import STORE_FILES
from casmi.inverse.catalogue import FORMAT as INVERSE_CATALOGUE_FORMAT
from casmi.inverse.catalogue import MANIFEST as INVERSE_CATALOGUE_MANIFEST
from casmi.ranker_artifact import CONTRACT, MANIFEST, load_boosters
from casmi.receipt import file_digest
from casmi.submit import inverse_models

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/kaggle/assets"
WHEELS = ("polars==1.44.2", "polars-runtime-32==1.44.2", "duckdb==1.5.6", "rdkit==2026.3.3", "ms-entropy==1.5.2",
          "lightgbm==4.7.0")
# The reference library (`casmi.data.library`: the corpus plus MassBank spectra it lacks) replaces the corpus it starts
# with; test conversion still reads the training store's adduct vocabulary (`casmi.data.test_set`).
VARIANT_DATA = f"data/db/{VARIANT_FILENAME}"
DATA = ("data/db/structures.parquet", "data/library/structures.parquet", "data/library/spectra_store",
        "data/corpus/spectra_store/adducts.txt")
# The files of `DATA` the source reads at test time: a release's assets and overlay together must hold every one.
REQUIRED = ("data/db/structures.parquet", "data/library/structures.parquet",
            *(f"data/library/spectra_store/{name}" for name in STORE_FILES), "data/corpus/spectra_store/adducts.txt")
MODELS = {"inverse": "data/models/inverse.pt", "ranker": "data/models/ranker",
          "ranker_guided": "data/models/ranker_guided",
          "forward": "data/models/forward.pt", "ranker_s2": "data/models/ranker_s2",
          "readout": "data/models/readout.pt", "envprior": "data/models/envprior.npz",
          "curated": "data/db/curated_flags.parquet", "prior_shift": "data/models/prior_shift.json"}
RELEASE = "casmi-release.json"
POE_MANIFEST = "poe_artifact.json"
FROZEN_W1_UPDATES = (
    "cache.py", "usage.py", "molgraph.py", "structure/__init__.py", "structure/graph.py", "fingerprint_bits.py",
    "generate/guided.py", "generate/morgan_rows.py", "inverse/catalogue.py",
)
# Not yet: main's graph_records.py (b8b86027, the cache workers' torch-free graph records).
# Where the frozen W1 copy's updates come from: checked-in copies, not the live tree. They are a49464dd's, the
# tree the S2o-nbL overlay staged and its e2e passed, plus servefast's worker cap in cache.py (5e02714d). The live
# tree's molgraph.py moved to device-built graph pairs (f268987a) while the frozen inverse/data.py still collates
# the host-built ones, so the S2o-nbL-mk and e-m1 overlays, staged later from the live tree, failed every inverse
# batch on Kaggle (casmi-w1-writer v6: KeyError 'g_bond'). Update a copy here only together with what it serves.
FROZEN_W1_SOURCE = Path("kaggle/frozen_w1_updates/src/casmi")
# The frozen W1 tree's files S2o's stage 2 changes (submit.py's omni hook and its analog call, rank.py's omni and
# withheld-analog features, analogs.py's withholding), and the features those add to the frozen stage 2's: omni's
# seven score channels relativised as `casmi.rank.SCORES` are, and the count of the spectra omni read. S2o-nbL also
# reads the analog features with each candidate's own structure withheld (anb_*) in place of ana_*.
S2O_PATCH = ROOT / "kaggle/overlay_s2o/src"
RELATIVE = ("", "_gap", "_pct", "_fgap", "_fmax_gap", "_fmean")
OMNI_SCORES = ("omni_total", "omni_ll", "omni_r_cell", "omni_r_list", "omni_spec_max", "omni_spec_mean", "omni_spec_min")
S2O_FEATURES = frozenset({"spec_n", *(f"{c}{suffix}" for c in OMNI_SCORES for suffix in RELATIVE)})
WITHHELD_FEATURES = frozenset({"anb_s1", *(f"anb_{c}{suffix}" for c in ("max", "wmean", "t1", "tmax5")
                                           for suffix in RELATIVE)})
# omni's release: its commit's `src` read from the run's tree beside W1's, with the overlay's pack driver at its top;
# files omni opens under that tree (its checkpoint's recorded fwd-v2, the corpus's adduct vocabulary its edge count
# reads) by where the W1 tree holds them; its read's precision (the T4 that scores a submission has no bf16).
OMNI_PRECISION = "fp16"
ISOFORMER_CHECKPOINT = "isoformer.pt"
ISOFORMER_BACKBONE = "isoformer-backbone.pt"
GUIDED_FINGERPRINT_FILES = frozenset(f"data/e2s/isomers/{name}" for name in ("meta.json", "fp.npy", "db_to_row.npy"))
# The compact store is bound to the staged database and replaces the dense isomer attachment.
MORGAN_ROWS_FILES = frozenset(f"data/e2s/morgan_rows/{name}"
                              for name in ("meta.json", "count.npy", "hash.npy", "block_start.npy", "gaps.bin"))
ENTROPY_REFERENCE = Path("data/analog_reference")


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


def source_file(src: Path, module: str) -> Path:
    """The file of `module`, named as before the layer layout (`casmi.poe`), under the import root `src` of a tree
    from either side of it: a staged release, an archived commit, this repository. One it does not hold is where the
    tree's layout would put it: by its current name in a tree that has `casmi/_moved.py`, else by the name given."""
    if (found := module_file(module, src)) is not None:
        return found
    from casmi._moved import canonical

    name = canonical(module) if (src / "casmi/_moved.py").is_file() else module
    return src.joinpath(*name.split(".")).with_suffix(".py")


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


def validate_stage2(path: Path, backend: str, legacy_folds: int | None,
                    runtime_source: Path | None = None, readout: Path | None = None,
                    envprior: Path | None = None, curated: Path | None = None) -> dict:
    if backend == "lightgbm":
        return validate_ranker(path, legacy_folds)
    if backend != "poe":
        raise ValueError(f"unknown stage-2 backend: {backend}")
    from casmi.poe import load_ranker

    load_ranker(path)  # Schema/parameters/provenance validation only; no inference or data loading.
    manifest = path / POE_MANIFEST if path.is_dir() else path
    metadata = json.loads(manifest.read_text())
    schema = metadata.get("raw_schema", {})
    required = {"readout": "fwd_readout" in schema,
                "envprior": bool({"env_ratio", "env_np", "env_np_min", "env_seen"} & set(schema)),
                "curated": bool(curated_db.COLUMNS & set(schema))}
    for name, supplied in (("readout", readout), ("envprior", envprior), ("curated", curated)):
        if required[name] and (supplied is None or not supplied.is_file()):
            source = "the curated membership table" if name == "curated" else f"--{name}"
            raise ValueError(f"PoE raw_schema requires {source} with its feature-producer artifact")
    if runtime_source is not None and metadata["runtime_source_sha256"] != file_digest(runtime_source)["sha256"]:
        raise ValueError("PoE artifact does not match the staged runtime source")
    return {"folds": metadata["model_count"], "kind": "poe", "manifest": POE_MANIFEST,
            "aggregation": metadata["aggregation"], "runtime_source_sha256": metadata["runtime_source_sha256"],
            "required_assets": [name for name, needed in required.items() if needed]}


def stage2_header(out: Path, backend: str, enabled: bool) -> dict | None:
    if not enabled:
        return None
    manifest = POE_MANIFEST if backend == "poe" else MANIFEST
    relative = f'{MODELS["ranker_s2"]}/{manifest}'
    return {"backend": backend, "artifact": MODELS["ranker_s2"],
            "manifest": relative if (out / relative).is_file() else None,
            "assets": {name: MODELS[name] for name in ("readout", "envprior", "curated", "prior_shift")
                       if (out / MODELS[name]).is_file()}}


def inverse_path(name: str | None) -> str:
    if name is not None and (not name or "/" in name or "\\" in name or name in {".", ".."}):
        raise ValueError("inverse ensemble names must be nonempty labels without path separators")
    return MODELS["inverse"] if name is None else MODELS["inverse"].replace("inverse.pt", f"inverse_{name}.pt")


def snapshot_models(out: Path, inverse: dict[str | None, Path], ranker: Path, forward: Path | None,
                ranker_s2: Path | None, legacy_folds: int | None = None, stage2_backend: str = "lightgbm",
                readout: Path | None = None, envprior: Path | None = None, ranker_guided: Path | None = None,
                prior_shift: Path | None = None) -> dict:
    validation = {"stage1": validate_ranker(ranker, legacy_folds)}
    if ranker_guided is not None:
        validation["stage1_guided"] = validate_ranker(ranker_guided, legacy_folds)
    curated = None
    if forward is not None:
        validation["stage2"] = validate_stage2(ranker_s2, stage2_backend, legacy_folds, readout=readout,
                                               envprior=envprior, curated=curated_db.TABLE)
        # The curated table is a fixed data producer, staged only when the artifact consumes it.
        curated = curated_db.TABLE if "curated" in validation["stage2"].get("required_assets", ()) else None
        if prior_shift is not None:
            from casmi.prior_shift import PriorShift

            PriorShift.load(prior_shift)  # format and calibration validation only
            validation["prior_shift"] = file_digest(prior_shift)
    elif prior_shift is not None:
        raise ValueError("a prior-shift artifact adapts Stage 2 and requires it")
    for name, ckpt in inverse.items():
        snapshot(ckpt, out / inverse_path(name))
    snapshot(ranker, out / MODELS["ranker"])
    # Recheck copied artifacts, closing validation-to-copy mutation races.
    validate_ranker(out / MODELS["ranker"], legacy_folds)
    if ranker_guided is not None:
        snapshot(ranker_guided, out / MODELS["ranker_guided"])
        validate_ranker(out / MODELS["ranker_guided"], legacy_folds)
    if forward is not None:
        snapshot(forward, out / MODELS["forward"])
        for name, source in (("readout", readout), ("envprior", envprior), ("curated", curated),
                             ("prior_shift", prior_shift)):
            if source is not None:
                snapshot(source, out / MODELS[name])
        target = out / MODELS["ranker_s2"]
        snapshot(ranker_s2, target / POE_MANIFEST if stage2_backend == "poe" and ranker_s2.is_file() else target)
        validate_stage2(target, stage2_backend, legacy_folds,
                        source_file(out / "src", "casmi.poe") if stage2_backend == "poe" else None,
                        out / MODELS["readout"] if readout is not None else None,
                        out / MODELS["envprior"] if envprior is not None else None,
                        out / MODELS["curated"] if curated is not None else None)
        if prior_shift is not None:
            from casmi.prior_shift import PriorShift

            PriorShift.load(out / MODELS["prior_shift"])
            if file_digest(out / MODELS["prior_shift"]) != validation["prior_shift"]:
                raise ValueError("prior-shift artifact changed while it was staged")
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


def require_data(roots: list[Path]) -> None:
    """Refuse a release whose bundles (`roots`) together lack a file its source reads (`REQUIRED`), or one of
    which holds only part of the reference library (structures and store come from one build)."""
    missing = [rel for rel in REQUIRED if not any((root / rel).is_file() for root in roots)]
    if missing:
        raise ValueError(f"the release source reads data that neither its assets nor its overlay holds: {missing}")
    library = [rel for rel in REQUIRED if rel.startswith("data/library/")]
    for root in roots:
        held = [rel for rel in library if (root / rel).is_file()]
        if held and len(held) < len(library):
            raise ValueError(f"{root} holds part of the reference library ({held}); stage all of data/library")



def require_variant_data(roots: list[Path]) -> list[str]:
    """Validate the installed companion against the primary the live tree will open."""
    variants = next((root / VARIANT_DATA for root in reversed(roots) if (root / VARIANT_DATA).is_file()), None)
    if variants is None:
        return []
    primary = next(root / "data/db/structures.parquet" for root in reversed(roots)
                   if (root / "data/db/structures.parquet").is_file())
    DrawingVariants(variants, primary)
    return [VARIANT_DATA]

# What of `casmi/analogs.py` the analog index does not depend on: the candidate features computed from the analogs a
# search returned. A served analogs.py may differ from the one an index was built under only there (and by new
# definitions and imports none of the rest reads), as S2o-nbL's withholding does, or carry the audited stamp patch.
ANALOG_FEATURE_SIDE = frozenset({"_feature_chunk", "analog_features"})
# The exact frozen overlay whose bounded stamp path passed the entropy score and donor parity gate.
STAMPED_ANALOG_SOURCE = "ec1f13fe5903e811e8ebb85a1c7396d3d73b5592048c4c22ec86cda4c26a99c6"


def _top_level(tree: ast.Module) -> tuple[dict[str, str], set[str], list[str]]:
    """A module's top-level definitions and assignments by name (as AST dumps), the names its imports bind, and
    every other top-level statement (a docstring included), in order."""
    named, imported, rest = {}, set(), []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            named[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            for t in node.targets if isinstance(node, ast.Assign) else [node.target]:
                named[ast.unparse(t)] = ast.dump(node)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            imported |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and node is tree.body[0]):
            rest.append(ast.dump(node))
    return named, imported, rest


def search_equivalent(native: str, served: str) -> list[str]:
    """The definitions in which `served` (an analogs.py) differs from `native`, the one an index was built under,
    allowing only feature-side changes, additions and the audited stamp constructor substitution. Every other
    definition, assignment and top-level statement of `native` is the same AST in `served`, and nothing `served`
    adds rebinds a name `native` had. Raises otherwise."""
    (n_named, n_imported, n_rest), (s_named, s_imported, s_rest) = (_top_level(ast.parse(t)) for t in (native, served))
    changed = sorted(k for k in n_named if s_named.get(k) != n_named[k])
    added = sorted((set(s_named) | s_imported) - set(n_named) - n_imported)
    rebinds = (s_imported & set(n_named)) | ((set(s_named) - set(n_named)) & n_imported)
    allowed = ANALOG_FEATURE_SIDE
    if "_IndexedEntropySearch" in s_named:
        if hashlib.sha256(served.encode()).hexdigest() != STAMPED_ANALOG_SOURCE:
            raise ValueError("served analogs.py differs from the audited stamp source beyond the feature side")
        if "_index" in changed:
            native_loader = served.replace("core = _IndexedEntropySearch()", "core = FlashEntropySearchCore()")
            if _top_level(ast.parse(native_loader))[0]["_index"] == n_named["_index"]:
                allowed |= {"_index"}
    if set(changed) - allowed or not n_imported <= s_imported or n_rest != s_rest or rebinds:
        raise ValueError(f"served analogs.py differs from the index's beyond the feature side: changed {changed}")
    return [*changed, *added]


def stage_entropy_reference(reference: Path, target: Path, base: Path, staged_w1: Path,
                            frozen_w1: Path | None = None) -> dict:
    """Stage the signed native-equivalent index for the released reference corpus. The staged tree's spectrum
    reader must be the one the index was built under; its analogs.py too, or else the frozen W1 tree's must be and
    the staged one pass `search_equivalent` (recorded in the binding)."""
    marker = reference / "complete.json"
    recorded_marker = file_digest(marker)
    receipt = json.loads(marker.read_text())
    mount = reference.parent / "runtime/mount.json"
    if receipt["phase"] != "entropy_reference" or file_digest(mount) != receipt["inputs"]["runtime/mount.json"]:
        raise ValueError("entropy projection does not match its native runtime receipt")
    runtime = json.loads(mount.read_text())
    assets = file_digest(base / RELEASE)
    pinned = runtime["native_source"]
    equivalent = {}
    analogs = staged_w1 / "src/casmi/analogs.py"
    if (frozen_w1 is not None and file_digest(analogs) != pinned["casmi/analogs.py"]
            and file_digest(frozen_w1 / "src/casmi/analogs.py") == pinned["casmi/analogs.py"]):
        equivalent["casmi/analogs.py"] = {
            "native_sha256": pinned["casmi/analogs.py"]["sha256"], "served_sha256": file_digest(analogs)["sha256"],
            "differs_in": search_equivalent((frozen_w1 / "src/casmi/analogs.py").read_text(), analogs.read_text())}
    if (assets != runtime["assets_manifest"]
            or any(file_digest(staged_w1 / "src" / name) != pinned[name]
                   for name in ("casmi/analogs.py", "casmi/spectra.py") if name not in equivalent)
            or (staged_w1 / "data/corpus/spectra_store").exists()
            or (staged_w1 / "data/corpus/structures.parquet").exists()):
        raise ValueError("entropy projection belongs to another frozen reference corpus or search implementation")
    snapshot(reference, target)
    if file_digest(target / "complete.json") != recorded_marker:
        raise ValueError("entropy projection receipt changed while staging")
    files = {p.relative_to(target).as_posix(): file_digest(p) for p in target.rglob("*")
             if p.is_file() and p != target / "complete.json"}
    if files != receipt["outputs"]:
        raise ValueError("entropy projection payload differs from its receipt")
    return {"receipt_sha256": recorded_marker["sha256"], "assets_sha256": assets["sha256"],
            **({"search_equivalent": equivalent} if equivalent else {})}


def stage_overlay(slug: str, inverse: dict[str | None, Path] | None, ranker: Path | None, forward: Path | None,
                  ranker_s2: Path | None, mode: str, data: list[str], base: Path, legacy_folds: int | None = None,
                  stage2_backend: str = "lightgbm", readout: Path | None = None, envprior: Path | None = None,
                  ranker_guided: Path | None = None, guided_k: int = 20, guided_refs: int = 5,
                  prior_shift: Path | None = None, frozen_w1: Path | None = None,
                  data_root: Path | None = None, inverse_catalogue: Path | None = None,
                  entropy_reference: Path | None = None, s2o: Path | None = None,
                  omni: str | None = None, smoke: bool = False, omni_checkpoint: Path | None = None,
                  morgan_rows: Path | None = None, isoformer_checkpoint: Path | None = None,
                  isoformer_mode: str = "shadow", isoformer_backbone: Path | None = None,
                  isoformer_donor_width: int = 4, isoformer_beam_shadow: bool = False) -> None:
    """Stage overlay `slug` for the staged base assets `base`.

    `s2o` (fold boosters) and `omni` (the commit whose omni source reads their channels) make a frozen W1 copy serve
    S2o: `stage_s2o`; `omni_checkpoint` serves another checkpoint of the same network in place of the one S2o's channels
    came from (a checkpoint probe: S2o's boosters read its channels unrefitted). `smoke`: a frozen W1 copy is published only if the CPU smoke on its staged tree passes
    (`kaggle/bundle_smoke.py`: real test queries through the served inverse scoring and both stages' boosters)."""
    if not slug or Path(slug).name != slug or slug in {".", "..", "assets"}:
        raise ValueError("overlay slug must be a single dataset name other than assets")
    data_root = ROOT / "data" if data_root is None else data_root
    destination = data_root / "kaggle" / slug
    for rel in data:
        path = Path(rel)
        if (path.is_absolute() or ".." in path.parts or len(path.parts) < 2 or path.parts[0] != "data"
                or path.parts[1] in {"models", "kaggle"}):
            raise ValueError(f"overlay data must be repository-relative data paths outside models and kaggle: {rel}")
    if not (base / "casmi-assets.json").is_file() or not (base / RELEASE).is_file():
        raise ValueError(f"{base} is not staged base assets")
    if frozen_w1 is not None and (inverse is not None or mode != "ranker"):
        raise ValueError("a frozen W1 overlay takes its models and ranker mode from the source release")
    if morgan_rows is not None:
        if frozen_w1 is None or MORGAN_ROWS_FILES.intersection(data):
            raise ValueError("--morgan-rows requires a frozen W1 source and supplies the entire compact store")
        data = [*data, *sorted(MORGAN_ROWS_FILES)]
    packed = GUIDED_FINGERPRINT_FILES.intersection(data)
    if frozen_w1 is not None and packed and packed != GUIDED_FINGERPRINT_FILES:
        raise ValueError("stage the complete guided fingerprint set (meta.json, fp.npy, db_to_row.npy)")
    compact = MORGAN_ROWS_FILES.intersection(data)
    if frozen_w1 is not None and compact and compact != MORGAN_ROWS_FILES:
        raise ValueError(f"stage the complete morgan-rows store ({', '.join(sorted(MORGAN_ROWS_FILES))})")
    if frozen_w1 is not None and compact and (packed or any((frozen_w1 / p).is_file() for p in GUIDED_FINGERPRINT_FILES)):
        raise ValueError("choose one Morgan fingerprint store for the frozen W1 overlay")
    catalogue_pin = None
    if inverse_catalogue is not None and frozen_w1 is None:
        raise ValueError("the inverse catalogue asset requires --frozen-w1")
    if entropy_reference is not None and frozen_w1 is None:
        raise ValueError("the entropy reference asset requires --frozen-w1")
    if (s2o is None) != (omni is None) or (s2o is not None and frozen_w1 is None):
        raise ValueError("S2o's boosters and its omni release go together, on a frozen W1 copy")
    if omni_checkpoint is not None and s2o is None:
        raise ValueError("an omni checkpoint override needs S2o's omni release")
    if isoformer_checkpoint is not None and s2o is None:
        raise ValueError("an IsoFormer checkpoint needs S2o's shared Omni release")
    if frozen_w1 is not None and (packed or compact or inverse_catalogue is not None):
        db = "data/db/structures.parquet"
        source = frozen_w1 if (frozen_w1 / db).is_file() else base
        receipt = json.loads((source / RELEASE).read_text())["files"][db]
        if compact:
            morgan_rows = morgan_rows or data_root / "e2s/morgan_rows"
            meta = json.loads((morgan_rows / "meta.json").read_text())
            if (meta.get("format") != "morgan-rows-v1" or meta.get("fingerprint") != "morgan2-2048 bits"
                    or meta.get("source", {}).get("database", {}).get("sha256") != receipt["sha256"]):
                raise ValueError("compact Morgan store belongs to another database or fingerprint format")
        if inverse_catalogue is not None:
            marker = inverse_catalogue / INVERSE_CATALOGUE_MANIFEST
            contents = json.loads(marker.read_text())
            if contents["format"] != INVERSE_CATALOGUE_FORMAT or contents["catalogue_sha256"] != receipt["sha256"]:
                raise ValueError("inverse catalogue asset belongs to another database")
            catalogue_pin = file_digest(marker)["sha256"]
    if frozen_w1 is not None:
        if frozen_w1.resolve() == destination.resolve():
            raise ValueError("the performance overlay needs a separate slug from its frozen W1 source")
        for rel in data:
            path = Path(rel)
            graph = (len(path.parts) >= 4 and path.parts[:2] == ("data", "cache")
                     and path.parts[2].startswith("rdkit-") and path.parts[3].startswith("graph_drawn_"))
            if not (graph or path.as_posix() in GUIDED_FINGERPRINT_FILES | MORGAN_ROWS_FILES):
                raise ValueError(f"unrecognized frozen W1 performance asset: {rel}")

    def build(out: Path) -> None:
        if frozen_w1 is not None:
            header = json.loads((frozen_w1 / "casmi-overlay.json").read_text())
            models = frozen_w1 / "data/models"
            if (header.get("mode") != "ranker"
                    or not all((models / name).is_file() for name in ("inverse.pt", "forward.pt", "readout.pt"))
                    or not all(len(list((models / name).glob("fold*.txt"))) == 5
                               for name in ("ranker", "ranker_g", "ranker_s2"))):
                raise ValueError("the frozen W1 source lacks its models or five-fold rankers")
            snapshot(frozen_w1 / "src", out / "src", exclude=("__pycache__",))
            snapshot(frozen_w1 / "data", out / "data")
            for name in FROZEN_W1_UPDATES:
                snapshot(ROOT / FROZEN_W1_SOURCE / name, out / "src/casmi" / name)
            for rel in data:
                source = (morgan_rows / Path(rel).name) if rel in compact else data_root / Path(rel).relative_to("data")
                snapshot(source, out / rel)
            if packed:
                meta = json.loads((out / "data/e2s/isomers/meta.json").read_text())
                if meta["database"]["sha256"] != receipt["sha256"]:
                    raise ValueError("guided fingerprint asset belongs to another database")
            header["data"] = list(dict.fromkeys([*header.get("data", []), *data]))
            if compact:
                header["compact_morgan"] = {"format": "morgan-rows-v1", "database_sha256": receipt["sha256"]}
            if catalogue_pin is not None:
                header["inverse_catalogue_sha256"] = catalogue_pin
            if s2o is not None:
                header["stage2_omni"] = stage_s2o(out, s2o, omni, omni_checkpoint, isoformer_checkpoint=isoformer_checkpoint,
                                                  isoformer_mode=isoformer_mode, isoformer_backbone=isoformer_backbone,
                                                  isoformer_donor_width=isoformer_donor_width,
                                                  isoformer_beam_shadow=isoformer_beam_shadow)
            # After S2o's patch: the index must match the analogs.py the run serves, not the one the patch replaced.
            if entropy_reference is not None:
                header["entropy_reference"] = stage_entropy_reference(entropy_reference, out / ENTROPY_REFERENCE, base,
                                                                      out, frozen_w1)
            _write_json(out / "casmi-overlay.json", header)
            _write_json(out / "dataset-metadata.json",
                        {"title": slug, "id": f"marvintmb/{slug}", "licenses": [{"name": "other"}]})
            if smoke:
                print("bundle smoke:", json.dumps(bundle_smoke().smoke(out, base)), flush=True)
            return
        copy_source(out)
        validation = snapshot_models(out, inverse, ranker, forward, ranker_s2, legacy_folds, stage2_backend,
                                     readout, envprior, ranker_guided, prior_shift) if inverse else {}
        for rel in data:
            snapshot(data_root / Path(rel).relative_to("data"), out / rel)
        require_data([base, out])
        variant_data = require_variant_data([base, out])
        _write_json(out / "casmi-overlay.json",
                    {"inverse": {str(k): str(v) for k, v in (inverse or {}).items()}, "ranker": str(ranker),
                     "forward": str(forward), "ranker_s2": str(ranker_s2), "mode": mode, "data": data,
                     "requires": [*REQUIRED, *variant_data],
                     "ranker_validation": validation, "stage2": stage2_header(out, stage2_backend, forward is not None),
                     "stage1_guided": MODELS["ranker_guided"] if ranker_guided is not None else None,
                     "guided_k": guided_k, "guided_refs": guided_refs})
        _write_json(out / "dataset-metadata.json",
                    {"title": slug, "id": f"marvintmb/{slug}", "licenses": [{"name": "other"}]})

    publish(destination, build)


def bundle_smoke():
    """kaggle/bundle_smoke.py, which is a script beside this one, not a package module."""
    spec = importlib.util.spec_from_file_location("casmi_bundle_smoke", Path(__file__).with_name("bundle_smoke.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_commit(name: str) -> str:
    return subprocess.run(["git", "rev-parse", "--verify", f"{name}^{{commit}}"], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout.strip()


def extract(commit: str, path: str, dst: Path) -> None:
    """`path` as committed at `commit` (this repository's), under `dst` at its repository-relative place."""
    tree = subprocess.run(["git", "archive", "--format=tar", commit, path], cwd=ROOT, check=True, capture_output=True)
    with tarfile.open(fileobj=io.BytesIO(tree.stdout)) as archive:
        archive.extractall(dst, filter="data")


def isoformer_binding(checkpoint: Path, backbone: Path, *, incumbent: Path | None = None,
                     donor_width: int = 4) -> dict:
    """Bind a head to its exact frozen weights and, for a separate backbone, the incumbent's counted geometry."""
    import torch

    from casmi.isoformer.checkpoints import (
        ROW_CONTEXT_FORMAT,
        checkpoint_digest,
        require_checkpoint,
        require_frozen_backbone,
    )
    from casmi.isoformer.library_live import DONOR_WIDTH, live_donor_width
    from casmi.omni.evaluate import in_tree

    identity = checkpoint_digest(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if (not isinstance(saved, dict) or not isinstance(saved.get("model_config"), dict) or not saved.get("model")
            or not isinstance(saved.get("backbone_ckpt"), str) or not saved["backbone_ckpt"]):
        raise ValueError(f"{checkpoint} does not carry an IsoFormer model and backbone path")
    require_checkpoint(saved, checkpoint)
    require_frozen_backbone(saved, checkpoint)
    if saved["model_config"].get("library_flash_analog"):
        raise ValueError("the live IsoFormer producer cannot publish a signed Flash analog sidecar")
    recorded = ROOT / Path(in_tree(saved["backbone_ckpt"]))
    backbone_sha = file_digest(backbone)["sha256"]
    if not recorded.is_file() or file_digest(recorded)["sha256"] != backbone_sha:
        raise ValueError(f"{checkpoint}: its recorded Omni backbone must match the shared release byte for byte")
    binding = {"format": "casmi.isoformer.shared.v1", "checkpoint": ISOFORMER_CHECKPOINT,
               "checkpoint_sha256": identity["sha256"], "backbone_sha256": backbone_sha,
               "precision": OMNI_PRECISION}
    if saved.get("row_context_format") == ROW_CONTEXT_FORMAT:
        binding["row_context_format"] = ROW_CONTEXT_FORMAT
    if saved["model_config"].get("library_analog"):
        binding["requires_library"] = True
    live_donor_width(binding | {"live_donor_width": donor_width})
    if donor_width > DONOR_WIDTH:
        if not saved["model_config"].get("library_donor_readout"):
            raise ValueError("wide live donors require an enabled LibraryDonorReadout")
        binding["live_donor_width"] = donor_width
    if incumbent is not None:
        original, selected = [torch.load(p, map_location="cpu", mmap=True, weights_only=False)["omni"]
                              for p in (incumbent, backbone)]
        if original["adducts"] != selected["adducts"] or selected["emission"] != "kinetics":
            raise ValueError("the IsoFormer backbone must accept the incumbent's counted kinetic adduct vocabulary")
        binding["backbone"] = ISOFORMER_BACKBONE
    return binding


def _check_omni_archive(release: Path, imports: str, checkpoint: Path | None, *, beam_shadow: bool = False) -> None:
    """Exercise the staged source with the exact head before publishing the release."""
    args = []
    if checkpoint is not None:
        imports += """
import sys
from pathlib import Path
import torch
from casmi.isoformer.eval import load_isoformer

model, cfg, _ = load_isoformer(Path(sys.argv[1]), torch.device("cpu"), frozen_only=True)
if getattr(cfg, "library_donor_readout", False):
    from casmi.isoformer.library import LibraryDonorReadout
    if not isinstance(getattr(model, "library_donor", None), LibraryDonorReadout):
        raise ValueError("the archived runtime cannot construct the enabled LibraryDonorReadout")
"""
        args.append(str(checkpoint.resolve()))
        if beam_shadow:
            imports += "\nif not cfg.use_absent_head:\n    raise ValueError('beam shadow requires an ABSENT head')"
    imported = subprocess.run(
        [sys.executable, "-c", imports, *args], cwd=release.parent, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(release / "src")},
    )
    if imported.returncode:
        raise ValueError(
            f"omni's serve call does not import or load the checkpoint from its own tree:\n{imported.stderr[-2000:]}"
        )


def stage_s2o(out: Path, boosters: Path, omni_commit: str, override: Path | None = None, *,
              isoformer_checkpoint: Path | None = None, isoformer_mode: str = "shadow",
              isoformer_backbone: Path | None = None, isoformer_donor_width: int = 4,
              isoformer_beam_shadow: bool = False) -> dict:
    """Make the frozen W1 copy at `out` serve S2o: `S2O_PATCH` over its source (only over the files it was cut from,
    `base.json` beside it; the patch's other files are new to the frozen tree, e.g. `casmi/structure/`, links to this
    repository's own modules, copied as they are at staging and recorded in the header's `patch` digests),
    `boosters`' fold*.txt in place of its stage-2 boosters (whose features must be the frozen
    ones plus `S2O_FEATURES`, and for S2o-nbL `WITHHELD_FEATURES`, nothing else) and omni's release at data/models/omni, where the patched submit.py finds
    it: `omni_commit`'s `src` (this repository's), whose serve call (`casmi.omni.serve`) reads the channels, the
    checkpoint S2o's channels came from (its contract's `omni_checkpoint`) and omni.json (`OMNI_PRECISION`). The serve
    call must import from its own tree. `override`: a checkpoint of the same network (its `model_config` equal to the
    fitted one's) served in its place, recorded as `omni_checkpoint_override`.
    Returns the header's record."""
    import lightgbm as lgb

    cut_from = json.loads((S2O_PATCH.parent / "base.json").read_text())["files"]
    for rel, sha in cut_from.items():
        if file_digest(out / "src" / rel)["sha256"] != sha:
            raise ValueError(f"the frozen W1's {rel} is not the one the S2o patch was cut from")
    if (out / "data/models/omni").exists():
        raise ValueError("the frozen W1 copy already carries an omni release")

    folds = sorted(boosters.glob("fold*.txt"))
    frozen = sorted((out / "data/models/ranker_s2").glob("fold*.txt"))
    if len(folds) != 5 or len(frozen) != 5:
        raise ValueError("S2o and the frozen stage 2 are five fold boosters each")
    names = {tuple(lgb.Booster(model_file=str(f)).feature_name()) for f in folds}
    if len(names) != 1:
        raise ValueError("S2o's fold boosters read different features")
    added = set(next(iter(names))) - set(lgb.Booster(model_file=str(frozen[0])).feature_name())
    withheld = bool(added & WITHHELD_FEATURES)
    expected = S2O_FEATURES | WITHHELD_FEATURES if withheld else S2O_FEATURES
    if added != expected:
        reads = "omni's and the withheld analogs'" if withheld else "omni's"
        raise ValueError(f"S2o's features beyond the frozen stage 2's are not {reads}: {sorted(added ^ expected)}")
    fitted = json.loads((boosters / CONTRACT).read_text())["receipt"]["config"]["omni_checkpoint"]
    if len(fitted) != 1 or not (ROOT / fitted[0]).is_file():
        raise ValueError(f"S2o's contract names no one omni checkpoint here ({fitted})")
    checkpoint = ROOT / fitted[0]
    if override is not None:
        import torch

        configs = [torch.load(c, map_location="cpu", weights_only=False)["model_config"] for c in (checkpoint, override)]
        if configs[0] != configs[1]:
            raise ValueError(f"{override} is not the network S2o's channels came from")
        checkpoint = override
    commit = resolve_commit(omni_commit)
    header = {"commit": commit, "src": "src", "ckpt": checkpoint.name, "precision": OMNI_PRECISION}
    head_backbone = isoformer_backbone if isoformer_backbone is not None else checkpoint
    if isoformer_checkpoint is not None:
        if (checkpoint.name == ISOFORMER_CHECKPOINT or
                (isoformer_backbone is not None and checkpoint.name == ISOFORMER_BACKBONE)):
            raise ValueError("the Omni backbone and IsoFormer head need distinct files")
        binding = isoformer_binding(isoformer_checkpoint, head_backbone,
                                    incumbent=checkpoint if isoformer_backbone is not None else None,
                                    donor_width=isoformer_donor_width)
        header["isoformer"] = binding
    if isoformer_beam_shadow and not header.get("isoformer", {}).get("requires_library"):
        raise ValueError("beam shadow requires an IsoFormer head with guarded live donors")
    if isoformer_beam_shadow and isoformer_mode != "shadow":
        raise ValueError("beam qualification requires IsoFormer shadow mode")
    with tempfile.TemporaryDirectory() as scratch:
        release = Path(scratch) / "omni"
        extract(commit, "src", release)
        if module_file("casmi.omni.serve", release / "src") is None:
            raise ValueError(f"{commit} has no casmi.omni.serve")
        check_import = "import casmi.omni.serve"
        if isoformer_checkpoint is not None:
            adapters = ("casmi.isoformer.kaggle_serve", "casmi.omni.serve", "casmi.setrank_nomination")
            if header["isoformer"].get("requires_library"):
                from casmi.isoformer.library_live import LIVE_LIBRARY_FORMAT

                adapters += ("casmi.isoformer.library_live", "casmi.isoformer.library_copy",
                             "casmi.isoformer.library_pack", "casmi.isoformer.library_peaks", "casmi.data.mirrors")
                header["isoformer"]["live_library"] = LIVE_LIBRARY_FORMAT
                check_import += (
                    "\nfrom inspect import signature"
                    "\nfrom casmi.isoformer.serve import score_packed, library_query_map"
                    "\nfrom casmi.isoformer.library_live import build_live_library"
                    "\nfrom casmi.isoformer.library_pack import pack_live_library"
                    "\nif not {'library_sidecar', 'library_inputs', 'library_sha'} <= set(signature(score_packed).parameters):"
                    "\n    raise ValueError('archived runtime cannot read signed live evidence')"
                )
                if "live_donor_width" in header["isoformer"]:
                    check_import += (
                        "\nfrom casmi.isoformer.library import LibraryEvidence"
                        "\nfrom casmi.isoformer.library_data import LibrarySidecar"
                        "\nif ('donor_valid' not in LibraryEvidence._fields"
                        " or 'donor_present' not in LibrarySidecar.__dataclass_fields__):"
                        "\n    raise ValueError('archived runtime cannot read wide donor sidecars')"
                    )
            # This tree's adapters, each at its place in the archived tree, recorded by its former path there
            placed = {f"src/{name.replace('.', '/')}.py": source_file(release / "src", name) for name in adapters}
            for name, target in zip(adapters, placed.values(), strict=True):
                shutil.copyfile(source_file(ROOT / "src", name), target)
            header["isoformer"].update(mode=isoformer_mode,
                                      adapters={rel: file_digest(target)["sha256"] for rel, target in placed.items()})
            check_import += ("\nfrom casmi.isoformer.serve import score_packed"
                             "\nfrom casmi.isoformer.checkpoints import checkpoint_digest"
                             "\nfrom casmi.isoformer.model import _can_flex, _neg_mask"
                             "\nimport casmi.isoformer.kaggle_serve")
            if (format_version := header["isoformer"].get("row_context_format")) is not None:
                check_import += ("\nfrom casmi.isoformer.checkpoints import row_context_metadata"
                                 f"\nif row_context_metadata(True) != {{'row_context_format': {format_version}}}:"
                                 "\n    raise ValueError('the archived runtime has an incompatible formula-row mask')")
            if isoformer_beam_shadow:
                from casmi.absent.kaggle_beam import LIVE_FORMAT

                header["isoformer"]["beam_shadow"] = LIVE_FORMAT
                check_import += ("\nfrom casmi.absent.kaggle_beam import LIVE_FORMAT, publish_live_inputs"
                                 f"\nif LIVE_FORMAT != {LIVE_FORMAT!r}:"
                                 "\n    raise ValueError('the archived runtime has an incompatible beam shadow adapter')")
        _check_omni_archive(release, check_import, isoformer_checkpoint, beam_shadow=isoformer_beam_shadow)
        (release / "omni.json").write_text(json.dumps(header, indent=1) + "\n")
        for f in sorted(S2O_PATCH.rglob("*.py")):  # a file not cut from the frozen tree is new to it
            rel = Path("src") / f.relative_to(S2O_PATCH)
            if str(f.relative_to(S2O_PATCH)) in cut_from:
                (out / rel).unlink()
            elif (out / rel).exists():
                raise ValueError(f"the S2o patch adds {rel}, which the frozen W1 already has: list it in base.json")
            snapshot(f, out / rel)
        for f in frozen:
            f.unlink()
        for f in folds:
            snapshot(f, out / "data/models/ranker_s2" / f.name)
        snapshot(boosters / CONTRACT, out / "data/models/ranker_s2" / CONTRACT)
        snapshot(release, out / "data/models/omni", exclude=("__pycache__",))
    staged_backbone = out / "data/models/omni" / checkpoint.name
    snapshot(checkpoint, staged_backbone)
    if isoformer_checkpoint is not None:
        staged_head = out / "data/models/omni" / ISOFORMER_CHECKPOINT
        snapshot(isoformer_checkpoint, staged_head)
        if isoformer_backbone is not None:
            staged_backbone = out / "data/models/omni" / ISOFORMER_BACKBONE
            snapshot(head_backbone, staged_backbone)
        if (file_digest(staged_head)["sha256"] != header["isoformer"]["checkpoint_sha256"]
                or file_digest(staged_backbone)["sha256"] != header["isoformer"]["backbone_sha256"]):
            raise ValueError("the IsoFormer head or Omni backbone changed during release staging")
    return {"boosters": str(boosters), "folds": {f.name: file_digest(f)["sha256"] for f in folds},
            "features": len(next(iter(names))), "withheld_analogs": withheld, "omni": header, "omni_checkpoint": fitted[0],
            "omni_ckpt_sha256": file_digest(checkpoint)["sha256"],
            **({"omni_checkpoint_override": str(override)} if override is not None else {}),
            "patch": {str(f.relative_to(S2O_PATCH)): file_digest(f)["sha256"] for f in sorted(S2O_PATCH.rglob("*.py"))}}


QUALIFICATION = "casmi-t4-qualification.json"  # the kernel's marker, and the runner's manifest
QUALIFICATION_RUNNER = ("t4_qualification.py", "precision_metrics.py", "omni_labelled_precision.py")
QUALIFICATION_FIELDS = {"inverse": {"src", "pack", "checkpoint", "spectra", "reference"},
                        **{arm: {"src", "pack", "checkpoint", "reference"} for arm in ("omni128", "omni512", "f0")}}
# The omni gate is an MRR@25 delta of .005 on 128 queries, below bf16's own read-to-read spread (.0066), so its
# reference must be a read at T4 precision or finer, as its read's receipt declares.
OMNI_REFERENCE_PRECISION = {"float32", "fp32", "float16", "fp16"}


def reference_precision(reference: Path) -> str | None:
    """The precision an omni score read declares in its receipt beside it (`X.json` for `X.parquet` or
    `X_channels.parquet`); None when there is no receipt or it declares none (reads before b598b23 were bf16 and
    recorded no precision)."""
    receipt = reference.with_name(reference.name.removesuffix(".parquet").removesuffix("_channels") + ".json")
    if not receipt.is_file():
        return None
    return json.loads(receipt.read_text()).get("precision")


def stage_qualification(slug: str, spec: Path, runner: str, bench: str, pins: dict[str, str],
                        data_root: Path | None = None) -> None:
    """Stage the T4 serving qualification dataset `slug`: gpufast's runner (`QUALIFICATION_RUNNER` from
    scripts/serving_parity at `runner`), the bench tree its inverse arm imports (scripts/bench at `bench`, under
    bench/), and every input `spec` names (its arms' sources, packs, checkpoints, references and spectra), with the
    manifest rewritten relative to itself as `QUALIFICATION`, which the kernel finds and runs after its submission.

    An arm in `pins` (arm=commit) reads `src` as committed there, and its spec's source must be exactly that tree;
    an unpinned arm's source is snapshotted (never what sits beside it: a reader's tree root holds only its src, so a
    read of the tree's data/ fails here as on Kaggle). Arms on one source share one copy. The staged copy must pass
    the runner's own preflight from it alone."""
    if not slug or Path(slug).name != slug or slug in {".", "..", "assets"}:
        raise ValueError("qualification slug must be a single dataset name other than assets")
    cfg = json.loads(spec.read_text())
    if not cfg or set(cfg) - set(QUALIFICATION_FIELDS):
        raise ValueError(f"{spec} names arms outside {sorted(QUALIFICATION_FIELDS)}")
    for arm, fields in cfg.items():
        if set(fields) != QUALIFICATION_FIELDS[arm]:
            raise ValueError(f"{spec}'s {arm} needs {sorted(QUALIFICATION_FIELDS[arm])}")
    if unknown := set(pins) - set(cfg):
        raise ValueError(f"pins for arms the spec lacks: {sorted(unknown)}")
    for arm, fields in cfg.items():
        if not arm.startswith("omni"):
            continue
        reference = (spec.parent / fields["reference"]).resolve(strict=True)
        if (precision := reference_precision(reference)) not in OMNI_REFERENCE_PRECISION:
            raise ValueError(f"{arm}'s reference {reference} declares precision {precision!r}; its MRR gate needs "
                             f"one of {sorted(OMNI_REFERENCE_PRECISION)}")
    references = [(spec.parent / fields["reference"]).resolve(strict=True) for fields in cfg.values()]
    if len({file_digest(r)["sha256"] for r in references}) != len(references):
        raise ValueError("two arms share one reference read")
    runner, bench = resolve_commit(runner), resolve_commit(bench)
    pins = {arm: resolve_commit(commit) for arm, commit in pins.items()}
    sources: dict[Path, str | None] = {}
    for arm, fields in cfg.items():
        src = (spec.parent / fields["src"]).resolve(strict=True)
        if sources.setdefault(src, pins.get(arm)) != pins.get(arm):
            raise ValueError(f"arms reading {src} are pinned differently")

    def build(out: Path) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            extract(runner, "scripts/serving_parity", Path(scratch))
            for name in QUALIFICATION_RUNNER:
                snapshot(Path(scratch) / "scripts/serving_parity" / name, out / name)
        extract(bench, "scripts/bench", out / "bench")
        if not (out / "bench/scripts/bench/refit_inverse_scores.py").is_file():
            raise ValueError(f"{bench}'s scripts/bench lacks the signed pack reader")
        staged_src = {}
        for src, commit in sources.items():
            name = f"{len(staged_src)}-{commit[:12]}" if commit else f"{len(staged_src)}-snapshot"
            target = out / "sources" / name
            if commit is None:
                snapshot(src, target / "src", exclude=("__pycache__",))
            else:
                extract(commit, "src", target)
                with tempfile.TemporaryDirectory() as scratch:
                    snapshot(src, Path(scratch) / "src", exclude=("__pycache__",))
                    differ = subprocess.run(["diff", "-rq", str(Path(scratch) / "src"), str(target / "src")],
                                            capture_output=True, text=True)
                if differ.returncode:
                    raise ValueError(f"{src} is not src at {commit}:\n{differ.stdout[-2000:]}")
            staged_src[src] = (target / "src").relative_to(out).as_posix()
        manifest = {}
        for arm, fields in cfg.items():
            manifest[arm] = {}
            for field, value in fields.items():
                path = (spec.parent / value).resolve(strict=True)
                if field == "src":
                    manifest[arm][field] = staged_src[path]
                    continue
                rel = Path("arms") / arm / (field if path.is_dir() else f"{field}{''.join(path.suffixes)}")
                if path.is_dir():  # a pack may be a farm of links to its parts: each part's own bytes
                    for part in sorted(path.iterdir()):
                        snapshot(part.resolve(strict=True), out / rel / part.name)
                else:
                    snapshot(path, out / rel)
                manifest[arm][field] = rel.as_posix()
        _write_json(out / QUALIFICATION, manifest)
        _write_json(out / "casmi-t4-provenance.json", {
            "spec": str(spec.resolve()), "spec_sha256": file_digest(spec)["sha256"], "runner": runner, "bench": bench,
            "sources": {staged_src[src]: {"from": str(src), "commit": commit} for src, commit in sources.items()}})
        with tempfile.TemporaryDirectory() as scratch:  # the runner's own resolution, from the staged copy alone
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            checked = subprocess.run([sys.executable, str(out / QUALIFICATION_RUNNER[0]), "--spec", str(out / QUALIFICATION),
                                      "--bench-src", str(out / "bench"), "--preflight"], cwd=scratch, env=env,
                                     capture_output=True, text=True)
        if checked.returncode:
            raise ValueError(f"the staged qualification fails its preflight:\n{checked.stderr[-2000:]}")
        for arm, fields in json.loads(checked.stdout).items():
            if outside := [v for v in fields.values() if not Path(v).is_relative_to(out.resolve())]:
                raise ValueError(f"the staged {arm} resolves outside the release: {outside}")
        _write_json(out / "dataset-metadata.json", {"title": slug, "id": f"marvintmb/{slug}", "licenses": [{"name": "other"}]})

    publish((ROOT / "data" if data_root is None else data_root) / "kaggle" / slug, build)


WRITER = ROOT / "kaggle/writer/w1.py"


def committed_source() -> str:
    """HEAD, where the working tree's `src` and `kaggle` are what it records."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()

    if dirty := git("status", "--porcelain", "--", "src", "kaggle"):
        raise ValueError(f"a writer release is staged from committed source; uncommitted:\n{dirty}")
    return git("rev-parse", "HEAD")


def stage_writer(slug: str, run: Path | None, weight: float | None, top: int, stage: dict[str, str] | None = None,
                 *, frozen: Path | None = None, data_root: Path | None = None, aprime: Path | None = None,
                 slot_fill: Path | None = None, f0: Path | None = None, commit_queries: int | None = None) -> None:
    """Stage writer release `slug`: the source tree, `run`'s best.pt as `run/best.pt`, the frozen release's entry
    point (`kaggle/writer/w1.py`) and the header the kernel reads the stage's arguments from (`arguments`:
    `casmi.aligned.serve`'s options by name; `stage` adds to the weight and the shortlist).

    `commit_queries` makes the kernel's commit run answer only that many visible molecules (the rest get the fallback),
    pinned to the visible test set's digest so that no other test set is ever cut; the scoring rerun answers all."""
    if not slug or Path(slug).name != slug or slug in {".", "..", "assets"}:
        raise ValueError("writer slug must be a single dataset name other than assets")
    data = ROOT / "data" if data_root is None else data_root
    destination = data / "kaggle" / slug
    if commit_queries is not None and commit_queries < 1:
        raise ValueError("a reduced commit run answers at least one molecule")
    if frozen is not None:
        if frozen.resolve() == destination.resolve():
            raise ValueError("use a separate slug for the frozen writer performance release")
        if run is not None or weight is not None or stage or aprime is not None or slot_fill is not None or f0 is not None:
            raise ValueError("a frozen writer retains its original checkpoint and arguments")
        checkpoint = frozen / "run/best.pt"
        header = json.loads((frozen / "casmi-writer.json").read_text())
        if "aprime" in header:  # a slot-fill release keeps its independent writer and weights
            aprime, slot_fill = frozen / "aprime", frozen / "slot_fill.json"
        if "f0" in header:
            f0 = frozen / "f0/f0.pt"
        if not isinstance(header.get("arguments"), dict):
            raise ValueError("frozen writer header lacks its original stage arguments")
        frozen_files = json.loads((frozen / RELEASE).read_text())["files"]
        frozen_source = {name: receipt for name, receipt in frozen_files.items() if name.startswith("src/")}
    else:
        import torch

        if run is None or weight is None or not weight > 0 or top < 1:
            raise ValueError("a writer release needs a run, positive weight and positive shortlist")
        head = committed_source()
        checkpoint = run / "best.pt"
        step = int(torch.load(checkpoint, map_location="cpu", weights_only=False)["step"])
        header = {"run": str(run), "step": step, "arguments": {"weight": weight, "top": top, **(stage or {})}, "head": head}
        if (aprime is None) != (slot_fill is None) or ((aprime is not None) != ((stage or {}).get("policy") == "slot_fill")):
            raise ValueError("a slot_fill policy, and only it, takes both --aprime and --slot-fill")
        if aprime is not None:
            header["arguments"] |= {"aprime": "aprime", "slot-fill": "slot_fill.json"}
            header["aprime"] = {"run": str(aprime), "step": int(torch.load(aprime / "best.pt", map_location="cpu",
                                                                             weights_only=False)["step"])}
            from casmi.absent.slotfill import Weights, check_stage

            weights = Weights.load(slot_fill)
            check_stage(weights, header["arguments"])
            reads_f0 = any(n.startswith("f0") for n in weights.names)
            if reads_f0 != (f0 is not None):
                raise ValueError("--f0 is given exactly when the slot fill's weights read F0")
        elif f0 is not None:
            raise ValueError("only a slot_fill release takes --f0")
        if f0 is not None:
            header["arguments"]["f0"] = "f0/f0.pt"
            saved = torch.load(f0, map_location="cpu", mmap=True, weights_only=True)
            header["f0"] = {"file": str(f0), "step": int(saved["step"]), "source": saved["source"]}
    header.pop("probe", None)  # probes are their own datasets (`stage_probe`)
    header.pop("commit_queries", None)
    if commit_queries is not None:  # read by the kernel (`casmi_w1_writer.py`), never passed to the stage
        visible = file_digest(data / "raw/competition/test.parquet")["sha256"]
        header["commit_queries"] = {"molecules": commit_queries, "test_sha256": visible}

    def build(out: Path) -> None:
        if frozen is None:
            copy_source(out)
        else:
            snapshot(frozen / "src", out / "src", exclude=("__pycache__",))
            staged_source = {p.relative_to(out).as_posix(): file_digest(p)
                             for p in (out / "src").rglob("*") if p.is_file()}
            if not staged_source or staged_source != frozen_source:
                raise ValueError("frozen writer source does not match its release receipt")
        snapshot(checkpoint, out / "run/best.pt")
        digest = file_digest(out / "run/best.pt")
        if aprime is not None:
            snapshot(aprime / "best.pt", out / "aprime/best.pt")
            snapshot(slot_fill, out / "slot_fill.json")
            digests = file_digest(out / "aprime/best.pt"), file_digest(out / "slot_fill.json")
            if frozen is not None and digests != (header["aprime"]["sha256"], header["slot_fill_sha256"]):
                raise ValueError("frozen writer slot-fill digest mismatch")
            header["aprime"]["sha256"], header["slot_fill_sha256"] = digests
        if f0 is not None:
            snapshot(f0, out / "f0/f0.pt")
            digest_f0 = file_digest(out / "f0/f0.pt")
            if frozen is not None and digest_f0 != header["f0"]["sha256"]:
                raise ValueError("frozen writer F0 digest mismatch")
            header["f0"]["sha256"] = digest_f0
        if frozen is not None and digest != header["checkpoint"]:
            raise ValueError("frozen writer checkpoint digest mismatch")
        snapshot(WRITER, out / WRITER.name)
        compiler = WRITER.with_name("compile_cache.py")
        snapshot(compiler, out / compiler.name)
        _write_json(out / "casmi-writer.json", {**header, "checkpoint": digest})
        _write_json(out / "dataset-metadata.json", {"title": slug, "id": f"marvintmb/{slug}", "licenses": [{"name": "other"}]})

    publish(destination, build)


def stage_probe(slug: str, probe: str, data_root: Path | None = None) -> None:
    """Stage probe dataset `slug`: `casmi-probe.json` naming one of the writer entry point's `PROBES`, which the kernel
    passes to it (`w1.py --probe`) beside an unchanged writer release."""
    if probe not in writer_probes():
        raise ValueError(f"unknown probe {probe!r}")
    if not slug or Path(slug).name != slug or slug in {".", "..", "assets"}:
        raise ValueError("probe slug must be a single dataset name other than assets")

    def build(out: Path) -> None:
        _write_json(out / "casmi-probe.json", {"probe": probe})
        _write_json(out / "dataset-metadata.json", {"title": slug, "id": f"marvintmb/{slug}", "licenses": [{"name": "other"}]})

    publish((ROOT / "data" if data_root is None else data_root) / "kaggle" / slug, build)


def stage_token_probe(slug: str, domain: str, data_root: Path | None = None, omni_domain: str | None = None,
                      full: bool = False) -> None:
    """Stage token probe dataset `slug`: `casmi-token-probe.json` naming the domain whose token the kernel has the
    inverse models read every test spectrum under (`casmi_w1_writer.token_env`), beside an unchanged release. `full`:
    the release's whole stack ranks (`"stack": "full"`), not the inverse alone; `omni_domain` (full only): the domain
    omni reads every test spectrum under."""
    if domain not in DOMAINS or (omni_domain is not None and omni_domain not in DOMAINS):
        raise ValueError(f"unknown domain {domain!r} or {omni_domain!r}")
    if omni_domain is not None and not full:
        raise ValueError("omni's domain applies only to the full stack")
    marker = {"inverse_domain": domain} | ({"omni_domain": omni_domain} if omni_domain else {}) | (
        {"stack": "full"} if full else {})
    if not slug or Path(slug).name != slug or slug in {".", "..", "assets"}:
        raise ValueError("token probe slug must be a single dataset name other than assets")

    def build(out: Path) -> None:
        _write_json(out / "casmi-token-probe.json", marker)
        _write_json(out / "dataset-metadata.json", {"title": slug, "id": f"marvintmb/{slug}", "licenses": [{"name": "other"}]})

    publish((ROOT / "data" if data_root is None else data_root) / "kaggle" / slug, build)


FALLBACK_MARKER = "casmi-fallback-marker.json"  # kaggle/writer/casmi_w1_writer.py's MARKER


def stage_fallback_marker(slug: str, data_root: Path | None = None) -> None:
    """Stage fallback-marker dataset `slug`: `casmi-fallback-marker.json`, which a probe attaches beside an unchanged
    release so the score names the first stage that raised on the hidden set (`casmi_w1_writer.MARK`: that stage's
    share of molecules answered with the fallback). Never attached to a release meant to place: without it the kernel
    falls back silently and drops nothing."""
    if not slug or Path(slug).name != slug or slug in {".", "..", "assets"}:
        raise ValueError("fallback-marker slug must be a single dataset name other than assets")

    def build(out: Path) -> None:
        _write_json(out / FALLBACK_MARKER, {"marker": True})
        _write_json(out / "dataset-metadata.json", {"title": slug, "id": f"marvintmb/{slug}", "licenses": [{"name": "other"}]})

    publish((ROOT / "data" if data_root is None else data_root) / "kaggle" / slug, build)

# The Kaggle image a release serves on (kaggle/writer/kernel-metadata.json's): CPython 3.12 on x86_64, glibc 2.35, and
# a CUDA 13.0 driver (580.178, read by a T4 run on it, 2026-11-22: ABLATIONS "e2e 22746").
RUNTIME = "casmi-torch.json"
RUNTIME_ROOT = "torch"
# Not an archive extension: Kaggle expands archives it recognises on upload, and the kernel streams this one itself.
RUNTIME_SITE = "torch-site.bin"
RUNTIME_MARKERS = {"sys_platform": "linux", "platform_system": "Linux", "platform_machine": "x86_64", "os_name": "posix",
                   "python_version": "3.12", "python_full_version": "3.12.13", "implementation_name": "cpython",
                   "platform_python_implementation": "CPython"}
RUNTIME_PLATFORMS = (*(f"manylinux_2_{minor}_x86_64" for minor in range(35, 4, -1)), "manylinux2014_x86_64",
                     "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64")


def runtime_closure(locked: list[dict] | None = None, root: str = RUNTIME_ROOT) -> dict[str, dict]:
    """`root` and everything it needs on the Kaggle image (`RUNTIME_MARKERS`), as locked (uv.lock's packages, by
    default this tree's): name to its lock entry."""
    if locked is None:
        locked = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    packages = {canonicalize_name(p["name"]): p for p in locked}
    closure: dict[str, dict] = {}
    extras: dict[str, set[str]] = {}
    pending = [(canonicalize_name(root), frozenset())]
    while pending:
        name, wanted = pending.pop()
        if name in closure and wanted <= extras[name]:
            continue
        package = packages[name]
        closure[name] = package
        extras.setdefault(name, set()).update(wanted)
        for dep in [*package.get("dependencies", ()),
                    *(d for e in wanted for d in package.get("optional-dependencies", {}).get(e, ()))]:
            if "marker" not in dep or Marker(dep["marker"]).evaluate(RUNTIME_MARKERS):
                pending.append((canonicalize_name(dep["name"]), frozenset(dep.get("extra", ()))))
    return closure


def runtime_wheel(package: dict) -> dict:
    """The lock's wheel of `package` the image installs: its most specific tag the image supports."""
    supported = [*tags.cpython_tags((3, 12), platforms=RUNTIME_PLATFORMS),
                 *tags.compatible_tags((3, 12), platforms=RUNTIME_PLATFORMS)]
    rank = {tag: i for i, tag in enumerate(supported)}
    scored = []
    for wheel in package.get("wheels", ()):
        _, _, _, wheel_tags = parse_wheel_filename(unquote(wheel["url"].rsplit("/", 1)[-1]))
        if hits := [rank[t] for t in wheel_tags if t in rank]:
            scored.append((min(hits), wheel))
    if not scored:
        raise ValueError(f"no locked wheel of {package['name']} {package['version']} installs on the image")
    return min(scored, key=lambda s: s[0])[1]


def fetch_wheel(wheel: dict, cache: Path) -> Path:
    """A locked wheel (`runtime_wheel`) in `cache`, downloaded once and checked against uv.lock's sha256."""
    file = unquote(wheel["url"].rsplit("/", 1)[-1])
    target, (algorithm, digest) = cache / file, wheel["hash"].split(":", 1)
    if algorithm != "sha256":
        raise ValueError(f"{file}: the lock's hash is {algorithm}, not sha256")
    if not (target.is_file() and file_digest(target)["sha256"] == digest):
        cache.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f".{file}.{uuid.uuid4().hex}")
        with urlopen(wheel["url"]) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream, 1 << 24)
        partial.replace(target)
        if file_digest(target)["sha256"] != digest:
            raise ValueError(f"{file} does not match uv.lock's {digest}")
    return target


def gzip_tar(source: Path, destination: Path, receipt: dict) -> dict:
    """Encode an existing plain tar once while checking the source digest and counting both byte lengths."""
    raw, stored = hashlib.sha256(), hashlib.sha256()
    compressor = zlib.compressobj(level=1, wbits=31)
    n = 0
    with source.open("rb") as inp, destination.open("wb") as out:
        while chunk := inp.read(1 << 24):
            n += len(chunk)
            raw.update(chunk)
            packed = compressor.compress(chunk)
            stored.update(packed)
            out.write(packed)
        tail = compressor.flush()
        stored.update(tail)
        out.write(tail)
    if raw.hexdigest() != receipt["sha256"] or n != receipt.get("bytes", n):
        raise ValueError(f"{source}: SHA256 mismatch against the original tar receipt")
    return {"codec": "gzip", "sha256": stored.hexdigest(), "bytes": destination.stat().st_size,
            "expanded_bytes": n}


def stage_runtime(slug: str, data_root: Path | None = None, site_from: Path | None = None) -> None:
    """Stage the torch runtime dataset `slug`: torch's closure as uv.lock pins it for the image (its CUDA 13
    libraries, triton, and the pure-Python rest), so a release serves under the torch dev measured rather than the
    image's own (2.10, whose Inductor fails omni's compiled edge count: ABLATIONS "e2e 22746").

    The wheels are installed here, once, into one site directory with its bytecode compiled for the image's Python,
    and shipped as a gzip-compressed tar (`RUNTIME_SITE`) that the kernel puts first on the path. With
    `site_from`, encode an existing verified plain site tar without reinstalling its wheels.
    `RUNTIME` names each package with its version. The wheels are kept under data/cache/kaggle-wheels."""
    if not slug or Path(slug).name != slug or slug in {".", "..", "assets"}:
        raise ValueError("runtime slug must be a single dataset name other than assets")
    data = ROOT / "data" if data_root is None else data_root
    out = data / "kaggle" / slug
    if site_from is not None and out.resolve() == site_from.resolve():
        raise ValueError("stage the compressed runtime under a new slug")

    def build(staging: Path) -> None:
        if site_from is None:
            closure = runtime_closure()
            wheels = [fetch_wheel(runtime_wheel(closure[name]), data / "cache/kaggle-wheels") for name in sorted(closure)]
            with tempfile.TemporaryDirectory(dir=staging.parent, prefix=f".{slug}-site-") as tmp:
                site = Path(tmp) / "site"
                subprocess.run(["uv", "pip", "install", "--quiet", "--no-index", "--no-deps", "--compile-bytecode",
                                "--python", RUNTIME_MARKERS["python_full_version"], "--target", str(site),
                                *map(str, wheels)], check=True)
                # Keep modes (ptxas stays executable) and mtimes (each .pyc is checked against its source's).
                subprocess.run(["tar", "--sort=name", "--owner=0", "--group=0", "--numeric-owner", "-C", str(site),
                                "-I", "gzip -1", "-cf", str(staging / RUNTIME_SITE), "."], check=True)
            header = {"root": RUNTIME_ROOT, "markers": RUNTIME_MARKERS,
                      "packages": {n: closure[n]["version"] for n in sorted(closure)}, "site": RUNTIME_SITE}
        else:
            files = json.loads((site_from / RELEASE).read_text())["files"]
            marker = site_from / RUNTIME
            if file_digest(marker) != files.get(RUNTIME):
                raise ValueError(f"{marker}: runtime marker does not match its release")
            header = json.loads(marker.read_text())
            if header.get("site") != RUNTIME_SITE or header.get("site_codec", "tar") != "tar":
                raise ValueError(f"{site_from}: expected a staged plain site tar")
            gzip_tar(site_from / RUNTIME_SITE, staging / RUNTIME_SITE, files[RUNTIME_SITE])
        _write_json(staging / RUNTIME, {**header, "site_codec": "gzip"})
        _write_json(staging / "dataset-metadata.json",
                    {"title": slug, "id": f"marvintmb/{slug}", "licenses": [{"name": "other"}]})

    publish(out, build)


ISOMERS = "casmi-isomers.json"  # the kernel's marker (`casmi_w1_writer.ISOMERS`)
ISOMERS_FILES = ("fp.npy", "db_to_row.npy", "meta.json")  # `casmi.generate.guided.catalogue_fingerprints` reads


def stage_isomers(slug: str, data_root: Path | None = None) -> None:
    """Stage the guided seeds' fingerprint catalogue `slug`: data/e2s/isomers's packed Morgan bits by database row,
    as the frozen guided stage reads them in place of computing (kernel `mount_isomers`; maint's gate 23772 found
    them byte-equal to the frozen `_morgan_chunk`). Refused unless they were built from the assets' database: the
    frozen reader ignores them otherwise. The files are reflinked where the filesystem can."""
    if not slug or Path(slug).name != slug or slug in {".", "..", "assets"}:
        raise ValueError("isomers slug must be a single dataset name other than assets")
    data = ROOT / "data" if data_root is None else data_root
    source = data / "e2s/isomers"
    meta = json.loads((source / "meta.json").read_text())
    db = "data/db/structures.parquet"
    assets = json.loads((data / "kaggle/assets" / RELEASE).read_text())["files"][db]["sha256"]
    if meta["database"]["sha256"] != assets:
        raise ValueError(f"{source} was built from database {meta['database']['sha256'][:8]}, the assets hold {assets[:8]}")

    def build(staging: Path) -> None:
        for name in ISOMERS_FILES:
            subprocess.run(["cp", "--reflink=auto", str(source / name), str(staging / name)], check=True)
        _write_json(staging / ISOMERS, {"root": "data/e2s/isomers", "files": list(ISOMERS_FILES), "database": db,
                                        "database_sha256": assets, "fingerprint": meta["fingerprint"]})
        _write_json(staging / "dataset-metadata.json",
                    {"title": slug, "id": f"marvintmb/{slug}", "licenses": [{"name": "other"}]})

    publish(data / "kaggle" / slug, build)


COMPILE_CACHE = "casmi-compile-cache.json"  # the kernel's harvest manifest (`casmi_w1_writer.COMPILE_CACHE`)


def stage_compile_cache(slug: str, harvest: Path, data_root: Path | None = None) -> None:
    """Stage a commit run's harvested compile caches (its output's `compile-cache/`: `casmi_w1_writer
    .harvest_compile_caches`) as dataset `slug`, which a later run restores before its stages under the same runtime.
    Compress the native tar streams for transfer. The manifest keeps the actual tar sizes for restore admission."""
    if not slug or Path(slug).name != slug or slug in {".", "..", "assets"}:
        raise ValueError("compile cache slug must be a single dataset name other than assets")
    manifest = json.loads((harvest / COMPILE_CACHE).read_text())
    archives = {entry["archive"]: entry for entry in manifest["roots"].values()}
    if not archives:
        raise ValueError(f"{harvest} harvested no compile cache")
    if expanded := [n for n in archives if Path(n).suffix in {".tar", ".zip", ".gz", ".tgz", ".bz2", ".xz", ".7z"}]:
        raise ValueError(f"{expanded}: Kaggle expands archives it recognises on upload")
    present = {p.name for p in harvest.iterdir()} - {COMPILE_CACHE}
    if present != set(archives):
        raise ValueError(f"{harvest}: missing {sorted(set(archives) - present)}, unexpected {sorted(present - set(archives))}")
    if any(Path(n).name != n or entry.get("codec", "tar") != "tar" for n, entry in archives.items()):
        raise ValueError(f"{harvest}: expected plain tar files from a native harvest")

    def build(staging: Path) -> None:
        transfer = {n: gzip_tar(harvest / n, staging / n, entry) for n, entry in archives.items()}
        roots = {name: {**entry, **transfer[entry["archive"]]} for name, entry in manifest["roots"].items()}
        _write_json(staging / COMPILE_CACHE, {**manifest, "roots": roots})
        _write_json(staging / "dataset-metadata.json",
                    {"title": slug, "id": f"marvintmb/{slug}", "licenses": [{"name": "other"}]})

    publish((ROOT / "data" if data_root is None else data_root) / "kaggle" / slug, build)


def writer_probes() -> dict:
    """The probes the writer entry point knows, from the entry point itself."""
    spec = importlib.util.spec_from_file_location("writer_entry", WRITER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PROBES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", metavar="SLUG", help="stage a writer release from a run or a frozen writer")
    ap.add_argument("--frozen-writer", type=Path, help="clone the writer model and scoring source with new launch code")
    ap.add_argument("--run", type=Path, help="the writer's run directory (its best.pt)")
    ap.add_argument("--weight", type=float, help="the writer's weight beside the served ranking's own score")
    ap.add_argument("--top", type=int, default=500, help="the served ranking's stage-2 shortlist per query")
    ap.add_argument("--stage", nargs="*", default=[], metavar="KEY=VALUE",
                    help="further `casmi.aligned.serve` options of a writer release (policy, draws, insert, bias)")
    ap.add_argument("--aprime", type=Path, help="slot_fill: the independent writer's run directory (its best.pt)")
    ap.add_argument("--slot-fill", type=Path, help="slot_fill: the scorer's weights (`casmi.absent.place --fit`)")
    ap.add_argument("--f0", type=Path, help="slot_fill: F0's weights (`casmi.one.fserve export`), if the scorer reads F0")
    ap.add_argument("--inverse", nargs="+", help="primary path and optional name=path checkpoints")
    ap.add_argument("--ranker", type=Path)
    ap.add_argument("--ranker-guided", type=Path, help="optional deployed-W1 guided Stage-1 LightGBM ensemble")
    ap.add_argument("--guided-k", type=int, default=20)
    ap.add_argument("--guided-refs", type=int, default=5)
    ap.add_argument("--forward", type=Path)
    ap.add_argument("--ranker-s2", type=Path)
    ap.add_argument("--stage2-backend", choices=["poe", "lightgbm"], default="lightgbm",
                    help="explicit stage-2 artifact backend; lightgbm retains the legacy benchmark")
    ap.add_argument("--readout", type=Path, help="fixed five-head forward readout checkpoint, required by fwd_readout")
    ap.add_argument("--envprior", type=Path, help="environment-prior counts NPZ required by env_* evidence")
    ap.add_argument("--prior-shift", type=Path,
                    help="casmi.prior_shift artifact calibrated on this Stage 2's held-out scores (test-time adaptation)")
    ap.add_argument("--legacy-folds", type=int, help="explicit fold count from an unmanaged ranker's recipe; not provenance")
    ap.add_argument("--probe-release", metavar="SLUG", help="stage a leaderboard probe dataset (with --probe)")
    ap.add_argument("--probe", choices=sorted(writer_probes()), help="the probe it names (`kaggle/writer/w1.py` PROBES)")
    ap.add_argument("--commit-queries", type=int, metavar="N",
                    help="the kernel's commit run answers only the first N visible molecules; the scoring rerun all")
    ap.add_argument("--overlay", metavar="SLUG")
    ap.add_argument("--frozen-w1", type=Path, help="source W1 overlay for a performance-only copy with the same rankers")
    ap.add_argument("--no-smoke", action="store_true",
                    help="publish a frozen W1 copy without its CPU bundle smoke (kaggle/bundle_smoke.py)")
    ap.add_argument("--inverse-catalogue", type=Path, help="bind a separately mounted catalogue cache to the frozen W1 overlay")
    ap.add_argument("--morgan-rows", type=Path, help="stage the pinned compact Morgan store instead of attaching dense isomers")
    ap.add_argument("--entropy-reference", type=Path, help="stage the signed native entropy index for the frozen corpus")
    ap.add_argument("--s2o", type=Path, help="frozen W1 copy: S2o's fold boosters in place of its stage 2 (with --omni)")
    ap.add_argument("--omni", help="frozen W1 copy: the commit whose omni source reads S2o's channels (with --s2o)")
    ap.add_argument("--omni-checkpoint", type=Path,
                    help="frozen W1 copy (with --s2o): serve this checkpoint of the same omni network in place of S2o's")
    ap.add_argument("--isoformer-checkpoint", type=Path,
                    help="stage an IsoFormer head using this release's exact Omni backbone (with --s2o)")
    ap.add_argument("--isoformer-backbone", type=Path,
                    help="stage the head's separate frozen Omni backbone when it differs from the incumbent")
    ap.add_argument("--isoformer-donor-width", type=int, choices=range(4, 26), default=4,
                    help="live reference donor slots with peak alignment on the first four")
    ap.add_argument("--isoformer-beam-shadow", action="store_true",
                    help="qualify served-only C3 beam nominations without changing the ranking")
    ap.add_argument("--isoformer-mode", choices=("shadow", "rerank"), default="shadow",
                    help="score the union or also apply its order to the nominated incumbent slots")
    ap.add_argument("--token-probe", metavar="SLUG", help="stage a token probe dataset (with --inverse-domain)")
    ap.add_argument("--inverse-domain", choices=DOMAINS, help="token probe: the domain the inverse reads every test spectrum as")
    ap.add_argument("--omni-domain", choices=DOMAINS, help="token probe (with --full-stack): the domain omni reads them as")
    ap.add_argument("--full-stack", action="store_true", help="token probe: the release's whole stack ranks, not the inverse")
    ap.add_argument("--fallback-marker", metavar="SLUG",
                    help="stage the probe-only dataset that marks a hidden-rerun fallback in the score")
    ap.add_argument("--runtime", metavar="SLUG", help="stage the torch runtime dataset as one compressed site tar")
    ap.add_argument("--runtime-site-from", type=Path, help="repack a staged plain site tar without installing wheels")
    ap.add_argument("--isomers", metavar="SLUG", help="stage the guided seeds' fingerprint catalogue (data/e2s/isomers)")
    ap.add_argument("--compile-cache", metavar="SLUG", help="stage a commit run's harvested compile caches (with --harvest)")
    ap.add_argument("--harvest", type=Path, help="compile cache: the run output's compile-cache directory")
    ap.add_argument("--qualification", metavar="SLUG", help="stage the T4 serving qualification dataset (with --spec)")
    ap.add_argument("--spec", type=Path, help="qualification: the runner's manifest, naming every arm's inputs")
    ap.add_argument("--runner", help="qualification: the commit of scripts/serving_parity's runner")
    ap.add_argument("--bench", help="qualification: the commit of scripts/bench, which the inverse arm imports")
    ap.add_argument("--pin", nargs="*", default=[], metavar="ARM=COMMIT",
                    help="qualification: arms whose source is src at a commit (checked against the spec's)")
    ap.add_argument("--mode", default="ranker", choices=["ranker", "prior", "np-prior", "np-last"])
    ap.add_argument("--data", nargs="*", default=[])
    ap.add_argument("--data-root", type=Path, help="shared data directory for staged output and overlay inputs")
    ap.add_argument("--base", type=Path, help="the staged base assets an overlay runs on (required with --overlay)")
    args = ap.parse_args()
    if args.frozen_w1 is not None and (not args.overlay or args.writer):
        ap.error("--frozen-w1 requires --overlay")
    if args.inverse_catalogue is not None and args.frozen_w1 is None:
        ap.error("--inverse-catalogue requires --frozen-w1")
    if args.morgan_rows is not None and args.frozen_w1 is None:
        ap.error("--morgan-rows requires --frozen-w1")
    if args.entropy_reference is not None and args.frozen_w1 is None:
        ap.error("--entropy-reference requires --frozen-w1")
    if (args.s2o is None) != (args.omni is None) or (args.s2o is not None and args.frozen_w1 is None):
        ap.error("--s2o and --omni go together and require --frozen-w1")
    if args.isoformer_checkpoint is not None and args.s2o is None:
        ap.error("--isoformer-checkpoint requires --s2o")
    if args.isoformer_checkpoint is None and (args.isoformer_mode != "shadow" or args.isoformer_backbone is not None
                                              or args.isoformer_donor_width != 4 or args.isoformer_beam_shadow):
        ap.error("IsoFormer serving options require --isoformer-checkpoint")
    if (args.token_probe is None) != (args.inverse_domain is None):
        ap.error("--token-probe and --inverse-domain go together")
    if args.frozen_writer is not None and (not args.writer or args.overlay):
        ap.error("--frozen-writer requires --writer")
    if (args.probe is None) != (args.probe_release is None):
        ap.error("--probe-release and --probe go together")
    if args.commit_queries is not None and not args.writer:
        ap.error("--commit-queries requires --writer")
    if args.runtime_site_from is not None and args.runtime is None:
        ap.error("--runtime-site-from requires --runtime")
    if args.probe_release and (args.writer or args.overlay):
        ap.error("a probe dataset is staged on its own")
    if args.data_root is not None and not (args.overlay or args.writer or args.probe_release or args.qualification
                                           or args.runtime or args.isomers or args.token_probe
                                           or args.fallback_marker or args.compile_cache):
        ap.error("--data-root requires --overlay, --writer, --probe-release, --token-probe, --fallback-marker, "
                 "--qualification, --runtime, --isomers or --compile-cache")
    if (args.compile_cache is None) != (args.harvest is None):
        ap.error("--compile-cache and --harvest go together")
    if args.compile_cache:
        if args.writer or args.overlay or args.probe_release or args.qualification or args.runtime or args.isomers:
            ap.error("a compile cache dataset is staged on its own")
        stage_compile_cache(args.compile_cache, args.harvest, data_root=args.data_root)
        return
    if args.fallback_marker:
        if args.writer or args.overlay or args.probe_release or args.token_probe or args.qualification or args.runtime:
            ap.error("a fallback-marker dataset is staged on its own")
        stage_fallback_marker(args.fallback_marker, data_root=args.data_root)
        return
    if args.isomers:
        if args.writer or args.overlay or args.probe_release or args.qualification or args.runtime:
            ap.error("an isomers dataset is staged on its own")
        stage_isomers(args.isomers, data_root=args.data_root)
        return
    if args.runtime:
        if args.writer or args.overlay or args.probe_release or args.qualification:
            ap.error("a runtime dataset is staged on its own")
        stage_runtime(args.runtime, data_root=args.data_root, site_from=args.runtime_site_from)
        return
    if args.qualification:
        if args.spec is None or args.runner is None or args.bench is None:
            ap.error("--qualification requires --spec, --runner and --bench")
        if args.writer or args.overlay or args.probe_release:
            ap.error("a qualification dataset is staged on its own")
        stage_qualification(args.qualification, args.spec, args.runner, args.bench,
                            dict(x.split("=", 1) for x in args.pin), data_root=args.data_root)
        return
    if args.probe_release:
        stage_probe(args.probe_release, args.probe, data_root=args.data_root)
        return
    if args.token_probe:
        if args.writer or args.overlay:
            ap.error("a token probe dataset is staged on its own")
        stage_token_probe(args.token_probe, args.inverse_domain, data_root=args.data_root, omni_domain=args.omni_domain,
                          full=args.full_stack)
        return
    if args.writer:
        if args.frozen_writer is None and (args.run is None or args.weight is None):
            ap.error("--writer requires --run and --weight")
        stage_writer(args.writer, args.run, args.weight, args.top, dict(x.split("=", 1) for x in args.stage),
                     frozen=args.frozen_writer, data_root=args.data_root, aprime=args.aprime, slot_fill=args.slot_fill,
                     f0=args.f0, commit_queries=args.commit_queries)
        return
    try:
        inverse = None if args.inverse is None else inverse_models(args.inverse)
    except ValueError as error:
        ap.error(str(error))
    if inverse is not None and None not in inverse:
        ap.error("one inverse model must be primary (given without a name)")
    if (inverse is None) != (args.ranker is None):
        ap.error("--inverse and --ranker go together")
    if args.ranker_guided is not None and (args.ranker is None or args.guided_k < 1 or args.guided_refs < 1):
        ap.error("--ranker-guided requires a stage-1 ranker and positive --guided-k/--guided-refs")
    if (args.forward is None) != (args.ranker_s2 is None):
        ap.error("--forward and --ranker-s2 go together")
    if args.forward is not None and args.ranker is None:
        ap.error("stage 2 requires a stage-1 ranker")
    if args.stage2_backend == "poe" and args.forward is None:
        ap.error("--stage2-backend poe requires --forward and --ranker-s2")
    if (args.readout is not None or args.envprior is not None or args.prior_shift is not None) and args.forward is None:
        ap.error("--readout, --envprior and --prior-shift require stage 2")
    if args.overlay:
        if args.base is None:
            ap.error("--overlay requires --base, the staged base assets it runs on")
        stage_overlay(args.overlay, inverse, args.ranker, args.forward, args.ranker_s2, args.mode, args.data,
                      args.base, args.legacy_folds, args.stage2_backend, args.readout, args.envprior,
                      args.ranker_guided, args.guided_k, args.guided_refs, args.prior_shift, args.frozen_w1, args.data_root,
                      args.inverse_catalogue, args.entropy_reference, args.s2o, args.omni,
                      smoke=args.frozen_w1 is not None and not args.no_smoke, omni_checkpoint=args.omni_checkpoint,
                      morgan_rows=args.morgan_rows, isoformer_checkpoint=args.isoformer_checkpoint,
                      isoformer_mode=args.isoformer_mode, isoformer_backbone=args.isoformer_backbone,
                      isoformer_donor_width=args.isoformer_donor_width, isoformer_beam_shadow=args.isoformer_beam_shadow)
        return
    if inverse is None or args.data:
        ap.error("base assets require a model pair and use DATA rather than --data")

    def build(out: Path) -> None:
        copy_source(out)
        validation = snapshot_models(out, inverse, args.ranker, args.forward, args.ranker_s2, args.legacy_folds,
                                     args.stage2_backend, args.readout, args.envprior, args.ranker_guided,
                                     args.prior_shift)
        data = [*DATA, *([VARIANT_DATA] if (ROOT / VARIANT_DATA).is_file() else [])]
        for rel in data:
            snapshot(ROOT / rel, out / rel)
        require_data([out])
        variant_data = require_variant_data([out])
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
        _write_json(out / "casmi-assets.json", {"wheels": got, "data": data, "requires": [*REQUIRED, *variant_data],
                    "inverse": {str(k): str(v) for k, v in inverse.items()}, "ranker": str(args.ranker),
                    "forward": str(args.forward), "ranker_s2": str(args.ranker_s2), "ranker_validation": validation,
                    "stage2": stage2_header(out, args.stage2_backend, args.forward is not None),
                    "stage1_guided": MODELS["ranker_guided"] if args.ranker_guided is not None else None,
                    "guided_k": args.guided_k, "guided_refs": args.guided_refs})
        _write_json(out / "dataset-metadata.json",
                    {"title": "casmi-assets", "id": "marvintmb/casmi-assets", "licenses": [{"name": "other"}]})

    publish(OUT, build)


if __name__ == "__main__":
    main()
