"""Stage the Kaggle dataset & kernel layout for `marvintmb/casmi-arm-c3-v7` (ready for 1-command hot-swap & push).

Produces under `data/tmp/kaggle_c3_live_20261126/arm-c3-v7/`:
  - `dataset/dataset-metadata.json` (`marvintmb/casmi-package-v7`, reflink-synced or linked to `package-v7/`)
  - `kernel/kernel-metadata.json` (`marvintmb/casmi-arm-c3-v7`, `NvidiaTeslaT4`, `enable_gpu=true`, `enable_internet=false`)
  - `kernel/casmi_arm_c3_v7.py` (full end-to-end fallback-safe Kaggle T4 submission kernel running
    frozen Stage-1/guided/legacy-S2 handoff -> 7-engine Stage-2 + Stage2-v5.3 -> 3-engine C3 k16_3eng -> submission.csv)
  - `composition.json` (SHA-256 custody manifest + exact hot-swap, upload, and push commands; NEVER pushes automatically)
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import shutil
import sys
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt  # noqa: E402

DEFAULT_BUNDLE = ROOT / "data/tmp/kaggle_c3_live_20261126/package-v7"
DEFAULT_OUT = ROOT / "data/tmp/kaggle_c3_live_20261126/arm-c3-v7"
DEFAULT_BASE_META = ROOT / "kaggle/writer/kernel-metadata.json"

ARM_SLUG = "marvintmb/casmi-arm-c3-v7"
DATASET_SLUG = "marvintmb/casmi-package-v7"
V7_DATASET_SOURCES = [
    "marvintmb/casmi-assets",
    "marvintmb/casmi-overlay-c3-v5",
    "marvintmb/casmi-torch-site",
    "marvintmb/casmi-isomers-morgan2",
    DATASET_SLUG,
]

# Keep the standalone compiled notebook and the writer kernel on the same mirror implementation.
_WRITER_KERNEL = run_path(str(ROOT / "kaggle/writer/casmi_w1_writer.py"))
_CATALOGUE_BOOTSTRAP = "\n\n".join((
    *(f"{name} = {_WRITER_KERNEL[name]!r}" for name in ("CATALOGUE_MANIFEST", "MIRROR_PPM", "MIRROR")),
    *(inspect.getsource(_WRITER_KERNEL[name]) for name in ("inverse_catalogue_env", "start_mirror")),
))

KERNEL_SOURCE = '''"""Kaggle T4 submission kernel for `marvintmb/casmi-arm-c3-v7` (`active-v7` 7-engine Stage-2 + 3-engine C3).

Mounted Kaggle datasets:
  - `marvintmb/casmi-assets` (`casmi-assets.json`: DB, corpus spectra_store, wheels)
  - `marvintmb/casmi-overlay-c3-v5` (`casmi-overlay.json`: frozen Stage-1 + guided + legacy S2 + `CASMI_C3_CAPTURE`)
  - `marvintmb/casmi-torch-site` (`casmi-torch.json`: pinned torch 2.14.1+cu130 site tarball)
  - `marvintmb/casmi-isomers-morgan2` (`casmi-isomers.json`: guided seeds Morgan FP catalogue)
  - `marvintmb/casmi-package-v7` (`casmi-c3-v7.json`: verified 8-checkpoint `active-v7` bundle, `Stage2-v5.3`,
    `V7Placement`, `c3_router`, `v7_handoff.py`, `v7_pipeline.py`, `v7_stage2_infer.py`, `c3_v7_pipeline.py`)

Execution flow:
  1. Serialized `MountLane` copy off `gcsfuse` into local `/tmp/casmi-v7/input/`, install runtime site, copy isomers.
  2. `harden(test.parquet)` + `commit_subset(16)` on pinned visible placeholder (FULL test set on scoring rerun!).
  3. `casmi.data.test_set` + `v7_handoff.py` (frozen Stage-1 + guided + legacy S2 -> writes verified legacy
     `submission.csv` fallback + exports `v7-proposals.parquet`, `v7-all-cands.parquet`, `c3-capture/`, `iso-counted/`).
  4. `v7_pipeline.py` (isolated subprocesses strictly from `package-v7/`):
       a. 7-engine Stage-2 (`E2E v10.2` + `Forward-v4.0` + `TreeCross-v7b-rag` + `writer_v5` + `writer_v4`)
          + `Stage2-v5.3 capped_prior_shelf_s1` -> interim `stage2_candidate.csv`.
       b. `casmi.isoformer.c3_router` (`--budget-pct 20`) + 3-engine C3 (`k16_3eng`, `Omni V4`, `V7Placement`)
          -> `candidate.csv` atomically published to `/kaggle/working/submission.csv`.
  5. `secure(submission.csv, sample_submission.csv, ledger)` guarantees valid schema; commit runs fail on any fallback,
     scoring reruns exit 0 with the best completed level (C3-v7 > Stage2-v7 > legacy S2 > Stage1 > prior > fallback).

An overlay may pin an optional inverse catalogue. The launcher mirrors only the serving test's mass windows
and gives the local path to the frozen handoff. A missing or rejected catalogue leaves the ordinary scorer path.
"""

from __future__ import annotations

import contextlib
import csv
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from pathlib import Path

INPUT = Path(os.environ.get("CASMI_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("CASMI_WORK", "/kaggle/working"))
TREE = Path(os.environ.get("CASMI_TREE", "/tmp/casmi-v7"))
RERUN = "KAGGLE_IS_COMPETITION_RERUN"
START = time.monotonic()

ISOMERS = "casmi-isomers.json"
CATALOGUE_ENV = ("CASMI_INVERSE_CATALOGUE", "CASMI_INVERSE_CATALOGUE_SHA256")
RUNTIME = "casmi-torch.json"
SITE_PTH = "casmi-runtime.pth"
COPY_BLOCK = 1 << 24
LEDGER = "CASMI_LEDGER"
FALLBACK = "CCO"
MAX_RANK = 25
NEXT = {"prior": "stage1", "stage1": "guided", "guided": "stage2", "stage2": "v7"}

# Pinned visible competition placeholder (400 molecules): commit run answers 16 molecules; scoring rerun answers ALL.
COMMIT_QUERIES = {
    "molecules": 16,
    "test_sha256": "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0",
}

SCHEMA = {
    "molecule_id": "str",
    "spectrum_id": "str",
    "ms2_mzs": "list",
    "ms2_normalized_intensities": "list",
    "base_peak_intensity": "float",
    "adduct": "str",
    "ionization_mode": "str",
    "instrument_type": "str",
    "precursor_mz": "float",
    "collision_energy_orig": "str",
    "collision_energy_ev": "list",
    "collision_energy_orig_units": "str",
}

PANDAS_NA = {
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
    "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
}

RUNTIME_REPORT = r"""
import ctypes, importlib.metadata, json, platform, sys, time


def driver_version():
    version = ctypes.c_int()
    return version.value if ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(version)) == 0 else None


start = time.monotonic()
import torch
seconds = time.monotonic() - start
devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
print(json.dumps({
    "packages": {name: importlib.metadata.version(name) for name in json.loads(sys.argv[1])},
    "torch": torch.__version__, "torch_file": torch.__file__,
    "import_s": round(seconds, 2), "cuda": torch.version.cuda, "arch": torch.cuda.get_arch_list(),
    "driver": driver_version() if devices else None,
    "devices": [{"name": d.name, "capability": [d.major, d.minor]} for d in devices],
    "python": sys.implementation.cache_tag, "machine": platform.machine()}))
"""


def stamp(what: str) -> None:
    root = next((p for p in (TREE, *TREE.parents) if p.exists()), TREE.anchor)
    free = shutil.disk_usage(root).free / 2**30
    print(f"[{time.monotonic() - START:7.0f}s] [{free:6.1f} GiB free] {what}", flush=True)


def find(name: str, required: bool = True) -> Path | None:
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    if len(hits) > 1:
        raise ValueError(f"multiple {name} files under {INPUT}: {hits}")
    if required and not hits:
        raise FileNotFoundError(f"{name} not found under {INPUT}")
    return Path(hits[0]) if hits else None


class MountLane:
    def __init__(self, root: Path):
        self.root = str(root).rstrip("/") + "/"
        self._lock = threading.Lock()
        self._holder: int | None = None
        self.spans: list[tuple[str, float, float]] = []

    @contextlib.contextmanager
    def held(self, what: str, timeout: float | None = None):
        if not self._lock.acquire(timeout=-1 if timeout is None else timeout):
            raise TimeoutError(f"{what}: mount lane held past {timeout:.0f} s")
        self._holder, t0 = threading.get_ident(), time.monotonic()
        try:
            yield
        finally:
            self._holder = None
            self.spans.append((what, t0, time.monotonic()))
            self._lock.release()


LANE = MountLane(INPUT)


def localize(
    bundles: dict[str, Path],
    skip: dict[str, tuple[str, ...]] | None = None,
    only: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, Path]:
    skip, only = skip or {}, only or {}
    local, moved, t0 = {}, 0, time.monotonic()
    for name, root in bundles.items():
        dst = TREE / "input" / name
        dst.mkdir(parents=True, exist_ok=True)
        files = sorted(root.rglob("*")) if name not in only else [root / rel for rel in only[name] if (root / rel).exists()]
        for f in files:
            rel = f.relative_to(root)
            if any(rel.as_posix().startswith(prefix) for prefix in skip.get(name, ())):
                continue
            if f.is_dir():
                (dst / rel).mkdir(parents=True, exist_ok=True)
                continue
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dst / rel)
            moved += f.stat().st_size
        local[name] = dst
    seconds = time.monotonic() - t0
    stamp(f"bundles localized: {', '.join(local)}, {moved / 1e9:.1f} GB in {seconds:.0f} s ({moved / max(seconds, 1e-3) / 1e6:.0f} MB/s)")
    return local


def verify_release(root: Path, what: str, streamed: frozenset[str] = frozenset()) -> None:
    expected = json.loads((root / "casmi-release.json").read_text())["files"]
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {"casmi-release.json", "dataset-metadata.json"}
    if actual != set(expected):
        raise ValueError(f"{what} mismatch: missing={sorted(set(expected) - actual)[:5]}, unexpected={sorted(actual - set(expected))[:5]}")
    for name, rec in expected.items():
        if name in streamed:
            continue
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != rec["sha256"]:
                raise ValueError(f"{what}: SHA256 mismatch for {name}")


def check_file(path: Path, expected: dict) -> None:
    with path.open("rb") as stream:
        observed = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.stat().st_size != expected["bytes"] or observed != expected["sha256"]:
        raise ValueError(f"artifact changed: {path.name}")


def atomic_publish(candidate: Path, out: Path, expected: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(dir=out.parent, prefix=".v7-sub-")
    stage = Path(path)
    try:
        with os.fdopen(fd, "wb") as dest, candidate.open("rb") as src:
            shutil.copyfileobj(src, dest)
        check_file(stage, expected)
        stage.replace(out)
    except BaseException:
        stage.unlink(missing_ok=True)
        raise


def unpack(archive: Path, sha256: str, out: Path, codec: str = "tar") -> None:
    if codec not in ("tar", "gzip"):
        raise ValueError(f"unknown archive codec {codec!r}")
    out.mkdir(parents=True)
    digest = hashlib.sha256()
    command = ["tar", "-xz" if codec == "gzip" else "-x", "-C", str(out), "-f", "-"]
    try:
        with archive.open("rb") as stream, subprocess.Popen(command, stdin=subprocess.PIPE) as untar:
            while chunk := stream.read(1 << 24):
                digest.update(chunk)
                untar.stdin.write(chunk)
            untar.stdin.close()
            code = untar.wait()
        if code or digest.hexdigest() != sha256:
            raise ValueError(f"{archive}: " + (f"tar exited {code}" if code else "SHA256 mismatch"))
    except Exception:
        shutil.rmtree(out, ignore_errors=True)
        raise


def copy_hashed(src: Path, dst: Path) -> str:
    digest = hashlib.sha256()
    with src.open("rb", buffering=0) as i, dst.open("wb", buffering=0) as o:
        os.posix_fadvise(i.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
        done = flushed = 0
        while chunk := i.read(COPY_BLOCK):
            digest.update(chunk)
            o.write(chunk)
            done += len(chunk)
            if done - flushed >= 16 * COPY_BLOCK:
                os.fdatasync(o.fileno())
                for f in (i, o):
                    os.posix_fadvise(f.fileno(), flushed, done - flushed, os.POSIX_FADV_DONTNEED)
                flushed = done
        os.fdatasync(o.fileno())
        for f in (i, o):
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return digest.hexdigest()


def install_runtime() -> dict:
    manifest = find(RUNTIME)
    runtime = json.loads(manifest.read_text())
    pinned = runtime["packages"]
    if (site := runtime.get("site")) is not None:
        verify_release(manifest.parent, "torch runtime", streamed=frozenset({site}))
        rec = json.loads((manifest.parent / "casmi-release.json").read_text())["files"][site]
        unpack(manifest.parent / site, rec["sha256"], TREE / "site", runtime.get("site_codec", "tar"))
        pth = Path(sysconfig.get_paths()["purelib"]) / SITE_PTH
        pth.write_text(f"import sys; sys.path.insert(0, {str(TREE / 'site')!r})\\n")
        stamp(f"torch runtime unpacked: {site} into {TREE / 'site'}")
    else:
        verify_release(manifest.parent, "torch runtime")
        wheels = [str(manifest.parent / "wheels" / name) for name in runtime["wheels"]]
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True)
        stamp(f"torch runtime installed: {len(wheels)} wheels")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    check = subprocess.run([sys.executable, "-c", RUNTIME_REPORT, json.dumps(sorted(pinned))], env=env, capture_output=True, text=True)
    if check.returncode:
        raise RuntimeError(f"torch does not import as served:\\n{check.stderr[-4000:]}")
    report = json.loads(check.stdout.strip().splitlines()[-1])
    print("torch runtime:", manifest.parent, json.dumps(report), flush=True)
    wrong = {n: (v, report["packages"][n]) for n, v in pinned.items() if report["packages"][n] != v}
    if report["torch"] != pinned["torch"]:
        wrong["torch (imported)"] = (pinned["torch"], f"{report['torch']} from {report['torch_file']}")
    if wrong:
        raise ValueError(f"torch runtime install mismatch: {wrong}")
    return report


''' + _CATALOGUE_BOOTSTRAP + '''


def mount_isomers(tree: Path, marker: Path | None, after: threading.Thread | None = None) -> threading.Thread | None:
    if marker is None:
        stamp("isomers catalogue: not attached")
        return None

    def _copy() -> None:
        staging = tree / "data/e2s/.isomers-partial"
        try:
            if after is not None:
                after.join()
            with LANE.held("isomers copy"):
                header = json.loads(marker.read_text())
                root = marker.parent
                receipts = json.loads((root / "casmi-release.json").read_text())["files"]
                need = sum(receipts[name]["bytes"] for name in header["files"])
                free = shutil.disk_usage(next(p for p in (tree, *tree.parents) if p.exists())).free
                if free < need + (12 << 30):
                    stamp(f"isomers catalogue: NOT COPIED ({free / 2**30:.0f} GiB free for {need / 2**30:.0f} GiB)")
                    return
                shutil.rmtree(staging, ignore_errors=True)
                staging.mkdir(parents=True)
                t0 = time.monotonic()
                for name in sorted(header["files"], key=lambda n: receipts[n]["bytes"]):
                    if copy_hashed(root / name, staging / name) != receipts[name]["sha256"]:
                        raise ValueError(f"{name}: SHA256 mismatch")
                with (tree / header["database"]).open("rb") as db:
                    mounted = hashlib.file_digest(db, "sha256").hexdigest()
                built = json.loads((staging / "meta.json").read_text())["database"]["sha256"]
                if (old := staging.parent / "isomers").is_dir() and not old.is_symlink():
                    shutil.rmtree(old)
                else:
                    old.unlink(missing_ok=True)
                staging.rename(staging.parent / "isomers")
                seconds = time.monotonic() - t0
                if mounted == built:
                    stamp(f"isomers catalogue LOADED: {need / 1e9:.1f} GB in {seconds:.0f} s")
                else:
                    stamp(f"isomers catalogue IGNORED: db {mounted[:8]} != {built[:8]}")
        except Exception as error:  # noqa: BLE001
            shutil.rmtree(staging, ignore_errors=True)
            stamp(f"isomers catalogue FAILED ({type(error).__name__}: {error})")

    thread = threading.Thread(target=_copy, name="isomers", daemon=True)
    thread.start()
    return thread


def commit_subset(test: Path, rerun: bool) -> Path:
    if rerun:
        stamp("commit_queries: scoring rerun, answering the whole test set")
        return test
    with test.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != COMMIT_QUERIES["test_sha256"]:
        stamp(f"commit_queries: non-placeholder test ({digest[:8]}), answering whole test set")
        return test
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(test)
    molecules = sorted(set(table.column("molecule_id").to_pylist()))
    kept = molecules[:COMMIT_QUERIES["molecules"]]
    subset = TREE / "commit/test.parquet"
    subset.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.filter(pc.is_in(table["molecule_id"], value_set=pa.array(kept))), subset)
    stamp(f"commit_queries: commit run answers {len(kept)} of {len(molecules)} visible molecules; scoring rerun answers all")
    return subset


def harden(test: Path, out: Path) -> Path:
    import polars as pl

    sys.path.insert(0, str(TREE / "src"))
    try:
        from casmi.chem import parse_adduct
    finally:
        sys.path.pop(0)

    def parses(adduct: object) -> bool:
        try:
            return isinstance(adduct, str) and parse_adduct(adduct) is not None
        except Exception:  # noqa: BLE001
            return False

    types = {"str": pl.String, "float": pl.Float64, "list": pl.List(pl.Float64)}
    t = pl.read_parquet(test)
    changes: dict[str, int] = {}
    for name, kind in SCHEMA.items():
        dtype = types[kind]
        if name not in t.columns:
            t = t.with_columns(pl.lit(None, dtype).alias(name))
            changes[f"column {name} added"] = t.height
        elif (was := t.schema[name]) != dtype:
            column = pl.col(name)
            if kind == "list" and not isinstance(t.schema[name], pl.List):
                column = pl.when(column.is_null()).then(None).otherwise(pl.concat_list(column.cast(pl.Float64, strict=False)))
            t = t.with_columns(column.cast(dtype, strict=False).alias(name))
            changes[f"column {name} cast from {was}"] = t.height
    t = t.select(*SCHEMA, *(c for c in t.columns if c not in SCHEMA))
    readable = pl.Series([parses(a) for a in t["adduct"].to_list()], dtype=pl.Boolean)
    keep = t.select(
        pl.col("molecule_id").is_not_null()
        & pl.lit(readable)
        & (pl.col("precursor_mz").is_finite() & (pl.col("precursor_mz") > 0)).fill_null(False)
    )[:, 0]
    if not keep.all():
        changes["rows dropped"] = int((~keep).sum())
        t = t.filter(keep)
    mz, inten = pl.col("ms2_mzs"), pl.col("ms2_normalized_intensities")
    whole = (
        mz.is_not_null()
        & inten.is_not_null()
        & (mz.list.len() == inten.list.len())
        & mz.list.eval(pl.element().is_finite().fill_null(False)).list.all()
        & inten.list.eval(pl.element().is_finite().fill_null(False)).list.all()
    )
    broken = t.select(~whole)[:, 0]
    if broken.any():
        changes["peak lists repaired"] = int(broken.sum())
        rows = t.with_row_index("_row").with_columns(
            mz.fill_null(pl.lit([], pl.List(pl.Float64))),
            inten.fill_null(pl.lit([], pl.List(pl.Float64))),
        )
        n = pl.min_horizontal(mz.list.len(), inten.list.len())
        peaks = (
            rows.select("_row", mz.list.head(n), inten.list.head(n))
            .explode("ms2_mzs", "ms2_normalized_intensities", empty_as_null=True)
            .filter(pl.col("ms2_mzs").is_finite() & pl.col("ms2_normalized_intensities").is_finite())
            .group_by("_row")
            .agg("ms2_mzs", "ms2_normalized_intensities")
        )
        t = (
            rows.drop("ms2_mzs", "ms2_normalized_intensities")
            .join(peaks, on="_row", how="left", maintain_order="left")
            .with_columns(
                mz.fill_null(pl.lit([], pl.List(pl.Float64))),
                inten.fill_null(pl.lit([], pl.List(pl.Float64))),
            )
            .sort("_row")
            .drop("_row")
            .select(t.columns)
        )
    sid = pl.col("spectrum_id")
    if t["spectrum_id"].null_count() or t["spectrum_id"].is_duplicated().any():
        changes["spectrum ids made unique"] = int(t["spectrum_id"].null_count() + t["spectrum_id"].is_duplicated().sum())
        t = t.with_columns(sid.fill_null(pl.format("spectrum-{}", pl.int_range(pl.len()))))
        t = t.with_columns(
            pl.when(pl.int_range(pl.len()).over(sid) > 0)
            .then(pl.format("{}~{}", sid, pl.int_range(pl.len()).over(sid)))
            .otherwise(sid)
            .alias("spectrum_id")
        )
    if not changes:
        stamp("test set read as given")
        return test
    out.parent.mkdir(parents=True, exist_ok=True)
    t.write_parquet(out)
    stamp(f"test set hardened ({t.height} rows kept): {json.dumps(changes)}")
    return out


def events(ledger: Path) -> list[dict]:
    if not ledger.is_file():
        return []
    out = []
    for line in ledger.read_text().splitlines():
        with contextlib.suppress(json.JSONDecodeError):
            out.append(json.loads(line))
    return out


def note(ledger: Path, event: str, stage: str, **detail: object) -> None:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as f:
        f.write(json.dumps({"event": event, "stage": stage, "time": time.time(), **detail}) + "\\n")


def sample_ids(sample: Path) -> list[str]:
    with sample.open(newline="") as f:
        reader = csv.reader(f)
        key = next(reader).index("molecule_id")
        return [row[key] for row in reader]


def answer(field: str | None) -> str | None:
    if field is None or field.strip() in PANDAS_NA:
        return None
    guesses = [g for g in field.split(";") if g.strip()]
    if not 1 <= len(guesses) <= MAX_RANK or any(g.strip() in PANDAS_NA for g in guesses):
        return None
    return ";".join(guesses)


def secure(out: Path, sample: Path, ledger: Path) -> dict:
    ids = sample_ids(sample)
    given: dict[str, str | None] = {}
    if out.is_file():
        with out.open(newline="") as f:
            for row in csv.DictReader(f):
                given.setdefault(row.get("molecule_id"), answer(row.get("smiles")))
    happened = events(ledger)
    fell = [e["stage"] for e in happened if e.get("event") in ("fell_back", "raised")]
    rows = {m: given.get(m) or FALLBACK for m in ids}
    report = {
        "rows": len(ids),
        "answered": sum(given.get(m) is not None for m in ids),
        "fell_back": fell,
        "reached": [e["stage"] for e in happened if e.get("event") == "reached"],
    }
    tmp = out.with_name(f".{out.name}.secure")
    with tmp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["molecule_id", "smiles"])
        writer.writerows(rows.items())
    tmp.replace(out)
    return report


def main() -> None:
    TREE.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    rerun = bool(os.environ.get(RERUN))
    workers = int(os.environ.get("CASMI_WORKERS", min(len(os.sched_getaffinity(0)), 8)))

    with LANE.held("setup"):
        test_in = find("test.parquet")
        assets_in = find("casmi-assets.json").parent
        overlay_in = find("casmi-overlay.json").parent
        v7_in = find("casmi-c3-v7.json").parent
        own_models = (overlay_in / "data/models").exists()
        local = localize(
            {"competition": test_in.parent, "assets": assets_in, "overlay": overlay_in, "package-v7": v7_in},
            skip={"assets": ("data/models/",) if own_models else ()},
            only={"competition": (test_in.name, "sample_submission.csv")},
        )
        test = local["competition"] / test_in.name
        sample = local["competition"] / "sample_submission.csv"
        assets, overlay, v7_bundle = local["assets"], local["overlay"], local["package-v7"]
        verify_release(overlay, "casmi-overlay-c3-v5")
        w1_header = json.loads((overlay / "casmi-overlay.json").read_text())
        try:
            catalogue_env = inverse_catalogue_env(w1_header, overlay, assets)
        except (OSError, ValueError, KeyError) as error:
            stamp(f"inverse catalogue rejected ({error}); the inverse features are computed")
            catalogue_env = {}
        if os.environ.get("CASMI_LOCAL_VENV") == "1":
            stamp("local venv mode: skipping runtime wheel/site install")
        else:
            wheels = sorted(glob.glob(f"{assets}/wheels/*.whl"))
            subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True)
            install_runtime()
        isomers_marker = find(ISOMERS, required=False)

    # Lay out W1 overlay tree (`TREE/src` + symlinked local copies of `assets/data` and `overlay/data`)
    if (TREE / "src").exists():
        shutil.rmtree(TREE / "src")
    shutil.copytree(overlay / "src", TREE / "src")
    for root in (assets, overlay):
        for f in (root / "data").rglob("*"):
            if not f.is_file() or (root == assets and own_models and "models" in f.relative_to(root / "data").parts[:1]):
                continue
            dst = TREE / f.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.unlink(missing_ok=True)
            dst.symlink_to(f)

    mode = w1_header["mode"]
    work = TREE / "v7/work"
    work.mkdir(parents=True, exist_ok=True)
    out = WORK / "submission.csv"
    ledger = TREE / "ledger.jsonl"
    ledger.unlink(missing_ok=True)
    stamp(f"active-v7 initialized: overlay={overlay.name} mode={mode} workers={workers} rerun={rerun}")

    def run(
        *args: object,
        path: Path,
        casmi_src: Path,
        module: bool = True,
        extra_env: dict | None = None,
        cwd: Path = TREE,
    ) -> None:
        print("+", *args, flush=True)
        env = {
            **{key: value for key, value in os.environ.items() if key not in CATALOGUE_ENV},
            LEDGER: str(ledger),
            "CASMI_SRC": str(casmi_src),
            "PYTHONPATH": str(path),
            "PYTHONDONTWRITEBYTECODE": "1",
            **(extra_env or {}),
        }
        subprocess.run([sys.executable, "-B", *(["-m"] if module else []), *map(str, args)], check=True, cwd=cwd, env=env)

    isomers = None
    try:
        hardened = harden(test, TREE / "hardened/test.parquet")
        serving_test = commit_subset(hardened, rerun)
        mirroring, catalogue = start_mirror(catalogue_env, serving_test, TREE)
        isomers = mount_isomers(TREE, isomers_marker, after=mirroring)
        run("casmi.data.test_set", "--src", serving_test, path=TREE / "src", casmi_src=TREE / "src")
        stamp("test set converted")

        if mirroring is not None:
            mirroring.join()
        handoff_env = {
            **catalogue,
            "CASMI_C3_CAPTURE": str(work / "c3-capture"),
            "CASMI_CACHE_ROOT": str(TREE / "data/cache"),
            "NUMBA_CACHE_DIR": str(work / "numba"),
        }
        # 1) Frozen Stage-1 + guided + legacy Stage-2 handoff (writes verified legacy fallback submission.csv!)
        run(
            v7_bundle / "kaggle/writer/v7_handoff.py",
            "--test", TREE / "data/test",
            "--work", work,
            "--workers", workers,
            "--", "--mode", mode, "--sample", sample, "--workers", workers, "--out", out,
            path=TREE / "src",
            casmi_src=TREE / "src",
            module=False,
            extra_env=handoff_env,
        )
        stamp("frozen Stage-1 + legacy Stage-2 handoff complete")

        # 2) Full active-v7 7-engine Stage-2 + Stage2-v5.3 + 3-engine C3 k16_3eng (fresh process, clean VRAM!)
        v7_work = work / "active-v7"
        try:
            if "v7" in os.environ.get("CASMI_FAULT", "").split(","):
                raise RuntimeError("v7: injected fault")
            v7_src = v7_bundle / "src"
            run(
                v7_bundle / "kaggle/writer/v7_pipeline.py",
                "--bundle", v7_bundle,
                "--capture", work / "c3-capture",
                "--test", TREE / "data/test",
                "--proposals", work / "v7-proposals.parquet",
                "--all-cands", work / "v7-all-cands.parquet",
                "--reference-root", TREE / "data/corpus",
                "--sample", sample,
                "--out", v7_work,
                "--workers", workers,
                "--k-limit", 128,
                "--c3-budget-pct", 20,
                path=Path(f"{v7_src}:{v7_bundle}"),
                casmi_src=v7_src,
                module=False,
                cwd=v7_bundle,
                extra_env={
                    "CASMI_CACHE_ROOT": str(TREE / "data/cache"),
                    "NUMBA_CACHE_DIR": str(work / "v7-numba"),
                },
            )
            proof = json.loads((v7_work / "pipeline.json").read_text())
            atomic_publish(v7_work / "candidate.csv", out, proof["inputs"]["candidate"])
            note(ledger, "reached", "v7", c3_fell_back=proof["config"].get("c3_fell_back", False))
            if proof["config"].get("c3_fell_back"):
                note(ledger, "fell_back", "c3", error=str(proof["config"].get("c3", {}).get("error", "c3 fallback"))[:2000])
                stamp("FALLBACK: active-v7 C3 fell back; Stage2-v5.3 7-engine submission published")
            else:
                stamp(f"active-v7 published: {json.dumps(proof['config'])}")
        except Exception as error:  # noqa: BLE001 - keep interim Stage2-v7 if present, else legacy Stage2
            stage2_csv = v7_work / "stage2_candidate.csv"
            if stage2_csv.is_file() and stage2_csv.stat().st_size > 0:
                shutil.copyfile(stage2_csv, out)
                note(ledger, "fell_back", "v7_c3", error=f"{type(error).__name__}: {str(error)[:2000]}")
                stamp(f"FALLBACK: active-v7 raised ({error}); interim Stage2-v7 submission retained")
            else:
                note(ledger, "fell_back", "v7", error=f"{type(error).__name__}: {str(error)[:2000]}")
                stamp(f"FALLBACK: active-v7 raised ({error}); legacy Stage-2 submission retained")
    except Exception as error:  # noqa: BLE001 - whatever raised, last written submission stands
        reached = [e["stage"] for e in events(ledger) if e.get("event") == "reached"]
        stage = NEXT.get(reached[-1], "v7") if reached else "pipeline"
        note(ledger, "raised", stage, error=f"{type(error).__name__}: {str(error)[:2000]}")
        stamp(f"FALLBACK: pipeline raised in {stage} ({type(error).__name__}: {error})")

    try:
        report = secure(out, sample, ledger)
    except Exception as error:  # noqa: BLE001
        report = {"fell_back": [e["stage"] for e in events(ledger) if e.get("event") in ("fell_back", "raised")]}
        stamp(f"FALLBACK: secure check failed ({type(error).__name__}: {error})")

    if isomers is not None and isomers.is_alive():
        stamp("isomers catalogue: still copying at pipeline end")
    stamp(f"submission written: {json.dumps(report)}")
    stamp("mount lane: " + ", ".join(f"{what} {t1 - t0:.0f} s" for what, t0, t1 in LANE.spans))
    if report.get("fell_back") and not rerun:
        raise SystemExit(f"commit run fell back ({report['fell_back']}): submission is not the release's")


if __name__ == "__main__":
    main()
'''


def _load_verify(bundle: Path):
    spec = importlib.util.spec_from_file_location("_v7_pipe_stage", bundle / "kaggle/writer/c3_v7_pipeline.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.verify_v7_bundle


def stage_arm(
    *,
    bundle: Path = DEFAULT_BUNDLE,
    out: Path = DEFAULT_OUT,
    base_meta: Path = DEFAULT_BASE_META,
    overwrite: bool = False,
    release_ready: bool = False,
) -> dict:
    verify_v7_bundle = _load_verify(bundle)
    manifest = verify_v7_bundle(bundle)
    perm_gate = manifest.get("e2e_table_perm_gate") or {"threshold": 0.100, "measured": None, "passed": False}
    if release_ready and not perm_gate.get("passed"):
        raise ValueError(
            f"HARD RELEASE GATE FAILED: bundle {bundle} has e2e_table_perm_gate={perm_gate}; "
            "do NOT upload or push until E2E v10.2 clears table_perm <= 0.100"
        )
    base = json.loads(base_meta.read_text())

    dataset_meta = {
        "title": "casmi-package-v7",
        "id": DATASET_SLUG,
        "licenses": [{"name": "other"}],
    }

    kernel_meta = {
        **base,
        "id": ARM_SLUG,
        "title": "casmi-arm-c3-v7",
        "code_file": "casmi_arm_c3_v7.py",
        "dataset_sources": list(V7_DATASET_SOURCES),
        "enable_gpu": True,
        "enable_internet": False,
        "machine_shape": "NvidiaTeslaT4",
    }

    compile(KERNEL_SOURCE, "casmi_arm_c3_v7.py", "exec")

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not overwrite:
        raise FileExistsError(f"arm layout already exists (pass --overwrite): {out}")

    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp:
        stage = Path(tmp) / "arm"
        ds_dir = stage / "dataset"
        kn_dir = stage / "kernel"
        ds_dir.mkdir(parents=True)
        kn_dir.mkdir(parents=True)

        (ds_dir / "dataset-metadata.json").write_text(json.dumps(dataset_meta, indent=2) + "\n")
        (ds_dir / "package-v7").symlink_to(bundle.resolve())
        (kn_dir / "kernel-metadata.json").write_text(json.dumps(kernel_meta, indent=2) + "\n")
        (kn_dir / "casmi_arm_c3_v7.py").write_text(KERNEL_SOURCE)

        composition = {
            "format": "casmi-arm-c3-v7-staging-v1",
            "arm_slug": ARM_SLUG,
            "dataset_slug": DATASET_SLUG,
            "dataset_sources": list(V7_DATASET_SOURCES),
            "bundle_path": str(bundle.resolve()),
            "bundle_status": manifest.get("status"),
            "e2e_table_perm_gate": perm_gate,
            "upload_blocked_reason": (
                None
                if perm_gate.get("passed")
                else "BLOCKED: E2E np500/table_perm must be <= 0.100 before Kaggle upload/push"
            ),
            "bundle_manifest_digest": receipt.file_digest(bundle / "casmi-c3-v7.json"),
            "engines_digest": receipt.file_digest(bundle / "engines.json"),
            "bundle_files": manifest["total_files"],
            "bundle_mib": manifest["total_mib"],
            "c3": manifest["c3"],
            "stage2_v5": manifest["stage2_v5"],
            "kernel_digest": receipt.file_digest(kn_dir / "casmi_arm_c3_v7.py"),
            "kernel_metadata_digest": receipt.file_digest(kn_dir / "kernel-metadata.json"),
            "commands": {
                "hotswap_bundle": (
                    "python scripts/kaggle/c3_stage_v7_bundle.py "
                    "--c3-pool k16_3eng --c3-arm omni_only --c3-risk 1 "
                    "--e2e-ckpt runs/isoformer/e2e-v10-2-cascade-s3perm/ema_fixed.pt --e2e-version e2e-v10.2-s3perm --e2e-table-perm 0.09939 "
                    "--fwd-ckpt runs/forward/v4-cascade-normuon/ema_fixed.pt --fwd-version forward-v4-cascade "
                    "--stage2-bundle data/tmp/stage2_v53_e2e_v10_2_bundle/capped_prior_shelf_s1 --release-ready --overwrite"
                ),
                "restage_arm": "python scripts/kaggle/stage_arm_c3_v7.py --release-ready --overwrite",
                "upload_dataset_create": (
                    f"cp {out}/dataset/dataset-metadata.json {bundle}/dataset-metadata.json && "
                    f"kaggle datasets create -p {bundle} -r tar"
                ),
                "upload_dataset_version": (
                    f"cp {out}/dataset/dataset-metadata.json {bundle}/dataset-metadata.json && "
                    f"kaggle datasets version -p {bundle} -r tar -m 'active-v7 release'"
                ),
                "push_kernel": f"kaggle kernels push -p {out}/kernel",
            },
        }
        receipt.write(stage / "composition.json", composition)
        if out.exists():
            backup = Path(tmp) / "prev"
            out.rename(backup)
            try:
                stage.rename(out)
            except Exception:
                backup.rename(out)
                raise
            shutil.rmtree(backup, ignore_errors=True)
        else:
            stage.rename(out)

    print(json.dumps(composition, indent=2), flush=True)
    return composition


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--base-meta", type=Path, default=DEFAULT_BASE_META)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--release-ready", action="store_true")
    args = ap.parse_args()
    stage_arm(**vars(args))


if __name__ == "__main__":
    main()
