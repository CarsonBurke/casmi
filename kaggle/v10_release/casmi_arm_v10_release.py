"""Kaggle submission kernel: the frozen W1 release with a writer's stage between its ranking and its answers.

Three private datasets are attached: W1's assets (`casmi-assets.json`) and overlay (`casmi-overlay.json`), which are
the datasets its scored submission ran from, and a writer release (`casmi-writer.json`; `kaggle/build_assets.py
--writer`): a checkpoint, the source that reads it and the stage's arguments. W1's pipeline is laid out and run
exactly as its own kernel did, through the writer release's `w1.py`, which takes the answers from what
`casmi.aligned.serve` makes of the ranking: its stage-2 shortlist reordered within formula by the writer's
likelihood, or under a writing policy the writer's own structures (alone, or placed in that ranking). A different
checkpoint or policy is a different writer release attached to this kernel (`dataset_sources`), nothing else.

Every run is the whole pipeline, on whatever test set is attached: a commit run answers the visible placeholder
(400 molecules) and is the release's rehearsal on the competition's hardware; it also leaves W1's own answers and the
stage's report in the output (`writer/`). The scoring rerun leaves submission.csv alone.

A writer release whose header sets `commit_queries` (`build_assets.py --commit-queries N`) shortens the commit run: when
the attached test set is the visible placeholder it pins by digest, only its first N molecules (by molecule_id) are
answered and the rest get the fallback, so a seam variant reaches the scoring rerun hours sooner. Any other test set,
and every scoring rerun, is answered whole.

A v10-release whose header sets `commit_stub` (`build_kaggle_v10.py --commit-stub`) enables an ultra-lean ~30-60s
commit preflight stub gated by 4 independent locks (valid 64-hex `test_sha256` & `sample_sha256` pins,
`KAGGLE_IS_COMPETITION_RERUN` unset, normal submission mode with no check/probe/token, and live SHA-256 match on both
`test.parquet` and `sample_submission.csv`). If ANY lock fails, the 100% full pipeline runs untouched. When all 4
locks hold, it stat-verifies dataset manifests, syntax-compiles staged scripts, probes CUDA & disk space, copies
`sample_submission.csv` -> `submission.csv` atomically, writes `commit_stub_receipt.json`, and exits 0 without
copying 14 GB or running inference.

A probe dataset (`casmi-probe.json`: `{"probe": NAME}`; `kaggle/build_assets.py --probe-release`) makes the run a
leaderboard probe: its answers are cut as `w1.py --probe NAME` describes, on the commit run and the scoring rerun alike.
A token probe dataset (`casmi-token-probe.json`: `{"inverse_domain": D}`; `kaggle/build_assets.py --token-probe`)
beside an unchanged release makes the run rank each query's database candidates by the inverse model alone
(`casmi.submit --mode inverse`, no ranker or writer stage), reading every test spectrum under domain D's token. Two
such runs differing only in D are a paired read of the token on the hidden set. With `"stack": "full"` (and
`"omni_domain"`) the run is the release's whole stack instead, with only the inverse and omni reading every test
spectrum under their domains (`casmi.submit.INVERSE_DOMAIN`, `OMNI_DOMAIN`): paired with the release itself, a read of
the domain route on the hidden set.

A fourth dataset marked `casmi-ranked.json` (a served ranking of the visible test, `ranked.parquet`) makes the run a
check of the writer stage alone: the stage's output and report are left in `writer/` and no submission is written,
so such a version cannot be submitted.

A runtime dataset (`casmi-torch.json`; `kaggle/build_assets.py --runtime`) holds the torch the project locks and its
CUDA libraries, installed into one site directory and tarred, and is required: it is unpacked and put ahead of the
image's torch (2.10, whose Inductor fails omni's compiled edge count), so the release serves under the torch dev
measured, which is logged. (An older runtime of wheels is pip-installed over the image's instead.)

What the scoring rerun meets is not what the commit run did ("the hidden dataset can be larger/smaller/different
than the public dataset"): v7 (58747217) passed its commit run and then raised on the rerun, which scores nothing.
So a release run is built to end with a submission whatever the hidden set holds:
- the test set is first put in the grammar the frozen pipeline reads (`harden`): optional columns it lacks added,
  rows it cannot read (no molecule id, an adduct that does not parse, no precursor) dropped, peak lists made whole;
  a test set it already reads, the visible one, is used unchanged;
- each ranking level writes its submission as it is made (prior, stage 1, guided, stage 2: `casmi.submit.interim`),
  and a stage after the first that raises leaves the level before it (`casmi.submit.fell_back`, the writer's in
  `w1.py`), all noted in the run's ledger (`LEDGER`);
- a pipeline that dies anyway leaves the last level written; one that wrote none leaves every molecule the
  fallback answer. The file is then checked and repaired against the sample (`secure`).
On the scoring rerun that is silent: the best ranking available is the answer and the run exits 0. A commit run
with any fallback fails once its file is written, so a release that falls back on the visible test never reaches
the board as itself. A probe that attaches a marker dataset (`MARKER`, `{"marker": true}`) makes a fallback
visible in its score instead: the share `MARK` of molecules (by sha256 of their id) loses its answers, by the first
stage that raised, so a probe's public score says which stage raised on the hidden set.

CASMI_INPUT / CASMI_WORK / CASMI_TREE override the roots for local runs, and CASMI_WORKERS the worker count (Kaggle's
4 CPUs give 4).
An isomers catalogue dataset (`casmi-isomers.json`; `kaggle/build_assets.py --isomers`), when attached, holds the
packed Morgan fingerprints of the database's structures that the guided seeds read in place of computing them
(`casmi.generate.guided.catalogue_fingerprints`, ~1,300 s of v7's 1,735 s guided-seed stage). It is copied to the
tree's `data/e2s/isomers` in one sequential stream, hashed in the same read, in a thread beside the stages before
the guided one (`ISOMERS`), and logged loudly either way: the frozen reader falls back to computing in silence when
the store is absent or the mounted database is not the one it was built from.
An optional casmi-writer-compiler.json dataset restores a matching archive.
A writer-only check exports one if its casmi-ranked.json sets export_writer_compiler.
"""

import argparse
import ast
import contextlib
import csv
import glob
import hashlib
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import traceback
from pathlib import Path

INPUT = Path(os.environ.get("CASMI_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("CASMI_WORK", "/kaggle/working"))  # notebook output
TREE = Path(os.environ.get("CASMI_TREE", "/tmp/casmi"))  # code and intermediate data
RERUN = "KAGGLE_IS_COMPETITION_RERUN"
COMMIT_STUB_REQUIRED_ENV = "CASMI_COMMIT_STUB_ONLY"
# Independent launcher quota guard: billed non-rerun commits ALWAYS fail-closed unless commit-stub
# succeeds (even if the v10 dataset attachment were missing!). Scoring reruns (`KAGGLE_IS_COMPETITION_RERUN=1`)
# ALWAYS bypass stub mode and run the 100% full unbilled competition pipeline.
DEFAULT_COMMIT_STUB_ONLY = True
COMMIT_STUB_DEADLINE_S = 60
VISIBLE_TEST_SHA256 = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
VISIBLE_TEST_BYTES = 4848729
VISIBLE_SAMPLE_SHA256 = "34c45718efeb03b9d130c7f1ed5a1a72f92c8818479a49d5feef08b5a9f18e04"
VISIBLE_SAMPLE_BYTES = 43619
STUB_SMALL_HASH_MAX_BYTES = 1024 * 1024  # Hash all manifest control/script files <= 1 MiB during stub preflight
START = time.monotonic()
CATALOGUE_MANIFEST = "casmi-inverse-catalogue.json"
QUALIFICATION = "casmi-t4-qualification.json"  # gpufast's T4 serving qualification manifest, beside its runner
LIMIT_S = 9 * 3600  # Kaggle's run limit
QUALIFICATION_MARGIN_S = 30 * 60  # left between the qualification's deadline and the limit
ENTROPY_REFERENCE = Path("data/analog_reference")
ISOMERS = "casmi-isomers.json"  # the guided seeds' fingerprint catalogue (kaggle/build_assets.py --isomers)
COPY_BLOCK = 1 << 24  # bytes per read of a streamed copy; written out and dropped from the page cache every 16
RUNTIME = "casmi-torch.json"  # the torch runtime dataset (kaggle/build_assets.py --runtime)
# An unpacked runtime's site directory, put first on every interpreter's path by a `.pth` in the image's own
# site-packages: the frozen trees' subprocesses set PYTHONPATH to their own source alone, which a PYTHONPATH entry
# would not survive.
SITE_PTH = "casmi-runtime.pth"
TOKEN_PROBE = "casmi-token-probe.json"  # a token probe's switch (kaggle/build_assets.py --token-probe)
LEDGER = "CASMI_LEDGER"  # the run's ledger of levels reached and stages fallen back (`casmi.submit.LEDGER`)
MARKER = "casmi-fallback-marker.json"  # a probe's switch: mark the score with the stage that raised (`MARK`)
FALLBACK = "CCO"  # `casmi.submit.FALLBACK`: the answer of a molecule without one, which scores nothing
MAX_RANK = 25  # `casmi.metric.MAX_RANK`
# The stage after each ranking level, which a pipeline that died after writing that level died in.
NEXT = {"prior": "stage1", "stage1": "guided", "guided": "stage2", "stage2": "writer", "writer": "v10_release"}
V10_RELEASE = "casmi-v10-release.json"
V7_PACKAGE = "casmi-c3-v7.json"
# Minimal 242 MiB pure-physics checkpoints read from marvintmb/casmi-package-v7 when v10.5 orthogonal_physics is enabled
# (zero LightGBM s2, zero extra bundle bloat in casmi-v10-release)
V7_ORTHO_NEEDED = (
    "engines.json",
    "engines/e2e/ema_fixed.pt",
    "engines/e2e_backbone/ema_5176.pt",
    "engines/forward/ema_fixed.pt",
    "engines/treecross/ema_fixed.pt",
)
# Minimal 229 MiB FormulaHead ±20ppm assets (analog_v5_24k bf16 + 2.93M formula index) already in casmi-package-v7
V7_FORMULA_HEAD_NEEDED = (
    "engines/writer_v5/best_bf16.pt",
    "formula/index/group_formula.npy",
    "formula/index/group_mass.npy",
    "formula/index/meta.json",
)
# A marked probe's share of molecules left without an answer, by the first stage that raised. Far enough apart that
# a public score near .5 unmarked reads as one of about .40, .29, .19 or .05 (a stage's fallback level scores a
# little under the release); a pipeline that raised before any level was written leaves every answer the fallback.
MARK = {"writer": 0.2, "stage2": 0.4, "guided": 0.6, "stage1": 0.8}
# The visible test set's columns: what the frozen pipeline reads, by name and type (`harden`).
SCHEMA = {"molecule_id": "str", "spectrum_id": "str", "ms2_mzs": "list", "ms2_normalized_intensities": "list",
          "base_peak_intensity": "float", "adduct": "str", "ionization_mode": "str", "instrument_type": "str",
          "precursor_mz": "float", "collision_energy_orig": "str", "collision_energy_ev": "list",
          "collision_energy_orig_units": "str"}
# Run in a fresh interpreter after the runtime's install: what it serves under, against what the runtime pins.
RUNTIME_REPORT = r"""
import ctypes, importlib.metadata, json, platform, sys, time


def driver_version():  # the CUDA version the driver supports, by the driver API's own call (13000 for 13.0)
    version = ctypes.c_int()
    return version.value if ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(version)) == 0 else None


start = time.monotonic()
import torch
seconds = time.monotonic() - start
devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
try:  # where this torch's compilers keep their caches when the environment names none (`compile_roots`)
    from torch._inductor.runtime.cache_dir_utils import default_cache_dir
    from triton import knobs
    caches = {"inductor": default_cache_dir(), "triton": str(knobs.cache.dir)}
except Exception as error:  # an older runtime: the run goes on, with no compile caches restored or harvested
    caches = {"error": f"{type(error).__name__}: {error}"}
print(json.dumps({
    "packages": {name: importlib.metadata.version(name) for name in json.loads(sys.argv[1])},
    "torch": torch.__version__, "torch_file": torch.__file__,
    "import_s": round(seconds, 2), "cuda": torch.version.cuda, "arch": torch.cuda.get_arch_list(),
    "driver": driver_version() if devices else None,
    "devices": [{"name": d.name, "capability": [d.major, d.minor]} for d in devices],
    "torch_git": torch.version.git_version, "python": sys.implementation.cache_tag, "machine": platform.machine(),
    "caches": caches}))
"""


_FIND_SKIP_DIRS = frozenset({
    "__pycache__", "src", "wheels", "data", "engines", "specuni", "c1_matcher",
    "specembed", "specgen_v4", "isorefine_v2", "modular_np_v2", "isodiff_v2",
    "library_open_v2", "library_gnps", "stage_a_fast",
    "keys", "formula", "treecross", "e2e", "forward", "configs", "spectra_store", "run", "f0", "aprime",
})
_FIND_CACHE: dict[tuple[str, tuple[tuple[str, int], ...]], dict[str, list[Path]]] = {}


def _input_dir_signature(root: Path) -> tuple[tuple[str, int], ...]:
    try:
        entries = []
        with os.scandir(root) as it:
            for e in it:
                try:
                    entries.append((e.name, e.stat(follow_symlinks=False).st_mtime_ns))
                except OSError:
                    entries.append((e.name, 0))
        entries.sort()
        return tuple(entries)
    except OSError:
        return ()


def _scan_input_markers(root: Path) -> dict[str, list[Path]]:
    """Single pruned scandir walk over `root` caching all top-level/manifest filenames (avoids 17+ recursive gcsfuse globs)."""
    sig = _input_dir_signature(root)
    cache_key = (str(root), sig)
    if (cached := _FIND_CACHE.get(cache_key)) is not None:
        return cached
    index: dict[str, list[Path]] = {}
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        cur, depth = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    name = entry.name
                    if entry.is_dir(follow_symlinks=False):
                        if depth >= 1 and (name in _FIND_SKIP_DIRS or name.startswith("payload-")):
                            continue
                        if depth < 6:
                            stack.append((Path(entry.path), depth + 1))
                    else:
                        index.setdefault(name, []).append(Path(entry.path))
        except OSError:
            continue
    for hits in index.values():
        hits.sort()
    _FIND_CACHE.clear()
    _FIND_CACHE[cache_key] = index
    return index


def find(name: str, required: bool = True, *, allow_recursive_fallback: bool = True) -> Path | None:
    """By name anywhere under the input root: mount paths differ between competition and dataset versions."""
    hits = _scan_input_markers(INPUT).get(name, [])
    if not hits and required and allow_recursive_fallback:
        # Fallback to full recursive glob only if a required file lives inside a normally-pruned payload subdir.
        hits = [Path(h) for h in sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))]
    if len(hits) > 1:
        raise ValueError(f"multiple {name} files under {INPUT}: {[str(h) for h in hits]}")
    if required and not hits:
        raise FileNotFoundError(f"{name} not found under {INPUT}")
    return hits[0] if hits else None


class MountLane:
    """The one lane every read of the input mount takes. Kaggle's mount (gcsfuse, measured by marvintmb/casmi-io-probe)
    serves one read at a time: one stream reads at 200 MB/s, while 4-16 concurrent readers collapse to 2.4-2.8 MB/s.
    So the run's mount reads are serial, each holding the lane: setup (`localize`), inverse catalogue mirror,
    isomers copy, and qualification. Pipeline stages read local copies only."""

    def __init__(self, root: Path):
        self.root = str(root).rstrip("/") + "/"
        self._lock = threading.Lock()
        self._holder: int | None = None
        self.spans: list[tuple[str, float, float]] = []
        self.strays: list[str] = []

    @contextlib.contextmanager
    def held(self, what: str, timeout: float | None = None):
        if not self._lock.acquire(timeout=-1 if timeout is None else timeout):
            raise TimeoutError(f"{what}: the mount lane was still held after {timeout:.0f} s")
        self._holder, t0 = threading.get_ident(), time.monotonic()
        try:
            yield
        finally:
            self._holder = None
            self.spans.append((what, t0, time.monotonic()))
            self._lock.release()

    def audit(self, event: str, args: tuple) -> None:
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)) and self._holder != threading.get_ident():
            path = os.fsdecode(args[0])
            if path.startswith(self.root):
                self.strays.append(path)


LANE = MountLane(INPUT)


def _copy_streamed(src: Path, dst: Path, *, compute_sha256: bool = False, drop_cache: bool = False) -> tuple[int, str | None]:
    """Copy `src` to `dst` in one large-block (`COPY_BLOCK`) sequential stream, optionally hashing SHA-256 inline.

    For files larger than `COPY_BLOCK` (16 MiB), uses a single sequential reader thread feeding a bounded 3-slot
    queue to overlap gcsfuse network reads with local disk writes, SHA-256 hashing, and optional page-cache drops
    while strictly preserving `LANE`'s single-sequential-reader gcsfuse invariant.
    """
    digest = hashlib.sha256() if compute_sha256 else None
    total = 0
    try:
        src_size = src.stat().st_size
    except OSError:
        src_size = 0

    if src_size <= COPY_BLOCK and not drop_cache:
        with src.open("rb", buffering=0) as i, dst.open("wb", buffering=COPY_BLOCK) as o:
            with contextlib.suppress(OSError, AttributeError):
                os.posix_fadvise(i.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
            while chunk := i.read(COPY_BLOCK):
                if digest is not None:
                    digest.update(chunk)
                mv = memoryview(chunk)
                while mv:
                    written = o.write(mv)
                    if not written:
                        raise OSError(f"short write copying {src} -> {dst}")
                    mv = mv[written:]
                total += len(chunk)
        shutil.copymode(src, dst)
        return total, (digest.hexdigest() if digest is not None else None)

    q: queue.Queue[bytes | None] = queue.Queue(maxsize=3)
    abort = threading.Event()
    read_err: list[BaseException] = []

    with src.open("rb", buffering=0) as i, dst.open("wb", buffering=0 if drop_cache else COPY_BLOCK) as o:
        with contextlib.suppress(OSError, AttributeError):
            os.posix_fadvise(i.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)

        def _reader() -> None:
            try:
                while not abort.is_set():
                    chunk = i.read(COPY_BLOCK)
                    if not chunk:
                        break
                    while not abort.is_set():
                        try:
                            q.put(chunk, timeout=0.5)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:  # noqa: BLE001
                read_err.append(exc)
            finally:
                while True:
                    try:
                        q.put(None, timeout=0.5)
                        break
                    except queue.Full:
                        if abort.is_set():
                            with contextlib.suppress(queue.Empty):
                                q.get_nowait()
                            continue

        t = threading.Thread(target=_reader, name="stream-copy-reader", daemon=True)
        t.start()
        flushed = 0
        try:
            while True:
                chunk = q.get()
                if chunk is None:
                    break
                if digest is not None:
                    digest.update(chunk)
                mv = memoryview(chunk)
                while mv:
                    written = o.write(mv)
                    if not written:
                        raise OSError(f"short write copying {src} -> {dst}")
                    mv = mv[written:]
                total += len(chunk)
                if drop_cache and total - flushed >= 16 * COPY_BLOCK:
                    os.fdatasync(o.fileno())
                    with contextlib.suppress(OSError, AttributeError):
                        os.posix_fadvise(i.fileno(), flushed, total - flushed, os.POSIX_FADV_DONTNEED)
                        os.posix_fadvise(o.fileno(), flushed, total - flushed, os.POSIX_FADV_DONTNEED)
                    flushed = total
            if drop_cache:
                os.fdatasync(o.fileno())
                with contextlib.suppress(OSError, AttributeError):
                    os.posix_fadvise(i.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    os.posix_fadvise(o.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except BaseException:
            abort.set()
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            raise
        finally:
            t.join()
        if read_err:
            raise read_err[0]
    shutil.copymode(src, dst)
    return total, (digest.hexdigest() if digest is not None else None)


def localize(bundles: dict[str, Path], skip: dict[str, tuple[str, ...]] | None = None,
             only: dict[str, tuple[str, ...]] | None = None,
             hash_bundles: frozenset[str] = frozenset(),
             digests_out: dict[str, dict[str, str]] | None = None) -> dict[str, Path]:
    """Each attached bundle copied whole to `TREE / "input" / name`, one file at a time in one large sequential read each,
    with its modes; files under a `skip` prefix are left out, and `only` keeps just those files (e.g. competition
    test.parquet + sample_submission.csv, skipping 3 GB train.parquet). Bundles in `hash_bundles` are SHA-256 hashed
    inline during the copy (stored into `digests_out`) so `verify()` never re-reads gigabytes from disk."""
    skip, only = skip or {}, only or {}
    local, moved, t0 = {}, 0, time.monotonic()
    for name, root in bundles.items():
        dst = TREE / "input" / name
        dst.mkdir(parents=True, exist_ok=True)
        do_hash = name in hash_bundles and digests_out is not None
        bundle_digests: dict[str, str] = {}
        files = sorted(root.rglob("*")) if name not in only else [root / rel for rel in only[name] if (root / rel).exists()]
        for f in files:
            rel = f.relative_to(root)
            rel_posix = rel.as_posix()
            if any(rel_posix.startswith(prefix) for prefix in skip.get(name, ())):
                continue
            if f.is_dir():
                (dst / rel).mkdir(parents=True, exist_ok=True)
                continue
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            nbytes, sha = _copy_streamed(f, dst / rel, compute_sha256=do_hash)
            moved += nbytes
            if sha is not None:
                bundle_digests[rel_posix] = sha
        if do_hash and digests_out is not None:
            digests_out[name] = bundle_digests
        local[name] = dst
    seconds = time.monotonic() - t0
    stamp(f"bundles localized: {', '.join(local)}, {moved / 1e9:.1f} GB in {seconds:.0f} s "
          f"({moved / max(seconds, 1e-3) / 1e6:.0f} MB/s)")
    return local


def unlocalized(tree: Path, values: list[str] = ()) -> list[str]:
    """Paths into the input mount a stage could read behind the lane."""
    root = LANE.root
    hits = [str(p) for p in tree.rglob("*") if p.is_symlink() and str(p.resolve()).startswith(root)]
    return hits + [v for v in values if root in v or v == root.rstrip("/")]


def verify(root: Path, what: str = "writer release", streamed: frozenset[str] = frozenset(),
           precomputed: dict[str, str] | None = None) -> None:
    """A staged bundle's files are the ones staged (`casmi-release.json`: sha256 and size of each). Those `streamed`
    are only checked present: their reader hashes them as it reads them (`unpack`), so they are read once.
    `precomputed` supplies `{rel_posix: sha256}` computed inline during `localize()` to avoid a redundant disk read."""
    expected = json.loads((root / "casmi-release.json").read_text())["files"]
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {"casmi-release.json", "dataset-metadata.json"}
    if actual != set(expected):
        raise ValueError(f"{what} mismatch: missing={sorted(set(expected) - actual)}, unexpected={sorted(actual - set(expected))}")
    for name, receipt in expected.items():
        if name in streamed:
            continue
        dst_f = root / name
        if "bytes" in receipt and dst_f.stat().st_size != receipt["bytes"]:
            raise ValueError(f"{what}: size mismatch for {name}: got {dst_f.stat().st_size}, expected {receipt['bytes']}")
        if precomputed is not None and name in precomputed:
            obs_sha = precomputed[name]
        else:
            with dst_f.open("rb") as stream:
                obs_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if obs_sha != receipt["sha256"]:
            raise ValueError(f"{what}: SHA256 mismatch for {name}")


def verify_subset(root: Path, what: str = "bundle", precomputed: dict[str, str] | None = None) -> None:
    """Verify every file currently localized under `root` against `casmi-release.json` (used for staged startup)."""
    expected = json.loads((root / "casmi-release.json").read_text())["files"]
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {"casmi-release.json", "dataset-metadata.json"}
    unexpected = sorted(actual - set(expected))
    if unexpected:
        raise ValueError(f"{what} mismatch: unexpected={unexpected[:5]}")
    for name in sorted(actual):
        receipt = expected[name]
        dst_f = root / name
        if "bytes" in receipt and dst_f.stat().st_size != receipt["bytes"]:
            raise ValueError(f"{what}: size mismatch for {name}: got {dst_f.stat().st_size}, expected {receipt['bytes']}")
        if precomputed is not None and name in precomputed:
            obs_sha = precomputed[name]
        else:
            with dst_f.open("rb") as stream:
                obs_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if obs_sha != receipt["sha256"]:
            raise ValueError(f"{what}: SHA256 mismatch for {name}")


def stamp(what: str) -> None:
    """A log line: the run's clock and the free disk under the tree, where the stages' intermediates land."""
    root = next((p for p in (TREE, *TREE.parents) if p.exists()), TREE.anchor)
    free = shutil.disk_usage(root).free / 2**30
    print(f"[{time.monotonic() - START:7.0f}s] [{free:6.1f} GiB free] {what}", flush=True)


def _select_stratified_molecules(table, n_keep: int) -> list[str]:
    """Deterministically select `n_keep` molecules stratified across (adduct, CE regime, scan count).

    Guarantees that minority adducts (`[M+Na]+`, `[M-H]-`, `[M+CH2O2-H]-`, `[M+NH4]+`, `[M+K]+`, `[M+Cl]-`),
    Zero-CE / stepped-CE scans, and multi-scan bags are all exercised during fast-commit runs.
    """
    mids = table.column("molecule_id").to_pylist()
    adducts = table.column("adduct").to_pylist() if "adduct" in table.column_names else ["[M+H]+"] * len(mids)
    ces = table.column("collision_energy_ev").to_pylist() if "collision_energy_ev" in table.column_names else [None] * len(mids)

    per_mol_adducts: dict[str, set[str]] = {}
    per_mol_zero_ce: dict[str, bool] = {}
    per_mol_stepped: dict[str, bool] = {}
    per_mol_scans: dict[str, int] = {}
    for mid, add, ce_list in zip(mids, adducts, ces, strict=True):
        if mid is None:
            continue
        m = str(mid)
        per_mol_adducts.setdefault(m, set()).add(str(add or "unknown"))
        per_mol_scans[m] = per_mol_scans.get(m, 0) + 1
        vals = [float(x) for x in (ce_list or []) if x is not None and x == x and float(x) > 0.0]
        if not vals:
            per_mol_zero_ce[m] = True
        elif len(vals) > 1:
            per_mol_stepped[m] = True

    buckets: dict[tuple[int, str, str, str], list[str]] = {}
    for m in sorted(per_mol_adducts):
        aset = per_mol_adducts[m]
        non_mh = sorted(a for a in aset if a != "[M+H]+")
        primary_add = non_mh[0] if non_mh else "[M+H]+"
        # Minority adducts first (priority 0), common [M+H]+ after (priority 1)
        add_prio = 0 if primary_add != "[M+H]+" else 1
        ce_b = "0_zero" if per_mol_zero_ce.get(m) else ("1_stepped" if per_mol_stepped.get(m) else "2_single")
        sc_b = "0_multi" if per_mol_scans.get(m, 0) >= 3 else "1_few"
        buckets.setdefault((add_prio, primary_add, ce_b, sc_b), []).append(m)

    ordered_keys = sorted(buckets.keys())
    kept: list[str] = []
    idx_by_key = {k: 0 for k in ordered_keys}
    while len(kept) < n_keep:
        progressed = False
        for k in ordered_keys:
            i = idx_by_key[k]
            grp = buckets[k]
            if i < len(grp):
                kept.append(grp[i])
                idx_by_key[k] = i + 1
                progressed = True
                if len(kept) >= n_keep:
                    break
        if not progressed:
            break
    return sorted(kept)


def commit_subset(
    header: dict,
    test: Path,
    rerun: bool,
    check: Path | None,
    *,
    v10_header: dict | None = None,
    info_out: dict | None = None,
) -> Path:
    """The test set this run answers: `test`, or for a reduced commit run (`commit_queries`) a pinned visible
    placeholder subset (stratified across adducts/CEs when `stratified=True`), every spectrum of each, written
    under the tree. 100% IGNORED whenever `rerun=True` (`KAGGLE_IS_COMPETITION_RERUN` set) or test SHA-256 differs."""
    spec = (v10_header or {}).get("commit_queries") or header.get("commit_queries")
    if spec is None or check is not None:
        return test
    if rerun:
        print("commit_queries: scoring rerun, answering the whole test set", flush=True)
        return test
    with test.open("rb") as stream:
        obs_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if obs_sha != spec["test_sha256"]:
        print("commit_queries: the test set is not the pinned visible placeholder, answering all of it", flush=True)
        return test
    n_target = int(spec["molecules"])
    if n_target <= 0:
        return test
    # After the release's wheels are installed, like everything the pipeline imports.
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(test)
    molecules = sorted(set(table.column("molecule_id").to_pylist()))
    if n_target >= len(molecules):
        return test
    stratified = bool(spec.get("stratified", False))
    kept = _select_stratified_molecules(table, n_target) if stratified else molecules[:n_target]
    subset = TREE / "commit/test.parquet"
    subset.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.filter(pc.is_in(table["molecule_id"], value_set=pa.array(kept))), subset)
    if info_out is not None:
        info_out.update(
            {
                "active": True,
                "live_queries": len(kept),
                "total_molecules": len(molecules),
                "stratified": stratified,
                "test_sha256": obs_sha,
            }
        )
    print(
        f"commit_queries: commit run answers {len(kept)} of {len(molecules)} visible molecules "
        f"(stratified={stratified}); the rest get the fallback, and the scoring rerun answers the whole test set",
        flush=True,
    )
    return subset


def harden(test: Path, out: Path) -> Path:
    """`test` in the grammar the frozen pipeline reads, written to `out` if anything had to change (else `test`
    itself, so the visible placeholder keeps its digest): each change logged with its count.
    - columns: a missing one added as nulls of the visible set's type; a list column given as scalars made a list;
    - rows dropped: no molecule id, an adduct `casmi.chem.parse_adduct` does not parse (`casmi.data.test_set`
      reads every row's charge), or no finite positive precursor m/z;
    - peaks: a null list made empty, the longer of the two lists cut to the shorter, and pairs with a null or
      non-finite value removed;
    - spectrum ids: a null one given one, a repeated one suffixed.
    Every row it keeps the pipeline reads as it would have; a spectrum it drops is one no stage could read."""
    import polars as pl

    sys.path.insert(0, str(TREE / "src"))
    try:
        from casmi.chem import parse_adduct
    finally:
        sys.path.pop(0)

    def parses(adduct: object) -> bool:
        try:
            return isinstance(adduct, str) and parse_adduct(adduct) is not None
        except Exception:  # noqa: BLE001 - any adduct the parser cannot take is one test_set cannot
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
    keep = t.select(pl.col("molecule_id").is_not_null() & pl.lit(readable)
                    & (pl.col("precursor_mz").is_finite() & (pl.col("precursor_mz") > 0)).fill_null(False))[:, 0]
    if not keep.all():
        changes["rows dropped (no molecule id, an adduct that does not parse, or no precursor)"] = int((~keep).sum())
        t = t.filter(keep)
    mz, inten = pl.col("ms2_mzs"), pl.col("ms2_normalized_intensities")
    whole = (mz.is_not_null() & inten.is_not_null() & (mz.list.len() == inten.list.len())
             & mz.list.eval(pl.element().is_finite().fill_null(False)).list.all()
             & inten.list.eval(pl.element().is_finite().fill_null(False)).list.all())
    broken = t.select(~whole)[:, 0]
    if broken.any():
        changes["peak lists made whole (null, unequal lengths, or null or non-finite values)"] = int(broken.sum())
        rows = t.with_row_index("_row").with_columns(
            mz.fill_null(pl.lit([], pl.List(pl.Float64))), inten.fill_null(pl.lit([], pl.List(pl.Float64))))
        n = pl.min_horizontal(mz.list.len(), inten.list.len())
        peaks = (rows.select("_row", mz.list.head(n), inten.list.head(n)).explode("ms2_mzs", "ms2_normalized_intensities", empty_as_null=True)
                 .filter(pl.col("ms2_mzs").is_finite() & pl.col("ms2_normalized_intensities").is_finite())
                 .group_by("_row").agg("ms2_mzs", "ms2_normalized_intensities"))
        t = (rows.drop("ms2_mzs", "ms2_normalized_intensities").join(peaks, on="_row", how="left", maintain_order="left")
             .with_columns(mz.fill_null(pl.lit([], pl.List(pl.Float64))), inten.fill_null(pl.lit([], pl.List(pl.Float64))))
             .sort("_row").drop("_row").select(t.columns))
    sid = pl.col("spectrum_id")
    if t["spectrum_id"].null_count() or t["spectrum_id"].is_duplicated().any():
        changes["spectrum ids made unique"] = int(t["spectrum_id"].null_count() + t["spectrum_id"].is_duplicated().sum())
        t = t.with_columns(sid.fill_null(pl.format("spectrum-{}", pl.int_range(pl.len()))))
        t = t.with_columns(pl.when(pl.int_range(pl.len()).over(sid) > 0)
                           .then(pl.format("{}~{}", sid, pl.int_range(pl.len()).over(sid))).otherwise(sid).alias("spectrum_id"))
    if not changes:
        stamp("test set read as given")
        return test
    out.parent.mkdir(parents=True, exist_ok=True)
    t.write_parquet(out)
    stamp(f"test set hardened ({t.height} rows kept): {json.dumps(changes)}")
    return out


def events(ledger: Path) -> list[dict]:
    """The ledger's events, a line that is not whole (its writer killed mid-line) skipped."""
    if not ledger.is_file():
        return []
    out = []
    for line in ledger.read_text().splitlines():
        with contextlib.suppress(json.JSONDecodeError):
            out.append(json.loads(line))
    return out


def note(ledger: Path, event: str, stage: str, **detail: object) -> None:
    with ledger.open("a") as f:
        f.write(json.dumps({"event": event, "stage": stage, "time": time.time(), **detail}) + "\n")


def sample_ids(sample: Path) -> list[str]:
    with sample.open(newline="") as f:
        reader = csv.reader(f)
        key = next(reader).index("molecule_id")
        return [row[key] for row in reader]


# What pandas' read_csv, the scorer's reader, takes for a missing value (`casmi.submit.PANDAS_NA`).
PANDAS_NA = {"", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A",
             "NA", "NULL", "NaN", "None", "n/a", "nan", "null"}


def answer(field: str | None) -> str | None:
    """A submission row's smiles field as the scorer takes it: 1 to MAX_RANK non-empty guesses, or None."""
    if field is None or field.strip() in PANDAS_NA:
        return None
    guesses = [g for g in field.split(";") if g.strip()]
    if not 1 <= len(guesses) <= MAX_RANK or any(g.strip() in PANDAS_NA for g in guesses):
        return None
    return ";".join(guesses)


def secure(out: Path, sample: Path, ledger: Path, marked: bool) -> dict:
    """`out` made a submission the scorer accepts: the sample's molecule ids once each, in its order, each with the
    answer `out` gave it if valid, else `FALLBACK`. With `marked`, the first stage that raised (`MARK`) takes its share
    of the answers. Returns what it did, for the log and the commit run's verdict."""
    ids = sample_ids(sample)
    given: dict[str, str | None] = {}
    if out.is_file():
        with out.open(newline="") as f:
            for row in csv.DictReader(f):
                given.setdefault(row.get("molecule_id"), answer(row.get("smiles")))
    happened = events(ledger)
    fell = [e["stage"] for e in happened if e.get("event") in ("fell_back", "raised")]
    first = fell[0] if fell else None
    rows = {m: given.get(m) or FALLBACK for m in ids}
    report = {"rows": len(ids), "answered": sum(given.get(m) is not None for m in ids), "fell_back": fell,
              "reached": [e["stage"] for e in happened if e.get("event") == "reached"]}
    if marked and first is not None and (share := MARK.get(first)):
        order = sorted(ids, key=lambda m: hashlib.sha256(m.encode()).hexdigest())
        dropped = order[:round(share * len(order))]
        rows.update(dict.fromkeys(dropped, FALLBACK))
        report["marked"] = {"stage": first, "share": share, "molecules": len(dropped)}
    tmp = out.with_name(f".{out.name}.secure")
    with tmp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["molecule_id", "smiles"])
        writer.writerows(rows.items())
    tmp.replace(out)
    return report


def inverse_catalogue_env(header: dict, overlay: Path, assets: Path) -> dict[str, str]:
    if (pin := header.get("inverse_catalogue_sha256")) is None:
        return {}
    marker = find(CATALOGUE_MANIFEST)
    raw = marker.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("inverse catalogue manifest does not match the W1 overlay pin")
    db = "data/db/structures.parquet"
    bundle = overlay if (overlay / db).is_file() else assets
    receipt = json.loads((bundle / "casmi-release.json").read_text())["files"][db]
    if json.loads(raw)["catalogue_sha256"] != receipt["sha256"]:
        raise ValueError("inverse catalogue manifest belongs to another W1 database")
    return {"CASMI_INVERSE_CATALOGUE": str(marker.parent), "CASMI_INVERSE_CATALOGUE_SHA256": pin}


def token_env(marker: Path, header: dict) -> tuple[bool, dict[str, str]]:
    """A token probe (`TOKEN_PROBE`: `{"inverse_domain": D, "omni_domain": D2, "stack": "inverse" | "full"}`, omni's
    and the stack optional): whether it runs the whole stack (`"full"`) rather than the inverse alone (the default),
    and the environment under which the served submit.py reads every test spectrum under domain D in the inverse model
    (`casmi.submit.INVERSE_DOMAIN`) and, in a full stack, under D2 in omni (`OMNI_DOMAIN`). Only S2o's submit.py reads
    the switches and has the inverse-only mode, so an overlay without S2o (`stage2_omni` in its header) refuses one."""
    spec = json.loads(marker.read_text())
    if "stage2_omni" not in header:
        raise ValueError("a token probe needs an S2o overlay, whose submit.py reads the inverse domain")
    stack = spec.get("stack", "inverse")
    if stack not in ("inverse", "full") or ("omni_domain" in spec and stack != "full"):
        raise ValueError(f"a token probe's stack is 'inverse' or 'full', and only a full one sets omni's: {spec}")
    env = {"CASMI_INVERSE_DOMAIN": spec["inverse_domain"]}
    if "omni_domain" in spec:
        env["CASMI_OMNI_DOMAIN"] = spec["omni_domain"]
    print(f"token probe ({stack} stack): {json.dumps(env)}", flush=True)
    return stack == "full", env


def unpack(archive: Path, sha256: str, out: Path) -> None:
    """A tar `archive` unpacked into `out` by GNU tar (which keeps modes: triton's ptxas stays executable) and hashed
    in the same read, so the file is read once. A digest that does not match leaves nothing unpacked."""
    out.mkdir(parents=True)
    digest = hashlib.sha256()
    with archive.open("rb") as stream, subprocess.Popen(["tar", "-x", "-C", str(out), "-f", "-"],
                                                        stdin=subprocess.PIPE) as untar:
        while chunk := stream.read(1 << 24):
            digest.update(chunk)
            untar.stdin.write(chunk)
        untar.stdin.close()
        code = untar.wait()
    if code or digest.hexdigest() != sha256:
        shutil.rmtree(out)
        raise ValueError(f"{archive}: " + (f"tar exited {code}" if code else "SHA256 mismatch"))


def copy_hashed(src: Path, dst: Path) -> str:
    """`src` copied to `dst` in one sequential read, hashed as it is read; its SHA-256. Both files' pages are dropped
    behind the copy (written out first), overlapped with the next sequential read on a single reader thread so a 23 GB
    copy holds no more than a few hundred MB of page cache without stalling gcsfuse on `fdatasync`."""
    _, sha = _copy_streamed(src, dst, compute_sha256=True, drop_cache=True)
    assert sha is not None
    return sha


# The inverse catalogue's local mirror (`start_mirror`): its spans are the database rows within MIRROR_PPM of a query's
# neutral mass (the pool's window is the frozen pipeline's 10 ppm; a hit outside them is computed, never wrong),
# read on one thread in offset order (`casmi.inverse.catalogue.mirror`: the mount serves one read at a time).
MIRROR_PPM = 20
MIRROR = r"""
import json, sys
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.chem import parse_adduct
from casmi.inverse.catalogue import mirror

source, dest, pin, test, db, ppm = sys.argv[1:]
w = float(ppm) * 1e-6


def neutral(adduct, mz):
    try:
        return parse_adduct(adduct).neutral_mass(mz) if adduct and mz is not None else None
    except Exception:  # a test row the frozen pipeline drops (`harden`) needs no span
        return None


t = pl.read_parquet(test, columns=["molecule_id", "adduct", "precursor_mz"])
t = t.with_columns(pl.Series("neutral", [neutral(a, m) for a, m in t.select("adduct", "precursor_mz").iter_rows()],
                             dtype=pl.Float64))
m = t.drop_nulls("neutral").group_by("molecule_id").agg(pl.col("neutral").median())["neutral"].to_numpy()
pf = pq.ParquetFile(db)
lo, hi, base = [], [], 0
for g in range(pf.num_row_groups):
    mono = pf.read_row_group(g, columns=["mono"]).column(0).to_numpy()
    a, b = np.searchsorted(mono, m * (1 - w)), np.searchsorted(mono, m * (1 + w), "right")
    lo.append(a[b > a] + base)
    hi.append(b[b > a] + base)
    base += len(mono)
a, b = np.concatenate(lo).astype(np.int64), np.concatenate(hi).astype(np.int64)
order = np.argsort(a, kind="stable")
a, b = a[order], b[order]
new = np.r_[True, a[1:] > np.maximum.accumulate(b)[:-1]] if len(a) else np.zeros(0, bool)
spans = np.stack([a[new], np.maximum.reduceat(b, np.flatnonzero(new))], 1) if len(a) else np.zeros((0, 2), np.int64)
tally = mirror(Path(source), Path(dest), pin, spans)
print(json.dumps({"queries": len(m), **tally}))
"""


def start_mirror(env: dict[str, str], test: Path, tree: Path) -> tuple[threading.Thread | None, dict[str, str]]:
    """Start mirroring the inverse catalogue `env` names (`inverse_catalogue_env`, a Kaggle mount) to local disk,
    only the records of the test's mass windows (`MIRROR`), holding `LANE` so gcsfuse serves one sequential stream.

    Writes an atomic readiness sentinel (`CASMI_INVERSE_CATALOGUE_WAIT`) on completion (success or failure) so
    `w1.py` can start early CPU phases (candidates, prior, seeds, edits, identities) immediately in parallel and
    only wait when `fp_cache` actually reads the mirrored catalogue.
    """
    ready: dict[str, str] = {}
    if not env:
        return None, ready
    dest = tree / "data/inverse-catalogue"
    wait_marker = tree / "data/.inverse-catalogue.ready.json"
    wait_marker.parent.mkdir(parents=True, exist_ok=True)
    wait_marker.unlink(missing_ok=True)
    ready.update(env, CASMI_INVERSE_CATALOGUE=str(dest), CASMI_INVERSE_CATALOGUE_WAIT=str(wait_marker))

    def _mark(ok: bool) -> None:
        tmp = wait_marker.with_suffix(".tmp")
        tmp.write_text(json.dumps({"ok": ok, "dest": str(dest)}) + "\n")
        tmp.replace(wait_marker)

    def copy() -> None:
        ok = False
        try:
            with LANE.held("inverse catalogue mirror"):
                ok = _copy()
        finally:
            _mark(ok)

    def _copy() -> bool:
        t0 = time.monotonic()
        done = subprocess.run([sys.executable, "-c", MIRROR, env["CASMI_INVERSE_CATALOGUE"], str(dest),
                               env["CASMI_INVERSE_CATALOGUE_SHA256"], str(test), str(tree / "data/db/structures.parquet"),
                               str(MIRROR_PPM)], cwd=tree, capture_output=True, text=True,
                              env={**os.environ, "PYTHONPATH": str(tree / "src")})
        seconds = time.monotonic() - t0
        if done.returncode:
            stamp(f"inverse catalogue mirror FAILED (exit {done.returncode}, {seconds:.0f} s): {done.stderr[-2000:]}; "
                  "the inverse features are computed")
            return False
        tally = json.loads(done.stdout.strip().splitlines()[-1])
        moved = tally["bytes"]
        stamp(f"inverse catalogue mirror LOADED: {moved / 1e9:.1f} GB in {seconds:.0f} s ({moved / max(seconds, 1e-3) / 1e6:.0f} "
              f"MB/s; {json.dumps(tally)})")
        return True

    thread = threading.Thread(target=copy, name="catalogue-mirror", daemon=True)
    thread.start()
    return thread, ready


def mount_isomers(tree: Path, marker: Path | None, after: threading.Thread | None = None) -> threading.Thread | None:
    """Start copying an attached isomers catalogue (`marker`, found on `LANE`) to `tree`'s `data/e2s/isomers`,
    holding `LANE` after `after` ends so gcsfuse streams at full sequential speed."""
    if marker is None:
        stamp("isomers catalogue: not attached; the guided seeds compute their fingerprints (as v7)")
        return None

    def copy() -> None:
        if after is not None:
            after.join()
        with LANE.held("isomers copy"):
            _copy()

    def _copy() -> None:
        staging = tree / "data/e2s/.isomers-partial"
        try:
            header = json.loads(marker.read_text())
            root = marker.parent
            receipts = json.loads((root / "casmi-release.json").read_text())["files"]
            need = sum(receipts[name]["bytes"] for name in header["files"])
            free = shutil.disk_usage(next(p for p in (tree, *tree.parents) if p.exists())).free
            if free < need + (16 << 30):
                stamp(f"isomers catalogue: NOT COPIED, {free / 2**30:.0f} GiB free for {need / 2**30:.0f} GiB; "
                      "the guided seeds compute their fingerprints (as v7)")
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
                stamp(f"isomers catalogue LOADED: {need / 1e9:.1f} GB copied in {seconds:.0f} s "
                      f"({need / max(seconds, 1e-3) / 1e6:.0f} MB/s); database {mounted[:8]} is the catalogue's, so the guided "
                      "seeds and Morgan2 cache read it")
            else:
                stamp(f"isomers catalogue IGNORED: the mounted database is {mounted[:8]}, the catalogue's "
                      f"{built[:8]}; the guided seeds compute their fingerprints (as v7)")
        except Exception as error:  # noqa: BLE001 - the catalogue only saves time; the run goes on without it
            shutil.rmtree(staging, ignore_errors=True)
            stamp(f"isomers catalogue FAILED ({type(error).__name__}: {error}); the guided seeds compute their "
                  "fingerprints (as v7)")

    thread = threading.Thread(target=copy, name="isomers", daemon=True)
    thread.start()
    return thread


def install_runtime() -> dict:
    """The torch the release serves under: the runtime dataset's (`RUNTIME`), over the image's. Returns the runtime
    report (also used by `restore_compile_caches` and `harvest_compile_caches`)."""
    manifest = find(RUNTIME)
    runtime = json.loads(manifest.read_text())
    pinned = runtime["packages"]
    if (site := runtime.get("site")) is not None:
        verify(manifest.parent, "torch runtime", streamed=frozenset({site}))
        receipt = json.loads((manifest.parent / "casmi-release.json").read_text())["files"][site]
        unpack(manifest.parent / site, receipt["sha256"], TREE / "site")
        pth = Path(sysconfig.get_paths()["purelib"]) / SITE_PTH
        pth.write_text(f"import sys; sys.path.insert(0, {str(TREE / 'site')!r})\n")
        stamp(f"torch runtime unpacked: {site} into {TREE / 'site'}, first on the path by {pth}")
    else:
        verify(manifest.parent, "torch runtime")
        wheels = [str(manifest.parent / "wheels" / name) for name in runtime["wheels"]]
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True)
        stamp(f"torch runtime installed: {len(wheels)} wheels")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    check = subprocess.run([sys.executable, "-c", RUNTIME_REPORT, json.dumps(sorted(pinned))], env=env,
                           capture_output=True, text=True)
    if check.returncode:
        raise RuntimeError(f"torch does not import as served:\n{check.stderr[-4000:]}")
    report = json.loads(check.stdout.strip().splitlines()[-1])
    print("torch runtime:", manifest.parent, json.dumps(report), flush=True)
    wrong = {n: (v, report["packages"][n]) for n, v in pinned.items() if report["packages"][n] != v}
    if report["torch"] != pinned["torch"]:
        wrong["torch (imported)"] = (pinned["torch"], f"{report['torch']} from {report['torch_file']}")
    if wrong:
        raise ValueError(f"the torch runtime's install did not take: {wrong} (pinned, installed)")
    for device in report["devices"]:
        major, minor = device["capability"]
        ptx = [int(a.removeprefix("compute_")) for a in report["arch"] if a.startswith("compute_")]
        if f"sm_{major}{minor}" not in report["arch"] and not any(p <= 10 * major + minor for p in ptx):
            raise ValueError(f"torch {report['torch']} has no kernels for {device['name']} "
                             f"(sm_{major}{minor}; built for {report['arch']})")
    return report


COMPILE_CACHE = "casmi-compile-cache.json"
COMPILE_OUT = "compile-cache"
COMPILE_CAP = 8 << 30
TREE_CACHES = "data/cache/torchinductor_*"


def compile_binding(report: dict) -> dict:
    """What a compile cache is valid under: the compilers, the interpreter, the machine and the devices."""
    return {"torch": report["torch"], "torch_git": report.get("torch_git"), "cuda": report["cuda"],
            "triton": report["packages"].get("triton"), "python": report.get("python"),
            "machine": report.get("machine"), "devices": report["devices"]}


def compile_roots(report: dict, tree: Path) -> dict[str, Path]:
    caches = report.get("caches", {})
    if "error" in caches:
        raise ValueError(f"the runtime does not say where its compilers cache ({caches['error']})")
    roots = {"inductor": Path(os.environ.get("TORCHINDUCTOR_CACHE_DIR") or caches["inductor"]),
             "triton": Path(os.environ.get("TRITON_CACHE_DIR") or caches["triton"])}
    roots |= {f"tree/{p.name}": p for p in sorted(tree.glob(TREE_CACHES))}
    unique = {}
    for name, path in roots.items():
        if path not in unique.values():
            unique[name] = path
    return {n: p for n, p in unique.items() if not any(o != p and p.is_relative_to(o) for o in unique.values())}


def harvest_compile_caches(report: dict | None, tree: Path, out: Path) -> None:
    """Tar each compile cache root into `out` (`COMPILE_OUT`) on commit runs so later runs skip cold compiles."""
    try:
        if report is None:
            raise ValueError("no runtime report")
        roots = compile_roots(report, tree)
        t0, total, written = time.monotonic(), 0, {}
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        for i, (name, root) in enumerate(roots.items()):
            if not root.is_dir():
                continue
            archive = out / f"{i}.bin"
            digest, size = hashlib.sha256(), 0
            with archive.open("wb") as sink, subprocess.Popen(
                    ["tar", "-c", "-f", "-", "--exclude=*.lock", "-C", str(root), "."], stdout=subprocess.PIPE) as tar:
                while chunk := tar.stdout.read(1 << 24):
                    size += len(chunk)
                    if total + size > COMPILE_CAP:
                        tar.kill()
                        raise ValueError(f"over {COMPILE_CAP / 2**30:.0f} GiB at {name}")
                    digest.update(chunk)
                    sink.write(chunk)
                if code := tar.wait():
                    raise ValueError(f"tar exited {code} on {name}")
            total += size
            written[name] = {"archive": archive.name, "path": str(root), "bytes": size, "sha256": digest.hexdigest()}
        (out / COMPILE_CACHE).write_text(json.dumps(
            {"binding": compile_binding(report), "roots": written,
             "kernel": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=1) + "\n")
        sizes = ", ".join(f"{n} {r['bytes'] / 1e6:.0f} MB" for n, r in written.items())
        stamp(f"compile caches harvested: {total / 1e6:.0f} MB in {time.monotonic() - t0:.0f} s into {out} ({sizes})")
    except Exception as error:  # noqa: BLE001 - the submission is written; a harvest only saves a later run time
        shutil.rmtree(out, ignore_errors=True)
        stamp(f"compile caches NOT HARVESTED ({type(error).__name__}: {error})")


def _merge_tree(source: Path, destination: Path) -> None:
    for entry in source.iterdir():
        target = destination / entry.name
        if not target.exists() and not target.is_symlink():
            entry.rename(target)
        elif entry.is_dir() and not entry.is_symlink() and target.is_dir() and not target.is_symlink():
            _merge_tree(entry, target)


def restore_compile_caches(report: dict | None, tree: Path) -> None:
    """Restore an attached `COMPILE_CACHE` dataset into this run's Inductor/Triton cache roots if runtime matches."""
    staging = None
    try:
        if (manifest := find(COMPILE_CACHE, required=False)) is None:
            stamp("compile caches: not attached; every compile is built (as v7)")
            return
        if report is None:
            raise ValueError("no runtime report")
        header = json.loads(manifest.read_text())
        binding = compile_binding(report)
        if header["binding"] != binding:
            differs = {k: (header["binding"].get(k), v) for k, v in binding.items() if header["binding"].get(k) != v}
            stamp(f"compile caches IGNORED: built under another runtime {differs}; every compile is built")
            return
        root = manifest.parent
        if (root / "casmi-release.json").is_file():
            verify(root, "compile caches", streamed=frozenset(r["archive"] for r in header["roots"].values()))
        roots = compile_roots(report, tree)
        need = sum(entry.get("expanded_bytes", entry["bytes"]) for entry in header["roots"].values())
        if (free := shutil.disk_usage(next(p for p in (tree, *tree.parents) if p.exists())).free) < need + (16 << 30):
            stamp(f"compile caches NOT RESTORED: {free / 2**30:.0f} GiB free for {need / 2**30:.1f} GiB")
            return
        t0, total, skipped = time.monotonic(), 0, []
        for name, entry in header["roots"].items():
            if name.startswith("tree/"):
                destination = tree / "data/cache" / name.removeprefix("tree/")
            elif (destination := roots.get(name)) is None:
                skipped.append(name)
                continue
            staging = destination.with_name(f".{destination.name}.restoring")
            shutil.rmtree(staging, ignore_errors=True)
            staging.parent.mkdir(parents=True, exist_ok=True)
            unpack(root / entry["archive"], entry["sha256"], staging)
            destination.mkdir(parents=True, exist_ok=True)
            _merge_tree(staging, destination)
            shutil.rmtree(staging)
            staging = None
            total += entry["bytes"]
        stamp(f"compile caches LOADED: {total / 1e6:.0f} MB in {time.monotonic() - t0:.0f} s "
              f"({', '.join(n for n in header['roots'] if n not in skipped)})")
    except Exception as error:  # noqa: BLE001 - a cache only saves time; the run compiles what it lacks
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        stamp(f"compile caches FAILED ({type(error).__name__}: {error}); what they did not restore is built")


def apply_stage_a_fast_patches(
    v10_local: Path | None,
    tree_src: Path,
    writer_src: Path,
    w1_header: dict,
    writer_dir: Path,
    *,
    catalogue_attached: bool,
) -> Path:
    """Apply SHA-256-verified `stage_a_fast/` patches staged in `casmi-v10-release` to Stage A's copied source trees.

    Upgrades `TREE/src` (catalogue mirror + Morgan2 cache hook + 2.6x molgraph.encode + 15.6x Numba tanimoto +
    2-GPU `scored_on_devices` + 2-GPU concurrent `omni_on_peer`), `TREE/src-writer` (per-query RNG seed +
    null-safe `spectra.py`), and returns the 2-GPU `w1.py` entrypoint when staged.
    """
    w1_script = writer_dir / "w1.py"
    if v10_local is None:
        return w1_script
    fast_root = v10_local / "stage_a_fast"
    if not fast_root.is_dir():
        return w1_script
    patched_overlay = 0
    overlay_src = fast_root / "overlay/src"
    if overlay_src.is_dir():
        for src_f in sorted(overlay_src.rglob("*")):
            if not src_f.is_file():
                continue
            dst_f = tree_src / src_f.relative_to(overlay_src)
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)
            patched_overlay += 1
    patched_writer = 0
    writer_patch_src = fast_root / "writer/src"
    if writer_patch_src.is_dir():
        for src_f in sorted(writer_patch_src.rglob("*")):
            if not src_f.is_file():
                continue
            dst_f = writer_src / src_f.relative_to(writer_patch_src)
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)
            patched_writer += 1
    if (patched_w1 := fast_root / "writer/w1.py").is_file():
        w1_script = patched_w1
    manifest_p = fast_root / "manifest.json"
    pinned_cat = False
    if manifest_p.is_file() and catalogue_attached and w1_header.get("inverse_catalogue_sha256") is None:
        manifest = json.loads(manifest_p.read_text())
        if pin := manifest.get("inverse_catalogue_sha256"):
            w1_header["inverse_catalogue_sha256"] = pin
            pinned_cat = True
    stamp(f"stage_a_fast applied: overlay={patched_overlay} files, writer={patched_writer} files, "
          f"w1={w1_script.name}, catalogue_pin={pinned_cat}")
    for req_rel in ("casmi/generate/morgan_rows.py", "casmi/spectral_tail.py"):
        if not (tree_src / req_rel).is_file():
            raise RuntimeError(f"stage_a_fast stale dataset mount: missing {req_rel} (overlay={patched_overlay})")
    return w1_script


def reported(value: object, key: str):
    """Every value of `key` anywhere in a nested report."""
    if isinstance(value, dict):
        for k, v in value.items():
            if k == key:
                yield v
            yield from reported(v, key)
    elif isinstance(value, list):
        for v in value:
            yield from reported(v, key)


def qualify(rerun: bool) -> None:
    """gpufast's T4 serving qualification (`t4_qualification.py` beside its manifest, its readers' trees and inputs in
    its own dataset), on the commit run only and after the submission is written. It is a diagnostic: its failure or
    overrun is logged and its receipts kept in the output, never the run's failure, and it stops (with every reader
    process it started) at a deadline that leaves `QUALIFICATION_MARGIN_S` of the limit."""
    if rerun:
        return
    try:
        if (spec := find(QUALIFICATION, required=False)) is None:
            return
        bundle = spec.parent
        verify(bundle, "T4 qualification bundle")
    except (OSError, ValueError) as error:
        stamp(f"T4 serving qualification skipped: its bundle does not verify ({error}); the submission stands")
        return
    budget = LIMIT_S - QUALIFICATION_MARGIN_S - (time.monotonic() - START)
    if budget < 600:
        stamp(f"T4 serving qualification skipped: {budget:.0f}s left before its deadline")
        return
    command = [sys.executable, str(bundle / "t4_qualification.py"), "--spec", str(spec), "--bench-src",
               str(bundle / "bench"), "--out", str(WORK / "t4-qualification"), "--trace", "--enforce"]
    print("+", *command, flush=True)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}  # each arm sets its own reader's tree
    env["TORCHINDUCTOR_COMPILE_THREADS"] = "2"  # gpufast's: compile workers within the host's memory
    try:
        process = subprocess.Popen(command, cwd=TREE, env=env, start_new_session=True)
    except OSError as error:
        stamp(f"T4 serving qualification did not start ({error}); the submission stands")
        return
    try:
        code = process.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        stamp(f"T4 serving qualification stopped at its {budget:.0f}s deadline; the submission stands")
        return
    stamp("T4 serving qualification written" if code == 0 else
          f"T4 serving qualification failed (exit {code}); the submission stands, receipts in t4-qualification")


def mount_entropy_reference(header: dict, overlay: Path, assets: Path, tree: Path) -> None:
    if (binding := header.get("entropy_reference")) is None:
        return
    reference = overlay / ENTROPY_REFERENCE
    raw = (reference / "complete.json").read_bytes()
    assets_manifest = (assets / "casmi-release.json").read_bytes()
    if (hashlib.sha256(raw).hexdigest() != binding["receipt_sha256"]
            or hashlib.sha256(assets_manifest).hexdigest() != binding["assets_sha256"]):
        raise ValueError("entropy reference does not match the W1 overlay and base pins")
    for name, receipt in json.loads(raw)["outputs"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"entropy reference payload mismatch: {name}")
        mounted = reference / path
        check_digest = path.name in {"usable.sha256", "information.json"}
        if (mounted.stat().st_size != receipt["bytes"]
                or (check_digest and hashlib.sha256(mounted.read_bytes()).hexdigest() != receipt["sha256"])):
            raise ValueError(f"entropy reference payload mismatch: {name}")
    index = tree / "data/test/work/analog_index"
    if index.is_symlink() and index.resolve() == reference.resolve():
        return
    index.parent.mkdir(parents=True, exist_ok=True)
    index.symlink_to(reference.resolve(), target_is_directory=True)


def atomic_publish(candidate: Path, out: Path, expected_sha256: str, expected_bytes: int) -> None:
    """Atomically replace `out` after verifying candidate byte length and SHA-256."""
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out.parent, prefix=".v10-sub-")
    stage = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst, candidate.open("rb") as src:
            shutil.copyfileobj(src, dst)
        with stage.open("rb") as fh:
            obs_sha = hashlib.file_digest(fh, "sha256").hexdigest()
        if stage.stat().st_size != expected_bytes or obs_sha != expected_sha256:
            raise ValueError(f"atomic_publish digest mismatch for {candidate.name}")
        stage.replace(out)
    except BaseException:
        stage.unlink(missing_ok=True)
        raise


def localize_v7_ortho_engines(
    v7_root: Path,
    *,
    include_ortho: bool = True,
    include_formula_head: bool = False,
) -> Path:
    """Copy minimal pure-physics and/or FormulaHead ±20ppm files from `casmi-package-v7` with inline SHA-256 verification."""
    t0 = time.monotonic()
    moved = 0
    v7_files_manifest = json.loads((v7_root / V7_PACKAGE).read_text()).get("files", {})
    pkg_local = TREE / "input/package-v7"
    pkg_local.mkdir(parents=True, exist_ok=True)
    needed = (V7_ORTHO_NEEDED if include_ortho else ()) + (V7_FORMULA_HEAD_NEEDED if include_formula_head else ())
    for rel in needed:
        src = v7_root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing required package-v7 asset file: {src}")
        dst = pkg_local / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        need_sha = rel in v7_files_manifest
        nbytes, obs_sha = _copy_streamed(src, dst, compute_sha256=need_sha)
        if need_sha:
            expected = v7_files_manifest[rel]
            if dst.stat().st_size != expected["bytes"] or nbytes != expected["bytes"] or obs_sha != expected["sha256"]:
                raise ValueError(f"package-v7 SHA256 mismatch after localize for {rel}")
        moved += nbytes
    stamp(f"package-v7 assets localized ({len(needed)} files): {moved / 1e6:.1f} MB in {time.monotonic() - t0:.1f}s")
    return pkg_local


def _write_ready_marker(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload) + "\n")
    tmp.replace(path)


def _copy_bundle_missing(
    src_root: Path,
    dst_root: Path,
    *,
    only_prefixes: tuple[str, ...] | None = None,
    compute_sha256: bool = False,
    digests_out: dict[str, str] | None = None,
) -> int:
    """Copy files from `src_root` into `dst_root` that are not already present, streaming sequentially."""
    moved = 0
    for f in sorted(src_root.rglob("*")):
        rel = f.relative_to(src_root)
        rel_posix = rel.as_posix()
        if only_prefixes is not None and not any(rel_posix.startswith(p) for p in only_prefixes):
            continue
        dst_f = dst_root / rel
        if f.is_dir():
            dst_f.mkdir(parents=True, exist_ok=True)
            continue
        if dst_f.is_file():
            continue
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        nbytes, sha = _copy_streamed(f, dst_f, compute_sha256=compute_sha256)
        moved += nbytes
        if sha is not None and digests_out is not None:
            digests_out[rel_posix] = sha
    return moved


def start_stage1_late_assets(
    raw_assets: Path,
    raw_overlay: Path,
    assets: Path,
    overlay: Path,
    w1_header: dict,
    tree: Path,
    *,
    after: threading.Thread | None = None,
) -> tuple[threading.Thread, dict[str, str]]:
    """Copy deferred Stage-1 assets (`assets/data/corpus/spectra_store` + `overlay/data/analog_reference`, ~5.1 GB)
    in the background on `LANE` after `after` completes, then symlink & write atomic `CASMI_CORPUS_WAIT`."""
    marker = tree / "data/.corpus.ready.json"
    marker.unlink(missing_ok=True)

    def _run() -> None:
        if after is not None:
            after.join()
        ok = False
        err_msg = ""
        try:
            with LANE.held("stage1 late assets (corpus + analog_reference)"):
                t0 = time.monotonic()
                moved = _copy_bundle_missing(
                    raw_assets, assets, only_prefixes=("data/corpus/spectra_store/",)
                )
                moved += _copy_bundle_missing(
                    raw_overlay, overlay, only_prefixes=("data/analog_reference/",)
                )
                # Atomically symlink newly localized corpus spectra_store files into TREE/data/corpus/spectra_store
                # (never unlink live files like adducts.txt while Stage A may be reading them!).
                store_local = assets / "data/corpus/spectra_store"
                if store_local.is_dir():
                    for f in sorted(store_local.rglob("*")):
                        if not f.is_file():
                            continue
                        dst = tree / f.relative_to(assets)
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        if dst.is_symlink():
                            try:
                                if dst.resolve() == f.resolve():
                                    continue
                            except OSError:
                                pass
                        tmp_link = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}")
                        tmp_link.unlink(missing_ok=True)
                        tmp_link.symlink_to(f)
                        os.replace(tmp_link, dst)
                mount_entropy_reference(w1_header, overlay, assets, tree)
                secs = time.monotonic() - t0
                stamp(
                    f"stage1 late assets LOADED (corpus + analog_reference): "
                    f"{moved / 1e9:.2f} GB in {secs:.0f} s ({moved / max(secs, 1e-3) / 1e6:.0f} MB/s)"
                )
                ok = True
        except Exception as error:  # noqa: BLE001
            err_msg = f"{type(error).__name__}: {error}"
            stamp(f"stage1 late assets FAILED: {err_msg}")
        finally:
            _write_ready_marker(marker, {"ok": ok, "error": err_msg})

    thread = threading.Thread(target=_run, name="stage1-late-assets", daemon=True)
    thread.start()
    return thread, {"CASMI_CORPUS_WAIT": str(marker)}


def start_stage_b_assets(
    raw_writer: Path,
    writer: Path,
    raw_v10: Path,
    v10_local: Path,
    v10_header: dict,
    v7_marker: Path | None,
    bundle_digests: dict[str, dict[str, str]],
    tree: Path,
    *,
    after: threading.Thread | None = None,
) -> tuple[threading.Thread, dict[str, str], dict[str, object]]:
    """Copy deferred writer weights (~653 MB), full v10-release (~5.3 GB), and minimal package-v7 assets (~230 MB)
    in the background on `LANE` with inline SHA-256 verification while Stage A runs."""
    writer_marker = tree / "data/.writer.ready.json"
    writer_marker.unlink(missing_ok=True)
    state: dict[str, object] = {"ok": False, "error": None, "pkg_v7_local": None}

    def _run() -> None:
        if after is not None:
            after.join()
        writer_ok = False
        writer_err = ""
        try:
            with LANE.held("stage-b assets (writer + v10-release + package-v7)"):
                # 1. Writer weights (needed by w1.py writer stage after Stage-2 rerank)
                t_w = time.monotonic()
                w_dig = bundle_digests.setdefault("writer", {})
                w_moved = _copy_bundle_missing(raw_writer, writer, compute_sha256=True, digests_out=w_dig)
                verify(writer, "writer release", precomputed=w_dig)
                writer_ok = True
                _write_ready_marker(writer_marker, {"ok": True, "error": ""})
                stamp(
                    f"writer weights LOADED & verified: {w_moved / 1e6:.0f} MB in {time.monotonic() - t_w:.1f}s"
                )

                # 2. Remaining v10-release bundle (checkpoints, library_open_v2, specembed, src)
                t_v = time.monotonic()
                v_dig = bundle_digests.setdefault("v10-release", {})
                v_moved = _copy_bundle_missing(raw_v10, v10_local, compute_sha256=True, digests_out=v_dig)
                verify(v10_local, "v10-release bundle", precomputed=v_dig)
                v_secs = time.monotonic() - t_v
                stamp(
                    f"v10-release background LOADED & verified: {v_moved / 1e9:.2f} GB in {v_secs:.0f} s "
                    f"({v_moved / max(v_secs, 1e-3) / 1e6:.0f} MB/s)"
                )

                # 3. Minimal package-v7 assets (FormulaHead ±20ppm / legacy ortho only if needed)
                ortho_cfg = v10_header.get("orthogonal_physics") or {}
                ortho_enabled = bool(ortho_cfg.get("enabled", False))
                ortho_needs_v7 = bool(ortho_enabled and ortho_cfg.get("uses_package_v7", True))
                fh_cfg = v10_header.get("formula_head") or {}
                fh_enabled = bool(fh_cfg.get("enabled", False))
                if (ortho_needs_v7 or fh_enabled) and v7_marker is not None:
                    state["pkg_v7_local"] = localize_v7_ortho_engines(
                        v7_marker.parent,
                        include_ortho=ortho_needs_v7,
                        include_formula_head=fh_enabled,
                    )
                state["ok"] = True
        except Exception as error:  # noqa: BLE001
            err_s = f"{type(error).__name__}: {error}"
            state["error"] = error
            if not writer_ok:
                writer_err = err_s
                _write_ready_marker(writer_marker, {"ok": False, "error": writer_err})
            stamp(f"stage-b background assets FAILED: {err_s}")

    thread = threading.Thread(target=_run, name="stage-b-assets", daemon=True)
    thread.start()
    return thread, {"CASMI_WRITER_WAIT": str(writer_marker)}, state


def _build_v10_stage_cmd(
    *,
    v10_local: Path,
    v10_header: dict,
    work: Path,
    tree_dir: Path,
    sample: Path,
    out: Path,
    v10_work: Path,
    workers: int,
    pkg_v7_local: Path | None,
    sf_w_path: Path | None,
    rerun: bool,
    commit_info: dict | None = None,
) -> list[str]:
    """Build the exact CLI invocation for `scripts/v10_release/run_v10_stage.py` (shared by live & commit-stub)."""
    ortho_cfg = v10_header.get("orthogonal_physics") or {}
    ortho_enabled = bool(ortho_cfg.get("enabled", False))
    ortho_needs_v7 = bool(ortho_enabled and ortho_cfg.get("uses_package_v7", True))
    fh_cfg = v10_header.get("formula_head") or {}
    fh_enabled = bool(fh_cfg.get("enabled", False))

    specuni_paths = [str(v10_local / rel) for rel in v10_header["specuni_relpaths"]]
    cmd = [
        sys.executable,
        "-B",
        str(v10_local / "scripts/v10_release/run_v10_stage.py"),
        "--writer-work", str(work),
        "--test-dir", str(tree_dir / "data/test"),
        "--flash-corpus-dir", str(tree_dir / "data/corpus"),
        "--library-gnps", str(v10_local / v10_header["library_gnps_relpath"]),
        "--specuni-ckpt", ",".join(specuni_paths),
        "--c1-ckpt", str(v10_local / v10_header["c1_relpath"]),
        "--sample", str(sample),
        "--fallback-csv", str(out),
        "--work", str(v10_work),
        "--workers", str(workers),
        "--top-k", str(v10_header.get("top_k", 96)),
        "--k-member", str(v10_header.get("k_member", 80)),
        "--k-written", str(v10_header.get("k_written", 8)),
        "--k-edit", str(v10_header.get("k_edit", 8)),
        "--chunk-k", str(v10_header.get("chunk_k", 32)),
        "--batch-queries", str(v10_header.get("batch_queries", 2)),
        "--max-scans", str(v10_header.get("max_scans", 16)),
        "--quarantine" if bool(v10_header.get("quarantine", False)) else "--no-quarantine",
    ]
    member_rank_col = str(v10_header.get("member_rank_col") or "release")
    if member_rank_col != "release":
        cmd.extend(["--member-rank-col", member_rank_col])
    if v10_header.get("c1_min_prob") is not None:
        cmd.extend(["--c1-min-prob", str(v10_header["c1_min_prob"])])
    if bool(v10_header.get("c1_se_inject", False)):
        cmd.extend(
            [
                "--c1-se-inject",
                "--c1-se-max-inject", str(int(v10_header.get("c1_se_max_inject", 5))),
                "--c1-se-min-cos", str(float(v10_header.get("c1_se_min_cos", 0.55))),
            ]
        )
    if v10_header.get("v11_unify_bundle_relpath"):
        cmd.extend(["--v11-unify-bundle", str(v10_local / v10_header["v11_unify_bundle_relpath"])])
        if sf_w_path is not None:
            cmd.extend(["--slot-fill-weights", str(sf_w_path)])
    if v10_header.get("specembed_relpath") and v10_header.get("specembed_index_relpath"):
        cmd.extend(
            [
                "--specembed-ckpt", str(v10_local / v10_header["specembed_relpath"]),
                "--specembed-index", str(v10_local / v10_header["specembed_index_relpath"]),
            ]
        )
    if v10_header.get("rag_delta_cap") is not None:
        cmd.extend(["--rag-delta-cap", str(v10_header["rag_delta_cap"])])
    if v10_header.get("w_s2") is not None:
        cmd.extend(["--w-s2", str(v10_header["w_s2"])])
    if ortho_enabled:
        cmd.extend(
            [
                "--ortho-w-e2e", str(ortho_cfg.get("w_e2e", 0.20)),
                "--ortho-w-tc", str(ortho_cfg.get("w_tc", 0.15)),
                "--ortho-w-tcv2", str(ortho_cfg.get("w_tcv2", 0.0)),
                "--ortho-w-fwd40", str(ortho_cfg.get("w_fwd40", 0.20)),
                "--ortho-w-fwd45", str(ortho_cfg.get("w_fwd45", 0.0)),
                "--ortho-alpha-bilat", str(ortho_cfg.get("alpha_bilat", 1.0)),
                "--ortho-e2e-tta-mode", str(ortho_cfg.get("e2e_tta_mode", "fast_v1")),
                "--ortho-e2e-max-candidates", str(ortho_cfg.get("e2e_max_candidates", 64)),
                "--consensus-mode", str(ortho_cfg.get("consensus_mode", "v10_linear")),
                "--v11-pl-weight", str(ortho_cfg.get("v11_pl_weight", 0.50)),
            ]
        )
        if ortho_needs_v7 and pkg_v7_local is not None:
            cmd.extend(["--ortho-package-v7", str(pkg_v7_local)])
        if ortho_cfg.get("e2e_relpath"):
            cmd.extend(["--ortho-e2e-ckpt", str(v10_local / ortho_cfg["e2e_relpath"])])
        if ortho_cfg.get("tcv3_relpath"):
            cmd.extend(["--ortho-tc-ckpt", str(v10_local / ortho_cfg["tcv3_relpath"])])
        if ortho_cfg.get("tc_use_rag"):
            cmd.append("--ortho-tc-use-rag")
        if ortho_cfg.get("tc_no_tta"):
            cmd.append("--ortho-tc-no-tta")
        if ortho_cfg.get("tcv2_relpath"):
            cmd.extend(["--ortho-tcv2-ckpt", str(v10_local / ortho_cfg["tcv2_relpath"])])
        if ortho_cfg.get("fwd5_relpath"):
            cmd.extend(["--ortho-fwd5-ckpt", str(v10_local / ortho_cfg["fwd5_relpath"])])
        if ortho_cfg.get("fwd5_latent_ce"):
            cmd.append("--ortho-fwd5-latent-ce")
        if ortho_cfg.get("fwd45_relpath"):
            cmd.extend(["--ortho-fwd45-ckpt", str(v10_local / ortho_cfg["fwd45_relpath"])])
        if ortho_cfg.get("v11_pl_relpath"):
            cmd.extend(["--v11-pl-config", str(v10_local / ortho_cfg["v11_pl_relpath"])])
    if fh_enabled and pkg_v7_local is not None:
        cmd.extend(
            [
                "--fh-writer-ckpt", str(pkg_v7_local / fh_cfg.get("writer_relpath", "engines/writer_v5/best_bf16.pt")),
                "--fh-index-dir", str(pkg_v7_local / fh_cfg.get("index_relpath", "formula/index")),
                "--fh-rescue-top-k", str(fh_cfg.get("rescue_top_k", 3)),
                "--fh-rescue-min-prob", str(fh_cfg.get("rescue_min_prob", 0.05)),
                "--fh-max-rescue-per-query", str(fh_cfg.get("max_rescue_per_query", 24)),
                "--fh-max-total-k", str(fh_cfg.get("max_total_k", 112)),
                "--w-fh", str(fh_cfg.get("w_fh", 0.35)),
                "--w-fh-hm", str(fh_cfg.get("w_fh_hm", 0.20)),
            ]
        )
        if not fh_cfg.get("enable_db_rescue", True):
            cmd.append("--fh-disable-db-rescue")
        else:
            db_struct_p = tree_dir / "data/db/structures.parquet"
            if db_struct_p.is_file():
                cmd.extend(["--fh-db-structures", str(db_struct_p)])
            inv_ckpt_p = tree_dir / "data/models/inverse.pt"
            if inv_ckpt_p.is_file():
                cmd.extend(["--fh-inverse-ckpt", str(inv_ckpt_p)])
    sg_cfg = v10_header.get("specgen_v4") or {}
    if bool(sg_cfg.get("enabled", False)):
        if not fh_enabled:
            raise ValueError("Incomplete casmi-v10-release.json: specgen_v4.enabled=True requires formula_head.enabled=True")
        sg_ckpt_rel = sg_cfg.get("ckpt_relpath")
        sg_donor_rel = sg_cfg.get("donor_store_relpath")
        sg_se_rel = sg_cfg.get("specembed_relpath") or v10_header.get("specembed_relpath")
        sg_se_sha = sg_cfg.get("specembed_ckpt_sha256")
        missing_sg = [
            nm
            for nm, val in (
                ("ckpt_relpath", sg_ckpt_rel),
                ("donor_store_relpath", sg_donor_rel),
                ("specembed_relpath", sg_se_rel),
                ("specembed_ckpt_sha256", sg_se_sha),
            )
            if not (isinstance(val, str) and val.strip())
        ]
        if missing_sg or len(str(sg_se_sha).strip()) != 64:
            raise ValueError(
                f"Incomplete specgen_v4 header in casmi-v10-release.json "
                f"(missing/invalid required field(s): {missing_sg or ['specembed_ckpt_sha256']})"
            )
        cmd.extend(
            [
                "--specgen-v4-ckpt", str(v10_local / str(sg_ckpt_rel)),
                "--specgen-v4-donor-store", str(v10_local / str(sg_donor_rel)),
                "--specgen-v4-specembed-ckpt", str(v10_local / str(sg_se_rel)),
                "--specgen-v4-c3-gate-frac", str(sg_cfg.get("c3_gate_frac", 0.25)),
                "--specgen-v4-k-written", str(sg_cfg.get("k_written_with_db", 16)),
                "--specgen-v4-k-written-empty-db", str(sg_cfg.get("k_written_empty_db", 48)),
                "--specgen-v4-split-mode", str(sg_cfg.get("split_mode", "iso")),
            ]
        )
        if sg_cfg.get("trunk_relpath"):
            cmd.extend(["--specgen-v4-trunk-ckpt", str(v10_local / sg_cfg["trunk_relpath"])])
        if not sg_cfg.get("drop_legacy_written_ungated", True):
            cmd.append("--specgen-v4-keep-legacy-ungated")
    ir_cfg = v10_header.get("isorefine_v2") or {}
    if bool(ir_cfg.get("enabled", False)):
        if not fh_enabled:
            raise ValueError("Incomplete casmi-v10-release.json: isorefine_v2.enabled=True requires formula_head.enabled=True")
        ir_ckpt_rel = ir_cfg.get("ckpt_relpath")
        ir_sha = ir_cfg.get("ckpt_sha256")
        if not (isinstance(ir_ckpt_rel, str) and ir_ckpt_rel.strip()) or not _is_hex64(ir_sha):
            raise ValueError("Incomplete isorefine_v2 header in casmi-v10-release.json (missing ckpt_relpath or ckpt_sha256)")
        cmd.extend(
            [
                "--isorefine-v2-ckpt", str(v10_local / str(ir_ckpt_rel)),
                "--isorefine-v2-c3-gate-frac", str(ir_cfg.get("c3_gate_frac", 0.25)),
                "--isorefine-v2-k-written", str(int(ir_cfg.get("k_written", 32))),
                "--isorefine-v2-split-mode", str(ir_cfg.get("split_mode", "iso")),
            ]
        )
        if ir_cfg.get("trunk_relpath"):
            cmd.extend(["--isorefine-v2-trunk-ckpt", str(v10_local / str(ir_cfg["trunk_relpath"]))])
    mn_cfg = v10_header.get("modular_np_v2") or {}
    if bool(mn_cfg.get("enabled", False)):
        if not fh_enabled:
            raise ValueError("Incomplete casmi-v10-release.json: modular_np_v2.enabled=True requires formula_head.enabled=True")
        mn_ckpt_rel = mn_cfg.get("retriever_ckpt_relpath")
        mn_bank_rel = mn_cfg.get("donor_bank_relpath")
        mn_sha = mn_cfg.get("retriever_ckpt_sha256")
        if (
            not (isinstance(mn_ckpt_rel, str) and mn_ckpt_rel.strip())
            or not (isinstance(mn_bank_rel, str) and mn_bank_rel.strip())
            or not _is_hex64(mn_sha)
        ):
            raise ValueError(
                "Incomplete modular_np_v2 header in casmi-v10-release.json "
                "(missing retriever_ckpt_relpath, donor_bank_relpath, or retriever_ckpt_sha256)"
            )
        cmd.extend(
            [
                "--modular-np-retriever-ckpt", str(v10_local / str(mn_ckpt_rel)),
                "--modular-np-donor-bank", str(v10_local / str(mn_bank_rel)),
                "--modular-np-k-written", str(int(mn_cfg.get("k_written", 16))),
            ]
        )
        db_struct_p_mn = tree_dir / "data/db/structures.parquet"
        if db_struct_p_mn.is_file():
            cmd.extend(["--modular-np-db-structures", str(db_struct_p_mn)])
    iso_cfg = v10_header.get("isodiff_v2") or {}
    if bool(iso_cfg.get("enabled", False)):
        iso_rel = iso_cfg.get("ckpt_relpath")
        if not (isinstance(iso_rel, str) and iso_rel.strip()):
            raise ValueError("Incomplete casmi-v10-release.json: isodiff_v2.enabled=True requires ckpt_relpath")
        if not ortho_cfg.get("fwd5_relpath"):
            raise ValueError("Incomplete casmi-v10-release.json: isodiff_v2.enabled=True requires orthogonal_physics.fwd5_relpath")
        cmd.extend(
            [
                "--isodiff-v2-ckpt", str(v10_local / str(iso_rel)),
                "--isodiff-v2-top-k", str(int(iso_cfg.get("top_k", 8))),
            ]
        )
    if commit_info and commit_info.get("active") and not rerun:
        cmd.extend(["--commit-subset-queries", str(int(commit_info["live_queries"]))])
    return cmd


def _is_pure_literal_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_pure_literal_expr(node.operand)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_pure_literal_expr(elt) for elt in node.elts)
    return False


def _build_staged_stage_parser(stage_source: str) -> argparse.ArgumentParser:
    """Build the staged `run_v10_stage.py` `argparse.ArgumentParser` with zero GPU / third-party imports."""
    tree = ast.parse(stage_source, filename="run_v10_stage.py")
    doc = ast.get_docstring(tree) or ""
    const_stmts: list[ast.stmt] = []
    build_parser_def: ast.FunctionDef | None = None
    main_def: ast.FunctionDef | None = None
    for stmt in tree.body:
        if (isinstance(stmt, ast.Assign) and _is_pure_literal_expr(stmt.value)) or (
            isinstance(stmt, ast.AnnAssign) and stmt.value is not None and _is_pure_literal_expr(stmt.value)
        ):
            const_stmts.append(stmt)
        elif isinstance(stmt, ast.FunctionDef):
            if stmt.name == "build_parser":
                build_parser_def = stmt
            elif stmt.name == "main":
                main_def = stmt

    ns: dict[str, object] = {
        "__doc__": doc,
        "argparse": argparse,
        "Path": Path,
        "V10NativeConfig": type("V10NativeConfig", (), {"c1_min_prob": 0.80}),
    }
    if build_parser_def is not None:
        mod = ast.Module(body=[*const_stmts, build_parser_def], type_ignores=[])
        ast.fix_missing_locations(mod)
        exec(compile(mod, "run_v10_stage.py", "exec"), ns)  # noqa: S102 - isolated stdlib-only AST slice
        parser = ns["build_parser"]()  # type: ignore[operator]
        if not isinstance(parser, argparse.ArgumentParser):
            raise ValueError("commit_stub preflight: staged run_v10_stage.py build_parser() did not return ArgumentParser")
        return parser

    # Backward compatibility for older staged `run_v10_stage.py` that constructs ArgumentParser inside `main()`.
    if main_def is not None:
        parser_var: str | None = None
        parser_stmts: list[ast.stmt] = []
        for stmt in main_def.body:
            if (
                parser_var is None
                and isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and stmt.value.func.attr == "ArgumentParser"
            ):
                parser_var = stmt.targets[0].id
                parser_stmts.append(stmt)
            elif (
                parser_var is not None
                and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and isinstance(stmt.value.func.value, ast.Name)
                and stmt.value.func.value.id == parser_var
                and stmt.value.func.attr == "add_argument"
            ):
                parser_stmts.append(stmt)
        if parser_var is not None and parser_stmts:
            mod = ast.Module(body=[*const_stmts, *parser_stmts], type_ignores=[])
            ast.fix_missing_locations(mod)
            exec(compile(mod, "run_v10_stage.py", "exec"), ns)  # noqa: S102 - isolated stdlib-only AST slice
            parser = ns[parser_var]
            if isinstance(parser, argparse.ArgumentParser):
                return parser

    raise ValueError(
        "commit_stub preflight: staged run_v10_stage.py defines neither build_parser() nor argparse.ArgumentParser"
    )


def _resolve_slot_fill_weights_path(
    v10_header: dict,
    v10_root: Path,
    *,
    writer_root: Path | None = None,
    tree_dir: Path | None = None,
) -> Path | None:
    """Resolve required `slot_fill.json` when `v11_unify_bundle_relpath` is enabled (shared by live & commit_stub)."""
    if not v10_header.get("v11_unify_bundle_relpath"):
        return None
    sf_candidates: list[Path] = []
    if v10_header.get("slot_fill_weights_relpath"):
        sf_candidates.append(v10_root / str(v10_header["slot_fill_weights_relpath"]))
    if writer_root is not None:
        sf_candidates.append(writer_root / "slot_fill.json")
    if tree_dir is not None:
        sf_candidates.extend([tree_dir / "input/writer/slot_fill.json", tree_dir / "writer/slot_fill.json"])
    sf_w_path = next((p for p in sf_candidates if p.is_file()), None)
    if sf_w_path is None:
        raise FileNotFoundError(
            f"v11-Unify requires slot_fill.json; checked {[str(p) for p in sf_candidates]}"
        )
    return sf_w_path


def _verify_stage_cli_compat(cmd: list[str], stage_source: str) -> list[str]:
    """Validate full launcher argv (flags, choices, types, required args) against staged `run_v10_stage.py` argparse."""
    parser = _build_staged_stage_parser(stage_source)
    script_idx = next(
        (i for i, tok in enumerate(cmd) if isinstance(tok, str) and tok.endswith("run_v10_stage.py")),
        -1,
    )
    argv = [str(tok) for tok in (cmd[script_idx + 1 :] if script_idx >= 0 else cmd)]

    def _raise_cli_error(message: str) -> None:
        if "unrecognized arguments" in message:
            raise ValueError(
                "commit_stub preflight: launcher passes unsupported CLI flag(s) to staged run_v10_stage.py "
                f"(would crash and silently fall back to fsi-fix on scoring rerun!): {message}"
            )
        raise ValueError(
            "commit_stub preflight: staged run_v10_stage.py argparse rejected launcher CLI argv "
            f"(would crash and silently fall back to fsi-fix on scoring rerun!): {message}"
        )

    parser.error = _raise_cli_error  # type: ignore[method-assign]
    try:
        parser.parse_args(argv)
    except SystemExit as exc:
        raise ValueError(
            "commit_stub preflight: staged run_v10_stage.py argparse exited unexpectedly during parse-only check "
            f"(code={exc.code!r})"
        ) from exc
    return sorted({tok for tok in argv if tok.startswith("--")})


def run_v10_release_stage(
    *,
    work: Path,
    sample: Path,
    out: Path,
    workers: int,
    ledger: Path,
    rerun: bool,
    v10_local: Path | None = None,
    writer: Path | None = None,
    pkg_v7_local: Path | None = None,
    catalogue_env: dict[str, str] | None = None,
    commit_info: dict | None = None,
    stage_b_bg: threading.Thread | None = None,
    stage_b_state: dict[str, object] | None = None,
) -> None:
    """Run Stage B (`v10-Native` / `v11-Unify` / `v12` 2xT4 sharded scoring stage)."""
    earlier_fallbacks = [e["stage"] for e in events(ledger) if e.get("event") in ("fell_back", "raised")]
    if earlier_fallbacks:
        stamp(f"v10-release skipped because earlier stage fell back: {earlier_fallbacks}")
        return
    try:
        if stage_b_bg is not None:
            if stage_b_bg.is_alive():
                stamp("v10-release: waiting for background stage-b asset localization...")
            stage_b_bg.join()
            if stage_b_state is not None:
                if stage_b_state.get("error") is not None:
                    raise RuntimeError(f"Background stage-b localization failed: {stage_b_state['error']}") from stage_b_state["error"]
                if pkg_v7_local is None and stage_b_state.get("pkg_v7_local") is not None:
                    pkg_v7_local = stage_b_state["pkg_v7_local"]  # type: ignore[assignment]

        if v10_local is None:
            with LANE.held("v10-release localize"):
                v10_marker = find(V10_RELEASE)
                assert v10_marker is not None
                v10_root = v10_marker.parent
                local_map = localize({"v10-release": v10_root})
                v10_local = local_map["v10-release"]
                verify(v10_local, "v10-release bundle")

        # Fail-fast mount guard: ensure v10-release assets are localized off gcsfuse
        stray_v10 = unlocalized(v10_local, [str(v10_local)])
        if stray_v10:
            raise RuntimeError(f"Fail-fast mount guard tripped for v10-release: {stray_v10[:3]}")

        v10_header = json.loads((v10_local / V10_RELEASE).read_text())
        ortho_cfg = v10_header.get("orthogonal_physics") or {}
        ortho_enabled = bool(ortho_cfg.get("enabled", False))
        ortho_needs_v7 = bool(ortho_enabled and ortho_cfg.get("uses_package_v7", True))
        fh_cfg = v10_header.get("formula_head") or {}
        fh_enabled = bool(fh_cfg.get("enabled", False))
        if (ortho_needs_v7 or fh_enabled) and pkg_v7_local is None:
            with LANE.held("package-v7 ortho/fh localize"):
                v7_marker = find(V7_PACKAGE)
                assert v7_marker is not None
                pkg_v7_local = localize_v7_ortho_engines(
                    v7_marker.parent,
                    include_ortho=ortho_needs_v7,
                    include_formula_head=fh_enabled,
                )
        if pkg_v7_local is not None:
            stray_v7 = unlocalized(pkg_v7_local, [str(pkg_v7_local)])
            if stray_v7:
                raise RuntimeError(f"Fail-fast mount guard tripped for package-v7: {stray_v7[:3]}")

        stamp(
            "v10-release bundle verified: "
            + json.dumps(
                {
                    k: v10_header[k]
                    for k in (
                        "arm_name",
                        "rag_mode",
                        "git_head",
                        "specuni_relpaths",
                        "c1_relpath",
                        "c1_min_prob",
                        "specembed_relpath",
                        "top_k",
                        "w_s2",
                        "orthogonal_physics",
                        "formula_head",
                        "specgen_v4",
                        "isorefine_v2",
                        "modular_np_v2",
                        "isodiff_v2",
                    )
                    if k in v10_header
                }
            )
        )

        v10_work = TREE / "v10"
        v10_numba_dir = v10_work / "numba"
        v10_numba_dir.mkdir(parents=True, exist_ok=True)
        v10_src = v10_local / "src"
        budget_s = LIMIT_S - 20 * 60 - (time.monotonic() - START)
        if budget_s < 600:
            raise TimeoutError(f"Insufficient time budget ({budget_s:.0f}s left) for v10-release stage; keeping fsi-fix")

        sf_w_path = _resolve_slot_fill_weights_path(
            v10_header,
            v10_local,
            writer_root=writer,
            tree_dir=TREE,
        )
        cmd = _build_v10_stage_cmd(
            v10_local=v10_local,
            v10_header=v10_header,
            work=work,
            tree_dir=TREE,
            sample=sample,
            out=out,
            v10_work=v10_work,
            workers=workers,
            pkg_v7_local=pkg_v7_local,
            sf_w_path=sf_w_path,
            rerun=rerun,
            commit_info=commit_info,
        )

        env = {
            **os.environ,
            **(catalogue_env or {}),
            "CASMI_ISOMERS_DIR": str(TREE / "data/e2s/isomers"),
            "CASMI_SRC": str(v10_src),
            "PYTHONPATH": str(v10_src),
            "CASMI_CACHE_ROOT": str(TREE / "data/cache"),
            "NUMBA_CACHE_DIR": str(v10_numba_dir),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "CASMI_RECOMPILE_FAIL": "0",
            "TORCHINDUCTOR_COMPILE_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        v10_compile_cache = v10_local / COMPILE_OUT
        if (
            v10_compile_cache.is_dir()
            and not (v10_compile_cache / COMPILE_CACHE).is_file()
            and not env.get("TORCHINDUCTOR_CACHE_DIR")
        ):
            env["TORCHINDUCTOR_CACHE_DIR"] = str(v10_compile_cache)
        print("+", *cmd, flush=True)
        stamp(f"v10-release deadline budget: {budget_s:.0f}s")
        proc = subprocess.Popen(cmd, cwd=TREE, env=env, start_new_session=True)
        try:
            rc = proc.wait(timeout=budget_s)
        except subprocess.TimeoutExpired as exc:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise TimeoutError(f"v10-release exceeded {budget_s:.0f}s safety budget; killed cleanly to keep fsi-fix") from exc
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)

        stage_rec_p = v10_work / "v10_stage_receipt.json"
        stage_rec = json.loads(stage_rec_p.read_text())
        sub_info = stage_rec["submission"]
        atomic_publish(v10_work / "out/submission.csv", out, sub_info["sha256"], int(sub_info["bytes"]))
        note(
            ledger,
            "reached",
            "v10_release",
            wall_s=stage_rec.get("wall_s"),
            devices=stage_rec.get("devices"),
            arm_name=v10_header.get("arm_name"),
        )
        if not rerun:
            shutil.copy2(stage_rec_p, WORK / "v10_stage_receipt.json")
        stamp(f"v10-release published: wall={stage_rec.get('wall_s')}s sub={json.dumps(sub_info)}")
    except Exception as error:  # noqa: BLE001 - preserve proven fsi-fix fallback on rerun; fail commit run via ledger
        traceback.print_exc()
        note(ledger, "fell_back", "v10_release", error=f"{type(error).__name__}: {str(error)[:2000]}")
        stamp(f"FALLBACK: v10-release raised ({type(error).__name__}: {error}); proven fsi-fix submission retained")


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value.lower())


def _parse_rerun_flag() -> bool:
    """Strictly parse `KAGGLE_IS_COMPETITION_RERUN`: `'1'`/`'true'`/`'yes'` (case-insensitive) -> True,
    unset/empty -> False, ambiguous (`'0'`, `'false'`, etc.) -> raise."""
    raw = os.environ.get(RERUN)
    if raw is None or raw == "":
        return False
    low = raw.strip().lower()
    if low in {"1", "true", "yes"}:
        return True
    raise ValueError(
        f"commit_stub: ambiguous {RERUN}={raw!r} (expected unset/empty for commit or '1'/'true' for scoring rerun); "
        "failing fast to protect weekly GPU quota"
    )


@contextlib.contextmanager
def _stub_deadline(seconds: int = COMMIT_STUB_DEADLINE_S):
    """Enforce a hard SIGALRM wall-clock bound (default 60s) on stub discovery & preflight."""
    use_alarm = (
        seconds > 0
        and hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    if not use_alarm:
        yield
        return

    def _on_timeout(_signum, _frame):
        raise TimeoutError(f"commit_stub exceeded hard {seconds}s quota-protection deadline")

    prev_handler = signal.signal(signal.SIGALRM, _on_timeout)
    prev_alarm = signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)
        if prev_alarm > 0:
            signal.alarm(prev_alarm)


def check_commit_stub_locks(
    v10_header: dict | None,
    raw_test: Path,
    raw_sample: Path,
    *,
    check: Path | None,
    probe: object,
    token: Path | None,
    stub_required: bool = False,
) -> tuple[bool, dict[str, str]]:
    """Evaluate all safety locks for Kaggle Commit Stub mode with FAIL-CLOSED quota protection.

    - Scoring rerun (`KAGGLE_IS_COMPETITION_RERUN == '1'`): ALWAYS returns `(False, {})` so the 100% full
      unbilled scoring pipeline runs untouched.
    - Non-rerun billed commit (`KAGGLE_IS_COMPETITION_RERUN` unset/empty) with `commit_stub` enabled or
      `stub_required=True`: NEVER falls through into the 2-hour full pipeline! Any malformed header,
      non-canonical pin, missing input, size mismatch, SHA-256 mismatch, or check/probe/token conflict
      raises immediately in <2s so zero weekly GPU quota is ever accidentally burned.
    - Ambiguous `KAGGLE_IS_COMPETITION_RERUN` values (e.g. `'0'`, `'false'`): raises immediately.
    """
    spec = (v10_header or {}).get("commit_stub")
    explicitly_disabled = spec is None or (isinstance(spec, dict) and spec.get("enabled") is False)
    if explicitly_disabled and not stub_required:
        return False, {}

    if _parse_rerun_flag():
        stamp(f"commit_stub: scoring rerun ({RERUN}={os.environ.get(RERUN)!r}) — running full pipeline")
        return False, {}

    # From this point on, we are GUARANTEED in a billed non-rerun commit with stub intent!
    # Every mismatch MUST fail fast rather than silently falling through to localize() and burning GPU quota.
    if v10_header is None:
        raise FileNotFoundError(
            "commit_stub FAIL-FAST (quota guard): v10-release header is missing on a stub-intended commit"
        )
    if not isinstance(spec, dict) or spec.get("enabled") is not True:
        raise ValueError(
            f"commit_stub FAIL-FAST (quota guard): malformed or disabled commit_stub header {spec!r} on billed commit"
        )
    exp_test_sha = str(spec.get("test_sha256", "")).lower()
    exp_sample_sha = str(spec.get("sample_sha256", "")).lower()
    if (
        not _is_hex64(exp_test_sha)
        or not _is_hex64(exp_sample_sha)
        or exp_test_sha != VISIBLE_TEST_SHA256
        or exp_sample_sha != VISIBLE_SAMPLE_SHA256
    ):
        raise ValueError(
            "commit_stub FAIL-FAST (quota guard): commit_stub hashes do not match canonical visible pins "
            f"(got test={exp_test_sha[:12]}, sample={exp_sample_sha[:12]}; "
            f"expected test={VISIBLE_TEST_SHA256[:12]}, sample={VISIBLE_SAMPLE_SHA256[:12]})"
        )
    if check is not None or probe is not None or token is not None:
        raise ValueError(
            "commit_stub FAIL-FAST (quota guard): cannot combine commit_stub with check/probe/token mode on billed commit"
        )
    if not raw_test.is_file() or not raw_sample.is_file():
        raise FileNotFoundError(
            f"commit_stub FAIL-FAST (quota guard): raw test/sample missing "
            f"(test={raw_test.is_file()}, sample={raw_sample.is_file()})"
        )

    # Size-check BEFORE hashing so an unexpectedly huge file never stalls I/O under the 60s budget
    obs_test_sz = raw_test.stat().st_size
    obs_sample_sz = raw_sample.stat().st_size
    if obs_test_sz != VISIBLE_TEST_BYTES or obs_sample_sz != VISIBLE_SAMPLE_BYTES:
        raise ValueError(
            "commit_stub FAIL-FAST (quota guard): test/sample byte size differs from pinned visible placeholder "
            f"(test={obs_test_sz} vs {VISIBLE_TEST_BYTES}, sample={obs_sample_sz} vs {VISIBLE_SAMPLE_BYTES}); "
            "refusing to burn commit GPU quota on full run"
        )

    with raw_test.open("rb") as fh:
        obs_test_sha = hashlib.file_digest(fh, "sha256").hexdigest()
    with raw_sample.open("rb") as fh:
        obs_sample_sha = hashlib.file_digest(fh, "sha256").hexdigest()
    if obs_test_sha != exp_test_sha or obs_sample_sha != exp_sample_sha:
        raise ValueError(
            "commit_stub FAIL-FAST (quota guard): test/sample SHA-256 differs from pinned visible placeholder "
            f"(test={obs_test_sha[:12]} vs {exp_test_sha[:12]}, "
            f"sample={obs_sample_sha[:12]} vs {exp_sample_sha[:12]}); "
            "refusing to burn commit GPU quota on full run"
        )
    stamp(
        "commit_stub: ACTIVATED (all locks passed: billed non-rerun commit, normal mode, "
        f"test={obs_test_sha[:12]} ({obs_test_sz}B) & sample={obs_sample_sha[:12]} ({obs_sample_sz}B) "
        "match canonical visible placeholder) — running <60s preflight & skipping 14 GB localize/inference"
    )
    return True, {"test_sha256": obs_test_sha, "sample_sha256": obs_sample_sha}


def _should_stub_hash_file(rel: str, obs_sz: int, max_hash_bytes: int) -> bool:
    """Hash only high-leverage control/entrypoint files during <60s commit-stub preflight.

    Cold Kaggle gcsfuse takes ~80-100ms per open()+read() RPC, so hashing all ~655 small `.py` files
    burned 47-61s and tripped SIGALRM(60) on kernel v6. Full scoring reruns still SHA-256 verify 100%
    of manifest files during `localize()`, while commit-stub verifies exact membership + byte size for
    all files and full SHA-256 for control headers, bundle configs, and entrypoints (~5 RPCs, <1s).
    """
    if obs_sz > max_hash_bytes:
        return False
    return (
        rel in {"casmi-v10-release.json", "casmi-writer.json", "w1.py", "scripts/v10_release/run_v10_stage.py"}
        or rel.startswith("configs/")
    )


def _stat_verify_manifest(root: Path, what: str, *, max_hash_bytes: int = STUB_SMALL_HASH_MAX_BYTES) -> int:
    """Verify exact manifest membership, byte sizes, SHA-256 metadata, and control-file digests."""
    manifest_p = root / "casmi-release.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"commit_stub preflight: {what} missing casmi-release.json under {root}")
    data = json.loads(manifest_p.read_text())
    files = data.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"commit_stub preflight: {what} casmi-release.json has missing or empty 'files' mapping")

    actual = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file()
    } - {"casmi-release.json", "dataset-metadata.json"}
    expected_keys = set(files.keys())
    missing = sorted(expected_keys - actual)
    unexpected = sorted(actual - expected_keys)
    size_bad: list[str] = []
    sha_bad: list[str] = []
    for rel, entry in files.items():
        rel_p = Path(rel)
        if rel_p.is_absolute() or ".." in rel_p.parts:
            raise ValueError(f"commit_stub preflight: {what} contains unsafe manifest path {rel!r}")
        if rel in missing:
            continue
        fp = root / rel_p
        if not isinstance(entry, dict) or "bytes" not in entry or not _is_hex64(entry.get("sha256")):
            size_bad.append(f"{rel} (missing bytes/sha256 metadata)")
            continue
        obs_sz = fp.stat().st_size
        exp_sz = int(entry["bytes"])
        if obs_sz != exp_sz:
            size_bad.append(f"{rel} (got {obs_sz}, expected {exp_sz})")
            continue
        if _should_stub_hash_file(rel, obs_sz, max_hash_bytes):
            with fp.open("rb") as fh:
                obs_sha = hashlib.file_digest(fh, "sha256").hexdigest()
            if obs_sha != str(entry["sha256"]).lower():
                sha_bad.append(f"{rel} (got {obs_sha[:12]}, expected {str(entry['sha256'])[:12]})")
    if missing or unexpected or size_bad or sha_bad:
        raise ValueError(
            f"commit_stub preflight: {what} manifest verification failed "
            f"(missing={missing[:5]}, unexpected={unexpected[:5]}, size_mismatch={size_bad[:5]}, sha_mismatch={sha_bad[:5]})"
        )
    return len(files)


def _probe_cuda_preflight(timeout_s: float = 10.0) -> dict:
    """Fast timed `nvidia-smi` GPU probe (avoids slow `import torch` / CUDA context creation under 60s bound)."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError:
        return {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": [], "error": "nvidia-smi not found"}
    except subprocess.TimeoutExpired:
        return {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": [], "error": f"timeout>{timeout_s}s"}
    if proc.returncode != 0:
        return {
            "probe": "nvidia-smi",
            "available": False,
            "device_count": 0,
            "devices": [],
            "error": (proc.stderr or proc.stdout).strip()[:200],
        }
    devices: list[dict[str, object]] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
            mem_mib = float(parts[2])
        except ValueError:
            continue
        devices.append({"index": idx, "name": parts[1], "vram_gib": round(mem_mib / 1024.0, 2)})
    return {
        "probe": "nvidia-smi",
        "available": len(devices) > 0,
        "device_count": len(devices),
        "devices": devices,
    }


def _read_csv_header_and_ids(csv_path: Path) -> tuple[list[str], list[str]]:
    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        hdr = next(reader, None)
        if hdr is None:
            raise ValueError(f"commit_stub preflight: empty CSV file {csv_path}")
        ids = [row[0] for row in reader if row]
    return hdr, ids


def run_commit_stub_preflight(
    *,
    raw_test: Path,
    raw_sample: Path,
    raw_assets: Path,
    raw_overlay: Path,
    raw_writer: Path,
    raw_v10: Path | None,
    v10_header: dict | None,
    v7_marker: Path | None,
    runtime_marker: Path | None = None,
    catalogue_attached: bool,
    isomers_marker: Path | None = None,
    check: Path | None = None,
    probe: object = None,
    token: Path | None = None,
    out_dir: Path | None = None,
    stub_required: bool = False,
) -> dict | None:
    """Run the fast <60s Kaggle Commit Stub + Preflight Suite when stub locks hold.

    Returns the written receipt dict when stub mode executed cleanly (caller must `return` immediately without
    calling `localize()`, `pip install`, or inference), or `None` ONLY when stub is disabled or we are in a
    verified `KAGGLE_IS_COMPETITION_RERUN=1` scoring rerun. Any mismatch or preflight defect on a billed commit
    raises loudly in seconds so zero weekly GPU quota is ever accidentally burned.
    """
    ok, digests = check_commit_stub_locks(
        v10_header,
        raw_test,
        raw_sample,
        check=check,
        probe=probe,
        token=token,
        stub_required=stub_required,
    )
    if not ok:
        return None

    t0 = time.monotonic()
    if raw_v10 is None or v10_header is None:
        raise FileNotFoundError("commit_stub preflight: v10-release bundle or header is missing")

    # 1. Verify all required attached input bundles + source trees + wheels + runtime bundle
    bundles_checked: dict[str, bool] = {}
    for name, root, marker_name in (
        ("assets", raw_assets, "casmi-assets.json"),
        ("overlay", raw_overlay, "casmi-overlay.json"),
        ("writer", raw_writer, "casmi-writer.json"),
        ("v10-release", raw_v10, V10_RELEASE),
    ):
        if not root.is_dir() or not (root / marker_name).is_file():
            raise FileNotFoundError(
                f"commit_stub preflight: required attached bundle {name!r} missing {marker_name} under {root}"
            )
        bundles_checked[name] = True

    for src_name, src_dir in (
        ("overlay/src", raw_overlay / "src"),
        ("writer/src", raw_writer / "src"),
        ("v10-release/src", raw_v10 / "src"),
    ):
        if not src_dir.is_dir():
            raise FileNotFoundError(f"commit_stub preflight: missing required source tree {src_name} at {src_dir}")
    if not any((raw_assets / "wheels").glob("*.whl")):
        raise FileNotFoundError(f"commit_stub preflight: missing offline wheels under {raw_assets / 'wheels'}")

    # Verify required torch runtime bundle (used unconditionally by install_runtime() on rerun!)
    if runtime_marker is None or not runtime_marker.is_file():
        raise FileNotFoundError(
            f"commit_stub preflight: required torch runtime bundle ({RUNTIME}) is not attached"
        )
    rt_root = runtime_marker.parent
    rt_manifest = json.loads(runtime_marker.read_text())
    runtime_manifest_files = _stat_verify_manifest(rt_root, "torch runtime")
    if (site_rel := rt_manifest.get("site")) is not None:
        if not (rt_root / site_rel).is_file():
            raise FileNotFoundError(f"commit_stub preflight: torch runtime missing site archive {site_rel}")
    else:
        for whl in rt_manifest.get("wheels", ()):
            if not (rt_root / "wheels" / whl).is_file():
                raise FileNotFoundError(f"commit_stub preflight: torch runtime missing wheel {whl}")
    bundles_checked["runtime"] = True

    # Verify W1 overlay catalogue pin if configured (matches inverse_catalogue_env on rerun!)
    w1_header = json.loads((raw_overlay / "casmi-overlay.json").read_text())
    if w1_header.get("inverse_catalogue_sha256") is not None:
        inverse_catalogue_env(w1_header, raw_overlay, raw_assets)
        bundles_checked["catalogue_pin_verified"] = True
    else:
        bundles_checked["catalogue_pin_verified"] = False

    ortho_cfg = v10_header.get("orthogonal_physics") or {}
    ortho_enabled = bool(isinstance(ortho_cfg, dict) and ortho_cfg.get("enabled", False))
    ortho_needs_v7 = bool(ortho_enabled and ortho_cfg.get("uses_package_v7", True))
    fh_cfg = v10_header.get("formula_head") or {}
    fh_enabled = bool(isinstance(fh_cfg, dict) and fh_cfg.get("enabled", False))
    needs_v7 = ortho_needs_v7 or fh_enabled
    if needs_v7:
        if v7_marker is None or not v7_marker.is_file():
            raise FileNotFoundError(
                "commit_stub preflight: package-v7 (casmi-c3-v7.json) is required by "
                f"orthogonal_physics(uses_package_v7={ortho_needs_v7})/formula_head(enabled={fh_enabled}) "
                "but is not attached"
            )
        v7_root = v7_marker.parent
        v7_manifest = json.loads(v7_marker.read_text()).get("files", {})
        needed_v7 = (V7_ORTHO_NEEDED if ortho_needs_v7 else ()) + (V7_FORMULA_HEAD_NEEDED if fh_enabled else ())
        missing_v7 = [rel for rel in needed_v7 if not (v7_root / rel).is_file()]
        if missing_v7:
            raise FileNotFoundError(
                f"commit_stub preflight: package-v7 missing required asset file(s): {missing_v7[:5]}"
            )
        bad_v7: list[str] = []
        for rel in needed_v7:
            entry = v7_manifest.get(rel)
            if not isinstance(entry, dict) or "bytes" not in entry or not _is_hex64(entry.get("sha256")):
                bad_v7.append(f"{rel} (missing bytes/sha256 in casmi-c3-v7.json)")
                continue
            fp = v7_root / rel
            obs_sz = fp.stat().st_size
            exp_sz = int(entry["bytes"])
            if obs_sz != exp_sz:
                bad_v7.append(f"{rel} (got {obs_sz}, expected {exp_sz})")
            elif obs_sz <= STUB_SMALL_HASH_MAX_BYTES:
                with fp.open("rb") as fh:
                    if hashlib.file_digest(fh, "sha256").hexdigest() != str(entry["sha256"]).lower():
                        bad_v7.append(f"{rel} (sha256 mismatch)")
        if bad_v7:
            raise ValueError(f"commit_stub preflight: package-v7 integrity check failed: {bad_v7[:5]}")
        bundles_checked["package-v7"] = True
    else:
        bundles_checked["package-v7"] = bool(v7_marker is not None and v7_marker.is_file())

    bundles_checked["catalogue"] = bool(catalogue_attached)
    bundles_checked["isomers"] = bool(isomers_marker is not None and isomers_marker.is_file())
    stamp(f"commit_stub preflight: bundles checked = {json.dumps(bundles_checked)}")

    # 2. Validate casmi-v10-release.json critical header fields
    if v10_header.get("zero_nist") is not True:
        raise ValueError(f"commit_stub preflight: casmi-v10-release.json zero_nist={v10_header.get('zero_nist')!r} != True")
    if v10_header.get("zero_pc_sids") is not True:
        raise ValueError(
            f"commit_stub preflight: casmi-v10-release.json zero_pc_sids={v10_header.get('zero_pc_sids')!r} != True"
        )
    if v10_header.get("quarantine") is not False:
        raise ValueError(
            f"commit_stub preflight: casmi-v10-release.json quarantine={v10_header.get('quarantine')!r} != False"
        )
    if v10_header.get("commit_queries") is not None:
        raise ValueError("commit_stub preflight: casmi-v10-release.json sets both commit_stub and commit_queries")

    specuni_rels = v10_header.get("specuni_relpaths")
    if not isinstance(specuni_rels, list) or not specuni_rels or not all(
        isinstance(r, str) and r.strip() for r in specuni_rels
    ):
        raise ValueError(f"commit_stub preflight: invalid/empty specuni_relpaths: {specuni_rels!r}")
    c1_rel = v10_header.get("c1_relpath")
    if not isinstance(c1_rel, str) or not c1_rel.strip():
        raise ValueError(f"commit_stub preflight: invalid/empty c1_relpath: {c1_rel!r}")
    lib_rel = v10_header.get("library_gnps_relpath")
    if not isinstance(lib_rel, str) or not lib_rel.strip():
        raise ValueError(f"commit_stub preflight: invalid/empty library_gnps_relpath: {lib_rel!r}")

    missing_hdr_refs = [
        rel for rel in [*specuni_rels, c1_rel] if not (raw_v10 / rel).is_file()
    ]
    if not (raw_v10 / lib_rel).exists():
        missing_hdr_refs.append(lib_rel)
    for opt_k in ("v11_unify_bundle_relpath", "slot_fill_weights_relpath", "specembed_relpath"):
        opt_rel = v10_header.get(opt_k)
        if opt_rel and not (raw_v10 / str(opt_rel)).is_file():
            missing_hdr_refs.append(f"{opt_k}={opt_rel}")
    se_idx_rel = v10_header.get("specembed_index_relpath")
    if se_idx_rel:
        for fn in ("embeddings.npy", "keys.parquet", "meta.json"):
            rel_f = f"{str(se_idx_rel).rstrip('/')}/{fn}"
            if not (raw_v10 / rel_f).is_file():
                missing_hdr_refs.append(f"specembed_index_relpath={rel_f}")
    if isinstance(ortho_cfg, dict):
        for ok_k in ("e2e_relpath", "tcv3_relpath", "tcv2_relpath", "fwd5_relpath", "fwd45_relpath", "v11_pl_relpath"):
            ok_rel = ortho_cfg.get(ok_k)
            if ok_rel and not (raw_v10 / str(ok_rel)).is_file():
                missing_hdr_refs.append(f"orthogonal_physics.{ok_k}={ok_rel}")
    sg_cfg = v10_header.get("specgen_v4") or {}
    if isinstance(sg_cfg, dict) and bool(sg_cfg.get("enabled", False)):
        if not fh_enabled:
            raise ValueError("commit_stub preflight: specgen_v4.enabled=True requires formula_head.enabled=True")
        sg_se_rel = sg_cfg.get("specembed_relpath") or v10_header.get("specembed_relpath")
        if (
            not isinstance(sg_cfg.get("ckpt_relpath"), str)
            or not sg_cfg["ckpt_relpath"].strip()
            or not isinstance(sg_cfg.get("donor_store_relpath"), str)
            or not sg_cfg["donor_store_relpath"].strip()
            or not isinstance(sg_se_rel, str)
            or not sg_se_rel.strip()
            or not _is_hex64(sg_cfg.get("specembed_ckpt_sha256"))
        ):
            raise ValueError("commit_stub preflight: incomplete specgen_v4 header fields")
        if not (raw_v10 / sg_cfg["ckpt_relpath"]).is_file():
            missing_hdr_refs.append(f"specgen_v4.ckpt_relpath={sg_cfg['ckpt_relpath']}")
        if not (raw_v10 / sg_se_rel).is_file():
            missing_hdr_refs.append(f"specgen_v4.specembed_relpath={sg_se_rel}")
    ir_cfg = v10_header.get("isorefine_v2") or {}
    if isinstance(ir_cfg, dict) and bool(ir_cfg.get("enabled", False)):
        if not fh_enabled:
            raise ValueError("commit_stub preflight: isorefine_v2.enabled=True requires formula_head.enabled=True")
        ir_rel = ir_cfg.get("ckpt_relpath")
        if not (isinstance(ir_rel, str) and ir_rel.strip()) or not _is_hex64(ir_cfg.get("ckpt_sha256")):
            raise ValueError("commit_stub preflight: incomplete isorefine_v2 header fields")
        if not (raw_v10 / str(ir_rel)).is_file():
            missing_hdr_refs.append(f"isorefine_v2.ckpt_relpath={ir_rel}")
        ir_tr = ir_cfg.get("trunk_relpath")
        if ir_tr and not (raw_v10 / str(ir_tr)).is_file():
            missing_hdr_refs.append(f"isorefine_v2.trunk_relpath={ir_tr}")
    mn_cfg = v10_header.get("modular_np_v2") or {}
    if isinstance(mn_cfg, dict) and bool(mn_cfg.get("enabled", False)):
        if not fh_enabled:
            raise ValueError("commit_stub preflight: modular_np_v2.enabled=True requires formula_head.enabled=True")
        mn_ckpt_rel = mn_cfg.get("retriever_ckpt_relpath")
        mn_bank_rel = mn_cfg.get("donor_bank_relpath")
        if (
            not (isinstance(mn_ckpt_rel, str) and mn_ckpt_rel.strip())
            or not (isinstance(mn_bank_rel, str) and mn_bank_rel.strip())
            or not _is_hex64(mn_cfg.get("retriever_ckpt_sha256"))
        ):
            raise ValueError("commit_stub preflight: incomplete modular_np_v2 header fields")
        if not (raw_v10 / str(mn_ckpt_rel)).is_file():
            missing_hdr_refs.append(f"modular_np_v2.retriever_ckpt_relpath={mn_ckpt_rel}")
        for fn in ("embeddings_fp16.npy", "keys.npy", "masses.npy", "role_masks.npy"):
            rel_f = f"{str(mn_bank_rel).rstrip('/')}/{fn}"
            if not (raw_v10 / rel_f).is_file():
                missing_hdr_refs.append(f"modular_np_v2.donor_bank={rel_f}")
    iso_cfg = v10_header.get("isodiff_v2") or {}
    if isinstance(iso_cfg, dict) and bool(iso_cfg.get("enabled", False)):
        iso_rel = iso_cfg.get("ckpt_relpath")
        if not (isinstance(iso_rel, str) and iso_rel.strip()):
            raise ValueError("commit_stub preflight: isodiff_v2.enabled=True missing ckpt_relpath")
        if not (isinstance(ortho_cfg, dict) and ortho_cfg.get("fwd5_relpath")):
            raise ValueError("commit_stub preflight: isodiff_v2.enabled=True requires orthogonal_physics.fwd5_relpath")
        if not (raw_v10 / str(iso_rel)).is_file():
            missing_hdr_refs.append(f"isodiff_v2.ckpt_relpath={iso_rel}")
    if missing_hdr_refs:
        raise FileNotFoundError(
            f"commit_stub preflight: casmi-v10-release.json references missing file(s): {missing_hdr_refs[:5]}"
        )

    # 3. Verify exact membership, byte sizes, and small-file SHA-256s in casmi-release.json (zero multi-GB reads)
    v10_manifest_files = _stat_verify_manifest(raw_v10, "v10-release")
    writer_manifest_files = _stat_verify_manifest(raw_writer, "writer")
    stamp(
        f"commit_stub preflight: verified manifests "
        f"(v10-release={v10_manifest_files}, writer={writer_manifest_files}, runtime={runtime_manifest_files} files)"
    )

    # 4. Syntax-compile staged scripts & verify 100% launcher->run_v10_stage CLI flag compatibility (zero extra I/O)
    run_stage_py = raw_v10 / "scripts/v10_release/run_v10_stage.py"
    if not run_stage_py.is_file():
        raise FileNotFoundError(f"commit_stub preflight: missing staged script {run_stage_py}")
    py_targets = [run_stage_py]
    stage_a_dir = raw_v10 / "stage_a_fast"
    if stage_a_dir.is_dir():
        py_targets.extend(sorted(stage_a_dir.rglob("*.py")))
    compiled_rels: list[str] = []
    run_stage_src = ""
    for py_path in py_targets:
        src_text = py_path.read_text(encoding="utf-8")
        compile(src_text, str(py_path), "exec")
        if py_path == run_stage_py:
            run_stage_src = src_text
        compiled_rels.append(py_path.relative_to(raw_v10).as_posix())
    sf_w_path = _resolve_slot_fill_weights_path(
        v10_header,
        raw_v10,
        writer_root=raw_writer,
    )
    planned_cmd = _build_v10_stage_cmd(
        v10_local=raw_v10,
        v10_header=v10_header,
        work=TREE / "writer/work",
        tree_dir=TREE,
        sample=raw_sample,
        out=out_dir / "submission.csv",
        v10_work=TREE / "v10",
        workers=4,
        pkg_v7_local=(v7_marker.parent if v7_marker is not None else None),
        sf_w_path=sf_w_path,
        rerun=True,
    )
    checked_cli_flags = _verify_stage_cli_compat(planned_cmd, run_stage_src)
    stamp(
        f"commit_stub preflight: syntax-compiled {len(compiled_rels)} staged python file(s) "
        f"& verified {len(checked_cli_flags)} CLI flags against staged run_v10_stage.py"
    )

    # 5. Fast timed nvidia-smi probe (record in receipt; enforce 2xT4 profile on Kaggle)
    cuda_info = _probe_cuda_preflight()
    gpu_desc = ", ".join(f"{d['name']} ({d['vram_gib']} GiB)" for d in cuda_info["devices"]) or "none"
    stamp(
        f"commit_stub preflight: GPUs available={cuda_info['available']} "
        f"device_count={cuda_info['device_count']} [{gpu_desc}]"
    )
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") and (
        int(cuda_info["device_count"]) < 2
        or not all("T4" in str(d.get("name", "")) for d in cuda_info["devices"][:2])
    ):
        raise RuntimeError(
            f"commit_stub preflight: Kaggle 2xT4 launch profile expected, got device_count={cuda_info['device_count']} "
            f"devices={cuda_info['devices']!r}"
        )

    # 6. Log free disk space under working output directory
    target_out = out_dir if out_dir is not None else WORK
    target_out.mkdir(parents=True, exist_ok=True)
    free_disk_gb = round(shutil.disk_usage(target_out).free / 1e9, 2)
    stamp(f"commit_stub preflight: {target_out} free disk = {free_disk_gb:.2f} GB")

    # 7. Emit deduplicated 1-SMILES-per-ID (`CCO`) submission.csv matching exact sample IDs & repo validator rules
    sample_hdr, sample_ids = _read_csv_header_and_ids(raw_sample)
    if sample_hdr != ["molecule_id", "smiles"] or not sample_ids:
        raise ValueError(
            f"commit_stub preflight: invalid sample_submission.csv (header={sample_hdr!r}, rows={len(sample_ids)})"
        )

    sub_out = target_out / "submission.csv"
    fd_s, tmp_sub_name = tempfile.mkstemp(dir=target_out, prefix=".commit-stub-sub-")
    tmp_sub = Path(tmp_sub_name)
    try:
        with os.fdopen(fd_s, "w", newline="", encoding="utf-8") as dst:
            writer = csv.writer(dst, lineterminator="\n")
            writer.writerow(["molecule_id", "smiles"])
            for mid in sample_ids:
                writer.writerow([mid, "CCO"])
        os.replace(tmp_sub, sub_out)
    except BaseException:
        tmp_sub.unlink(missing_ok=True)
        raise

    sub_hdr, sub_ids = _read_csv_header_and_ids(sub_out)
    if sub_hdr != ["molecule_id", "smiles"] or sub_ids != sample_ids:
        raise ValueError(
            f"commit_stub preflight: verified submission.csv mismatch "
            f"(header={sub_hdr!r}, rows={len(sub_ids)}, expected={len(sample_ids)})"
        )

    elapsed_s = round(time.monotonic() - t0, 3)
    receipt = {
        "format": "casmi-commit-stub-receipt-v1",
        "stub_active": True,
        "arm_name": v10_header.get("arm_name"),
        "test_sha256": digests["test_sha256"],
        "sample_sha256": digests["sample_sha256"],
        "submission_rows": len(sub_ids),
        "submission_bytes": sub_out.stat().st_size,
        "bundles_checked": bundles_checked,
        "v10_manifest_files": v10_manifest_files,
        "writer_manifest_files": writer_manifest_files,
        "runtime_manifest_files": runtime_manifest_files,
        "py_compiled": len(compiled_rels),
        "py_compiled_files": compiled_rels,
        "cuda": cuda_info,
        "free_disk_gb": free_disk_gb,
        "elapsed_s": elapsed_s,
    }
    receipt_path = target_out / "commit_stub_receipt.json"
    fd_r, tmp_r_name = tempfile.mkstemp(dir=target_out, prefix=".commit-stub-receipt-")
    tmp_r = Path(tmp_r_name)
    try:
        with os.fdopen(fd_r, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_r, receipt_path)
    except BaseException:
        tmp_r.unlink(missing_ok=True)
        raise

    stamp(
        f"commit_stub COMPLETE in {elapsed_s:.2f}s: wrote {sub_out} ({len(sub_ids)} rows, 1x CCO/row) and {receipt_path}; "
        "exiting 0 without 14 GB copy or inference"
    )
    return receipt


def _parse_commit_stub_required_flag() -> bool:
    """Resolve whether non-rerun billed commits must fail-closed into commit-stub mode."""
    raw = os.environ.get(COMMIT_STUB_REQUIRED_ENV)
    if raw is None or raw == "":
        return bool(DEFAULT_COMMIT_STUB_ONLY)
    low = raw.strip().lower()
    if low in {"1", "true", "yes"}:
        return True
    if low in {"0", "false", "no"}:
        return False
    raise ValueError(
        f"commit_stub: ambiguous {COMMIT_STUB_REQUIRED_ENV}={raw!r} (expected '1'/'0' or unset); "
        "failing fast to protect weekly GPU quota"
    )


def main() -> None:
    stub_required_env = _parse_commit_stub_required_flag()
    is_scoring_rerun = _parse_rerun_flag()
    with LANE.held("setup"):
        # Wrap initial discovery + potential stub preflight in a hard 60s alarm on non-rerun commits
        # so a GCSFuse hang or unbounded glob can never silently burn weekly GPU quota.
        with _stub_deadline(0 if is_scoring_rerun else COMMIT_STUB_DEADLINE_S):
            allow_fb = is_scoring_rerun
            raw_test = find("test.parquet", allow_recursive_fallback=allow_fb)
            raw_assets, raw_overlay, raw_writer = (
                find(name, allow_recursive_fallback=allow_fb).parent
                for name in ("casmi-assets.json", "casmi-overlay.json", "casmi-writer.json")
            )
            check = find("casmi-ranked.json", required=False, allow_recursive_fallback=False)
            archive = find("casmi-writer-compiler.json", required=False, allow_recursive_fallback=False)
            marker = find("casmi-probe.json", required=False, allow_recursive_fallback=False)
            probe = None if marker is None else json.loads(marker.read_text())["probe"]
            token = find(TOKEN_PROBE, required=False, allow_recursive_fallback=False)
            if (probe is not None or token is not None) and check is not None:
                raise ValueError("a probe cuts a submission; a writer-stage check writes none")
            marked = find(MARKER, required=False, allow_recursive_fallback=False) is not None
            isomers_marker = find(ISOMERS, required=False, allow_recursive_fallback=False)
            v10_marker = find(V10_RELEASE, required=False, allow_recursive_fallback=False)
            v7_marker = find(V7_PACKAGE, required=False, allow_recursive_fallback=False)
            runtime_marker = find(RUNTIME, required=False, allow_recursive_fallback=False)
            catalogue_attached = find(CATALOGUE_MANIFEST, required=False, allow_recursive_fallback=False) is not None

            raw_v10 = v10_marker.parent if v10_marker is not None else None
            raw_v10_header = (
                json.loads(v10_marker.read_text())
                if v10_marker is not None and v10_marker.is_file()
                else None
            )
            raw_sample = raw_test.parent / "sample_submission.csv"
            if (
                run_commit_stub_preflight(
                    raw_test=raw_test,
                    raw_sample=raw_sample,
                    raw_assets=raw_assets,
                    raw_overlay=raw_overlay,
                    raw_writer=raw_writer,
                    raw_v10=raw_v10,
                    v10_header=raw_v10_header,
                    v7_marker=v7_marker,
                    runtime_marker=runtime_marker,
                    catalogue_attached=catalogue_attached,
                    isomers_marker=isomers_marker,
                    check=check,
                    probe=probe,
                    token=token,
                    out_dir=WORK,
                    stub_required=stub_required_env,
                )
                is not None
            ):
                return
        can_stage_bg = bool(
            raw_v10 is not None
            and raw_v10_header is not None
            and bool(raw_v10_header.get("stage_bg_ready_v2", False))
            and check is None
            and (raw_v10 / "stage_a_fast/overlay/src/casmi/cache.py").is_file()
            and (token is None or json.loads(token.read_text()).get("stack", "inverse") == "full")
        )

        bundles = {"competition": raw_test.parent, "assets": raw_assets, "overlay": raw_overlay, "writer": raw_writer}
        if raw_v10 is not None:
            bundles["v10-release"] = raw_v10
        bundle_digests: dict[str, dict[str, str]] = {}
        only_map: dict[str, tuple[str, ...]] = {"competition": ("test.parquet", "sample_submission.csv")}
        skip_map: dict[str, tuple[str, ...]] = {}
        if (raw_overlay / "data/models").exists():
            skip_map["assets"] = ("data/models/",)
        if can_stage_bg and raw_v10 is not None:
            # Copy ONLY ~2.85 GB needed to launch w1.py immediately; defer ~11.5 GB onto background LANE!
            skip_map["assets"] = (*skip_map.get("assets", ()), "data/corpus/spectra_store/", "src/")
            skip_map["overlay"] = ("data/analog_reference/",)
            skip_map["writer"] = ("run/", "aprime/", "f0/")
            v10_startup_files = ["casmi-v10-release.json", "casmi-release.json"]
            if (raw_v10 / "stage_a_fast").is_dir():
                v10_startup_files.extend(
                    sorted(f.relative_to(raw_v10).as_posix() for f in (raw_v10 / "stage_a_fast").rglob("*") if f.is_file())
                )
            only_map["v10-release"] = tuple(v10_startup_files)

        local = localize(
            bundles,
            only=only_map,
            skip=skip_map or None,
            hash_bundles=frozenset({"writer", "v10-release"}),
            digests_out=bundle_digests,
        )
        test = local["competition"] / "test.parquet"
        assets, overlay, writer = local["assets"], local["overlay"], local["writer"]
        v10_local = local.get("v10-release")
        if can_stage_bg:
            # `casmi.data.test_set` reads `data/corpus/spectra_store/adducts.txt` (~1 KB) immediately at
            # startup before `start_stage1_late_assets` copies the large spectra_store payloads.
            adducts_src = raw_assets / "data/corpus/spectra_store/adducts.txt"
            if adducts_src.is_file():
                adducts_dst = assets / "data/corpus/spectra_store/adducts.txt"
                adducts_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(adducts_src, adducts_dst)
            verify_subset(writer, "writer release (startup)", precomputed=bundle_digests.get("writer"))
            if v10_local is not None:
                verify_subset(v10_local, "v10-release bundle (startup)", precomputed=bundle_digests.get("v10-release"))
        else:
            verify(writer, precomputed=bundle_digests.get("writer"))
            if v10_local is not None:
                verify(v10_local, "v10-release bundle", precomputed=bundle_digests.get("v10-release"))
        header = json.loads((writer / "casmi-writer.json").read_text())
        v10_header_startup = (
            json.loads((v10_local / V10_RELEASE).read_text())
            if v10_local is not None and (v10_local / V10_RELEASE).is_file()
            else None
        )
        wheels = sorted(glob.glob(f"{assets}/wheels/*.whl"))
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True)
        runtime = install_runtime()
        restore_compile_caches(runtime, TREE)
        w1_header = json.loads((overlay / "casmi-overlay.json").read_text())
        # W1's tree: localized overlay source + localized assets/overlay data (zero gcsfuse symlinks!).
        shutil.copytree(overlay / "src", TREE / "src")
        own_models = (overlay / "data/models").exists()
        for root in (assets, overlay):
            if not (root / "data").is_dir():
                continue
            for f in (root / "data").rglob("*"):
                if not f.is_file() or (root == assets and own_models and "models" in f.relative_to(root / "data").parts[:1]):
                    continue
                dst = TREE / f.relative_to(root)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.unlink(missing_ok=True)
                dst.symlink_to(f)
        source = TREE / "src-writer"
        shutil.copytree(writer / "src", source)
        w1_script = apply_stage_a_fast_patches(
            v10_local, TREE / "src", source, w1_header, writer, catalogue_attached=catalogue_attached
        )
        catalogue_env = inverse_catalogue_env(w1_header, overlay, assets)

    mode = w1_header["mode"]
    rerun = is_scoring_rerun
    workers = int(os.environ.get("CASMI_WORKERS", min(len(os.sched_getaffinity(0)), 8)))
    compiler = writer / "compile_cache.py"
    work, keep = TREE / "writer/work", WORK / "writer"
    writer_env = {}
    export_compiler = check is not None and json.loads(check.read_text()).get("export_writer_compiler") is True
    if archive is not None and export_compiler:
        raise ValueError("run the writer-only archive export with an empty compiler cache")
    if archive is not None:
        if not compiler.is_file():
            raise ValueError("attached compiler archive requires a writer bundle with compile_cache.py")
        writer_env["CASMI_WRITER_COMPILER_ARCHIVE"] = str(archive.parent)
    elif export_compiler:
        if not compiler.is_file():
            raise ValueError("compiler archive export requires a writer bundle with compile_cache.py")
        writer_env["CASMI_WRITER_COMPILER_OUT"] = str(keep / "compiler")
    print("W1:", overlay, "mode:", mode, "writer:", json.dumps(header), "probe:", probe, "rerun:", rerun, flush=True)

    def run(*args: object, path: Path = TREE / "src", module: bool = True, extra_env: dict | None = None) -> None:
        print("+", *args, flush=True)
        subprocess.run([sys.executable, *(["-m"] if module else []), *map(str, args)], check=True, cwd=TREE,
                       env={**os.environ, **writer_env, **(extra_env or {}), "PYTHONPATH": str(path)})

    sample = test.parent / "sample_submission.csv"
    out = WORK / "submission.csv"
    full, domains = (False, {}) if token is None else token_env(token, w1_header)
    if check is not None or (token is not None and not full):
        diagnostic(header, test, rerun, check, keep, writer, source, compiler, work, workers, domains, w1_header,
                   overlay, assets, sample, out, run)
        return
    ledger = TREE / "ledger.jsonl"
    ledger.unlink(missing_ok=True)
    writer_env[LEDGER] = str(ledger)
    isomers = None
    stage1_bg = None
    stage_b_bg = None
    stage_b_state: dict[str, object] | None = None
    try:
        # Harden & apply commit_subset BEFORE start_mirror so fast-commit runs only mirror the N active molecules!
        hardened = harden(test, TREE / "hardened/test.parquet")
        commit_info: dict = {}
        effective_test = commit_subset(
            header, hardened, rerun, check, v10_header=v10_header_startup, info_out=commit_info
        )
        # Background LANE chain (strictly one sequential gcsfuse stream at a time):
        #   1. inverse catalogue mirror (only spans of effective_test!)
        #   2. deferred Stage-1 assets (corpus/spectra_store + analog_reference) if staged
        #   3. deferred Stage-B assets (writer weights + v10-release + minimal package-v7) if staged
        #   4. isomers Morgan2 catalogue (23.6 GB)
        mirroring, catalogue = start_mirror(catalogue_env, effective_test, TREE)
        last_bg = mirroring
        corpus_wait_env: dict[str, str] = {}
        writer_wait_env: dict[str, str] = {}
        if can_stage_bg and raw_v10 is not None and v10_local is not None and v10_header_startup is not None:
            stage1_bg, corpus_wait_env = start_stage1_late_assets(
                raw_assets, raw_overlay, assets, overlay, w1_header, TREE, after=last_bg
            )
            stage_b_bg, writer_wait_env, stage_b_state = start_stage_b_assets(
                raw_writer, writer, raw_v10, v10_local, v10_header_startup, v7_marker, bundle_digests, TREE, after=stage1_bg
            )
            last_bg = stage_b_bg
        isomers = mount_isomers(TREE, isomers_marker, after=last_bg)
        run("casmi.data.test_set", "--src", effective_test)
        stamp("test set converted")
        if not can_stage_bg:
            mount_entropy_reference(w1_header, overlay, assets, TREE)
        can_wait_async = v10_local is not None and (v10_local / "stage_a_fast/overlay/src/casmi/cache.py").is_file()
        if mirroring is not None and not can_wait_async:
            mirroring.join()
        if strays := unlocalized(TREE):
            stamp(f"WARNING: unlocalized mount symlinks ({len(strays)}): {strays[:3]}")
        # When stage_a_fast is applied, w1.py spends ~400s in candidates/prior/seeds/edits/identities before
        # fp_cache reads the inverse catalogue; cache.py waits on CASMI_INVERSE_CATALOGUE_WAIT only then.
        run(w1_script, "--release", writer, "--source", source, "--test", TREE / "data/test", "--work", work,
            "--workers", workers, *([] if probe is None else ["--probe", probe]),
            *([] if rerun else ["--keep", keep]), "--", "--mode", mode, "--sample", sample,
            "--workers", workers, "--out", out, module=False,
            extra_env={**catalogue, **corpus_wait_env, **writer_wait_env, **domains})
        if mirroring is not None and mirroring.is_alive():
            mirroring.join()
        if stage1_bg is not None and stage1_bg.is_alive():
            stage1_bg.join()
        stamp("fsi-fix base stage complete; starting v10-release stage")
        run_v10_release_stage(
            work=work,
            sample=sample,
            out=out,
            workers=workers,
            ledger=ledger,
            rerun=rerun,
            v10_local=v10_local,
            writer=writer,
            catalogue_env=catalogue,
            commit_info=commit_info or None,
            stage_b_bg=stage_b_bg,
            stage_b_state=stage_b_state,
        )
    except Exception as error:  # noqa: BLE001 - whatever raised, the last level written is the answer
        reached = [e["stage"] for e in events(ledger) if e.get("event") == "reached"]
        stage = NEXT.get(reached[-1], "writer") if reached else "pipeline"
        note(ledger, "raised", stage, error=f"{type(error).__name__}: {str(error)[:2000]}")
        stamp(f"FALLBACK: the pipeline raised in {stage} ({type(error).__name__}: {error}); "
              f"the answers are {reached[-1] if reached else 'the fallback'}'s")
    try:
        report = secure(out, sample, ledger, marked)
    except Exception as error:  # noqa: BLE001 - a submission left unchecked is still the run's best
        report = {"fell_back": [e["stage"] for e in events(ledger) if e.get("event") in ("fell_back", "raised")]}
        stamp(f"FALLBACK: the submission could not be checked against the sample ({type(error).__name__}: {error})")
    if isomers is not None and isomers.is_alive():
        stamp("isomers catalogue: still copying when the pipeline ended; the guided seeds computed their fingerprints")
    stamp(f"submission written: {json.dumps(report)}")
    if (report_file := keep / "report.json").is_file():  # F0 sums a query's spectra of known adduct only
        stamp(f"writer stage: spectra of unknown adduct {list(reported(json.loads(report_file.read_text()), 'spectra_unknown_adduct'))}")
    if not rerun:
        harvest_compile_caches(runtime, TREE, WORK / COMPILE_OUT)
    qualify(rerun)
    if report["fell_back"] and not rerun:
        raise SystemExit(f"a commit run fell back ({report['fell_back']}): its submission is not the release's")


def diagnostic(header, test, rerun, check, keep, writer, source, compiler, work, workers, domains, w1_header, overlay,
               assets, sample, out, run) -> None:
    """A writer-stage check (`casmi-ranked.json`) or an inverse-only token probe: the stage or the inverse alone."""
    run("casmi.data.test_set", "--src", commit_subset(header, test, rerun, check))
    stamp("test set converted")
    if check is not None:
        keep.mkdir(parents=True)
        serve = (compiler, writer) if compiler.is_file() else ("casmi.aligned.serve",)
        run(*serve, "--ranked", check.parent / "ranked.parquet", "--test", TREE / "data/test", "--run", writer / "run",
            *(x for k, v in header["arguments"].items() for x in (f"--{k}", v)), "--work", work,
            "--workers", workers, "--out", keep / "answers.parquet", path=source, module=not compiler.is_file())
        for name in ("report.json", "written.parquet"):
            if (work / name).exists():
                shutil.copy(work / name, keep / name)
        stamp("writer stage checked; no submission")
        return
    # The inverse alone over the database candidates (`casmi.submit --mode inverse`): no ranker, no writer stage.
    run("casmi.submit", "--test", TREE / "data/test", "--mode", "inverse", "--sample", sample, "--workers", workers,
        "--work", TREE / "data/test/work", "--out", out,
        extra_env={**inverse_catalogue_env(w1_header, overlay, assets), **domains})
    stamp("submission written (token probe)")
    qualify(rerun)


if __name__ == "__main__":
    main()
