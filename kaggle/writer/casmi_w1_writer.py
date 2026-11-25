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
A commit run leaves its compile caches in the output (`compile-cache/`, `harvest_compile_caches`); staged as a dataset
(`casmi-compile-cache.json`; `kaggle/build_assets.py --compile-cache`) and attached, they are restored before any
stage under the same runtime (`restore_compile_caches`), so the compiles they hold are read, not built.
An optional casmi-writer-compiler.json dataset restores a matching archive.
A writer-only check exports one if its casmi-ranked.json sets export_writer_compiler.
"""

import contextlib
import csv
import glob
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import sysconfig
import threading
import time
from pathlib import Path

INPUT = Path(os.environ.get("CASMI_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("CASMI_WORK", "/kaggle/working"))  # notebook output
TREE = Path(os.environ.get("CASMI_TREE", "/tmp/casmi"))  # code and intermediate data
RERUN = "KAGGLE_IS_COMPETITION_RERUN"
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
NEXT = {"prior": "stage1", "stage1": "guided", "guided": "stage2", "stage2": "writer"}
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


def find(name: str, required: bool = True) -> Path | None:
    """By name anywhere under the input root: mount paths differ between competition and dataset versions."""
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    if len(hits) > 1:
        raise ValueError(f"multiple {name} files under {INPUT}: {hits}")
    if required and not hits:
        raise FileNotFoundError(f"{name} not found under {INPUT}")
    return Path(hits[0]) if hits else None


class MountLane:
    """The one lane every read of the input mount takes. Kaggle's mount (gcsfuse, measured by marvintmb/casmi-io-probe)
    serves one read at a time: one stream reads at 200 MB/s, while 4-16 concurrent readers get 2.4-2.8 MB/s in all,
    each read waiting on the others. So the run's mount reads are serial, each holding the lane: the setup (the
    bundles copied to local disk, `localize`), the inverse catalogue's mirror, the isomers copy and the qualification.
    The pipeline's stages read local copies only (`unlocalized` finds any path of theirs into the mount).
    `audit` (a `sys.addaudithook` hook) records each open of a mount path outside the lane in this process in
    `strays` (globs and directory listings raise no "open" event, so `find` runs on the lane too); `spans` holds each
    hold's (what, start, end)."""

    def __init__(self, root: Path):
        self.root = str(root).rstrip("/") + "/"
        self._lock = threading.Lock()
        self._holder: int | None = None
        self.spans: list[tuple[str, float, float]] = []
        self.strays: list[str] = []

    @contextlib.contextmanager
    def held(self, what: str, timeout: float | None = None):
        """The lane, for `what`; TimeoutError if another holder keeps it past `timeout` seconds (None: no limit)."""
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


def localize(bundles: dict[str, Path], skip: dict[str, tuple[str, ...]] | None = None,
             only: dict[str, tuple[str, ...]] | None = None) -> dict[str, Path]:
    """Each attached bundle copied whole to `TREE / "input" / name`, one file at a time in one sequential read each,
    with its modes; files under a `skip` prefix (relative to the bundle) are left out, and a bundle with an `only`
    list keeps just those files (the competition's test and sample, not its 3 GB train.parquet). Returns the local
    copies. Run on the lane, before any stage starts: what the stages read is then local, never the mount."""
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
            if f.is_dir():  # empty directories too: the tree is the bundle's
                (dst / rel).mkdir(parents=True, exist_ok=True)
                continue
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dst / rel)
            moved += f.stat().st_size
        local[name] = dst
    seconds = time.monotonic() - t0
    stamp(f"bundles localized: {', '.join(local)}, {moved / 1e9:.1f} GB in {seconds:.0f} s "
          f"({moved / max(seconds, 1e-3) / 1e6:.0f} MB/s)")
    return local


def unlocalized(tree: Path, values: list[str] = ()) -> list[str]:
    """Paths into the input mount a stage could read behind the lane: links under `tree` resolving there, and any of
    `values` (a command's arguments and environment) naming one."""
    root = LANE.root
    hits = [str(p) for p in tree.rglob("*") if p.is_symlink() and str(p.resolve()).startswith(root)]
    return hits + [v for v in values if root in v or v == root.rstrip("/")]


def verify(root: Path, what: str = "writer release", streamed: frozenset[str] = frozenset()) -> None:
    """A staged bundle's files are the ones staged (`casmi-release.json`: sha256 and size of each). Those `streamed`
    are only checked present: their reader hashes them as it reads them (`unpack`), so they are read once."""
    expected = json.loads((root / "casmi-release.json").read_text())["files"]
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {"casmi-release.json", "dataset-metadata.json"}
    if actual != set(expected):
        raise ValueError(f"{what} mismatch: missing={sorted(set(expected) - actual)}, unexpected={sorted(actual - set(expected))}")
    for name, receipt in expected.items():
        if name in streamed:
            continue
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != receipt["sha256"]:
                raise ValueError(f"{what}: SHA256 mismatch for {name}")


def stamp(what: str) -> None:
    """A log line: the run's clock and the free disk under the tree, where the stages' intermediates land."""
    root = next((p for p in (TREE, *TREE.parents) if p.exists()), TREE.anchor)
    free = shutil.disk_usage(root).free / 2**30
    print(f"[{time.monotonic() - START:7.0f}s] [{free:6.1f} GiB free] {what}", flush=True)


def commit_subset(header: dict, test: Path, rerun: bool, check: Path | None) -> Path:
    """The test set this run answers: `test`, or for a reduced commit run (`commit_queries`) the pinned visible
    placeholder's first molecules, every spectrum of each, written under the tree."""
    if (spec := header.get("commit_queries")) is None or check is not None:
        return test
    if rerun:
        print("commit_queries: scoring rerun, answering the whole test set", flush=True)
        return test
    with test.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["test_sha256"]:
            print("commit_queries: the test set is not the pinned visible placeholder, answering all of it", flush=True)
            return test
    # After the release's wheels are installed, like everything the pipeline imports.
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(test)
    molecules = sorted(set(table.column("molecule_id").to_pylist()))
    kept = molecules[:spec["molecules"]]
    subset = TREE / "commit/test.parquet"
    subset.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.filter(pc.is_in(table["molecule_id"], value_set=pa.array(kept))), subset)
    print(f"commit_queries: commit run answers {len(kept)} of {len(molecules)} visible molecules; "
          "the rest get the fallback, and the scoring rerun answers the whole test set", flush=True)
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


def unpack(archive: Path, sha256: str, out: Path, codec: str = "tar") -> None:
    """Unpack a plain or compressed tar in one input read, checking the stored bytes' digest and retaining modes."""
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
    except Exception as error:
        shutil.rmtree(out, ignore_errors=True)
        if isinstance(error, BrokenPipeError):
            raise ValueError(f"{archive}: tar closed its input before the archive ended") from error
        raise


def copy_hashed(src: Path, dst: Path) -> str:
    """`src` copied to `dst` in one sequential read, hashed as it is read; its SHA-256. Both files' pages are dropped
    behind the copy (written out first), so a 23 GB copy holds no more than a few hundred MB of page cache from the
    stages running beside it."""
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
    only the records of the test's mass windows (`MIRROR`): the mount reads scattered pages at a small fraction of
    its sequential rate, and the catalogue is read record by record. Returns the thread and the env the pipeline
    gets, filled once the thread ends: the mirror's, or none if it failed (the records are computed, as without a
    catalogue). Join the thread before reading the env."""
    ready: dict[str, str] = {}
    if not env:
        return None, ready
    dest = tree / "data/inverse-catalogue"

    def copy() -> None:
        with LANE.held("inverse catalogue mirror"):
            _copy()

    def _copy() -> None:
        t0 = time.monotonic()
        done = subprocess.run([sys.executable, "-c", MIRROR, env["CASMI_INVERSE_CATALOGUE"], str(dest),
                               env["CASMI_INVERSE_CATALOGUE_SHA256"], str(test), str(tree / "data/db/structures.parquet"),
                               str(MIRROR_PPM)], cwd=tree, capture_output=True, text=True,
                              env={**os.environ, "PYTHONPATH": str(tree / "src")})
        seconds = time.monotonic() - t0
        if done.returncode:
            stamp(f"inverse catalogue mirror FAILED (exit {done.returncode}, {seconds:.0f} s): {done.stderr[-2000:]}; "
                  "the inverse features are computed")
            return
        tally = json.loads(done.stdout.strip().splitlines()[-1])
        ready.update(env, CASMI_INVERSE_CATALOGUE=str(dest))
        moved = tally["bytes"]
        stamp(f"inverse catalogue mirror LOADED: {moved / 1e9:.1f} GB in {seconds:.0f} s ({moved / seconds / 1e6:.0f} "
              f"MB/s; {json.dumps(tally)})")

    thread = threading.Thread(target=copy, name="catalogue-mirror", daemon=True)
    thread.start()
    return thread, ready


def mount_isomers(tree: Path, marker: Path | None, after: threading.Thread | None = None) -> threading.Thread | None:
    """Start copying an attached isomers catalogue (`marker`, the `ISOMERS` found on the lane) to `tree`'s `data/e2s/isomers`, where the frozen
    guided stage looks for it; the thread, or None without one. The copy lands whole or not at all (a staging
    directory renamed once every file matches its receipt), and nothing it meets raises: whatever fails is logged
    and the guided seeds are computed as v7's were. It also hashes the database as mounted against the one the
    catalogue was built from, the check the frozen reader makes before it reads the store, and says which way that
    goes. It starts once `after` (the inverse catalogue's mirror, which the pipeline waits on) has ended."""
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
            # What the tree holds there goes first: a link, or the directory of links an overlay shipping
            # data/e2s/isomers files leaves (rmtree removes the links, never what they point to).
            if (old := staging.parent / "isomers").is_dir() and not old.is_symlink():
                shutil.rmtree(old)
            else:
                old.unlink(missing_ok=True)
            staging.rename(staging.parent / "isomers")
            seconds = time.monotonic() - t0
            if mounted == built:
                stamp(f"isomers catalogue LOADED: {need / 1e9:.1f} GB copied in {seconds:.0f} s "
                      f"({need / seconds / 1e6:.0f} MB/s); database {mounted[:8]} is the catalogue's, so the guided "
                      "seeds read it")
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
    """The torch the release serves under: the runtime dataset's (`RUNTIME`), over the image's. A runtime staged as a
    site directory (`site`: a tar of its packages installed, bytecode compiled) is unpacked under the tree and put
    first on every interpreter's path (`SITE_PTH`); one staged as wheels (`wheels`) is pip-installed, which took 223 s
    of v7's run. Its version, CUDA, kernels and the devices are logged; the run fails if the runtime is not attached,
    if an installed package or the torch a fresh interpreter imports is not the runtime's pin, or if no device has
    kernels in this torch. Returns the fresh interpreter's report (`RUNTIME_REPORT`)."""
    manifest = find(RUNTIME)
    runtime = json.loads(manifest.read_text())
    pinned = runtime["packages"]
    if (site := runtime.get("site")) is not None:
        verify(manifest.parent, "torch runtime", streamed=frozenset({site}))
        receipt = json.loads((manifest.parent / "casmi-release.json").read_text())["files"][site]
        unpack(manifest.parent / site, receipt["sha256"], TREE / "site", runtime.get("site_codec", "tar"))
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


# Compile caches: what a commit run's compilers wrote (Inductor's FX graph and AOTAutograd entries with their bundled
# Triton kernels, Triton's own JIT cache, the frozen F0 trees' private Inductor cache under the tree) is tarred into
# the output after its submission is written (`harvest_compile_caches`); `kaggle/build_assets.py --compile-cache`
# stages that output as a dataset, and a later run that attaches it restores it before any stage
# (`restore_compile_caches`), so a compile whose key it holds is read instead of built. Every key is a hash of what
# is compiled (graph, input metadata, configuration, compiler and device), so an entry that does not apply is never
# read, only a miss that compiles as a cold run does. Restored only under the runtime it was built under
# (`compile_binding`). Neither raises: a cache only saves time.
COMPILE_CACHE = "casmi-compile-cache.json"  # the harvest's manifest, beside its tars, in the output and the dataset
COMPILE_OUT = "compile-cache"  # the harvest's directory under the output
COMPILE_CAP = 8 << 30  # bytes the harvest writes at most; a commit run's caches were about 0.8 GB locally (22943)
TREE_CACHES = "data/cache/torchinductor_*"  # the frozen F0 trees' own Inductor caches (`casmi.one.fread.frozen_cache_dir`)


def compile_binding(report: dict) -> dict:
    """What a compile cache is valid under: the compilers, the interpreter, the machine and the devices."""
    return {"torch": report["torch"], "torch_git": report.get("torch_git"), "cuda": report["cuda"],
            "triton": report["packages"].get("triton"), "python": report.get("python"),
            "machine": report.get("machine"), "devices": report["devices"]}


def compile_roots(report: dict, tree: Path) -> dict[str, Path]:
    """The compile caches this run's stages write, by name: Inductor's and Triton's (the environment's, else the
    runtime's defaults) and each frozen tree's own (`TREE_CACHES`). A root inside another is the other's."""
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
    """Tar each compile cache root (`compile_roots`) into `out` (`COMPILE_OUT`), each hashed as it is written, with
    the manifest (`COMPILE_CACHE`) naming them, the runtime they were built under and the run's kernel last."""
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
            archive = out / f"{i}.bin"  # not an archive's extension: Kaggle expands those on upload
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


def merge(source: Path, destination: Path) -> None:
    """`source`'s files moved into `destination`, whole subtrees by one rename where `destination` lacks them; a
    file `destination` already holds is kept (a cache's names are its contents' keys)."""
    for entry in source.iterdir():
        target = destination / entry.name
        if not target.exists() and not target.is_symlink():
            entry.rename(target)
        elif entry.is_dir() and not entry.is_symlink() and target.is_dir() and not target.is_symlink():
            merge(entry, target)


def restore_compile_caches(report: dict | None, tree: Path) -> None:
    """An attached harvest (`COMPILE_CACHE`) unpacked into this run's compile cache roots, each root's tar into a
    staging directory beside it first (a tar whose digest differs leaves nothing), if it was built under this
    run's runtime (`compile_binding`); logged loudly whichever way it goes."""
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
            stamp(f"compile caches IGNORED: built under another runtime {differs} (harvested, now); every compile "
                  "is built (as v7)")
            return
        root = manifest.parent
        verify(root, "compile caches", streamed=frozenset(r["archive"] for r in header["roots"].values()))
        roots = compile_roots(report, tree)
        need = sum(entry.get("expanded_bytes", entry["bytes"]) for entry in header["roots"].values())
        if (free := shutil.disk_usage(next(p for p in (tree, *tree.parents) if p.exists())).free) < need + (16 << 30):
            stamp(f"compile caches NOT RESTORED: {free / 2**30:.0f} GiB free for {need / 2**30:.1f} GiB; every "
                  "compile is built (as v7)")
            return
        t0, total, expanded, skipped = time.monotonic(), 0, 0, []
        for name, entry in header["roots"].items():
            if name.startswith("tree/"):  # made by a stage, so not there yet
                destination = tree / "data/cache" / name.removeprefix("tree/")
            elif (destination := roots.get(name)) is None:  # this run caches it inside another root
                skipped.append(name)
                continue
            staging = destination.with_name(f".{destination.name}.restoring")
            shutil.rmtree(staging, ignore_errors=True)
            staging.parent.mkdir(parents=True, exist_ok=True)
            unpack(root / entry["archive"], entry["sha256"], staging, entry.get("codec", "tar"))
            destination.mkdir(parents=True, exist_ok=True)
            merge(staging, destination)
            shutil.rmtree(staging)
            staging = None
            total += entry["bytes"]
            expanded += entry.get("expanded_bytes", entry["bytes"])
        stamp(f"compile caches LOADED: {total / 1e6:.0f} MB in {time.monotonic() - t0:.0f} s "
              f"({expanded / 1e6:.0f} MB expanded tar; {', '.join(n for n in header['roots'] if n not in skipped)}; "
              f"no root here for {skipped}), harvested "
              f"by kernel {header['kernel'][:8]}; a compile whose key they hold is read, not built")
    except Exception as error:  # noqa: BLE001 - a cache only saves time; the run compiles what it lacks
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        stamp(f"compile caches FAILED ({type(error).__name__}: {error}); what they did not restore is built")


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


QUALIFY_WAIT_S = 900  # the lane's wait for a copy still reading the mount (the isomers': about 120 s on Kaggle)


def qualify_on_lane(rerun: bool) -> None:
    """`qualify` on the lane, the run's last mount read. The rerun has none to make; a commit run whose lane a copy
    still holds after `QUALIFY_WAIT_S` (a stalled mount read) skips it: the submission stands either way."""
    if rerun:
        return
    try:
        with LANE.held("qualification", timeout=QUALIFY_WAIT_S):
            qualify(rerun)
    except TimeoutError as error:
        stamp(f"T4 serving qualification skipped: {error}; the submission stands")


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


def main() -> None:
    sys.addaudithook(LANE.audit)
    with LANE.held("setup"):
        setup = _setup()
    _serve(*setup)


def _setup() -> tuple:
    """Everything the run reads of the mount before its stages start, on the lane: the bundles the stages read copied
    to local disk (`localize`; the assets' models left out when the overlay brings its own), the runtime installed,
    the compile caches restored and the inverse catalogue's pin read."""
    test = find("test.parquet")
    assets, overlay, writer = (find(name).parent for name in ("casmi-assets.json", "casmi-overlay.json", "casmi-writer.json"))
    optional = {name: find(marker, required=False) for name, marker in (
        ("check", "casmi-ranked.json"), ("compiler", "casmi-writer-compiler.json"), ("probe", "casmi-probe.json"),
        ("token", TOKEN_PROBE), ("marker", MARKER))}
    own_models = (overlay / "data/models").exists()
    local = localize({"competition": test.parent, "assets": assets, "overlay": overlay, "writer": writer,
                      **{name: path.parent for name, path in optional.items() if path is not None}},
                     skip={"assets": ("data/models/",) if own_models else ()},
                     only={"competition": (test.name, "sample_submission.csv")})
    test, assets, overlay, writer = (local["competition"] / test.name, local["assets"], local["overlay"], local["writer"])
    check, archive, marker, token, marked = (None if optional[name] is None else local[name] / optional[name].name
                                             for name in ("check", "compiler", "probe", "token", "marker"))
    probe = None if marker is None else json.loads(marker.read_text())["probe"]
    if (probe is not None or token is not None) and check is not None:
        raise ValueError("a probe cuts a submission; a writer-stage check writes none")
    verify(writer)
    wheels = sorted(glob.glob(f"{assets}/wheels/*.whl"))
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True)
    runtime = install_runtime()
    restore_compile_caches(runtime, TREE)
    w1_header = json.loads((overlay / "casmi-overlay.json").read_text())
    catalogue_env = inverse_catalogue_env(w1_header, overlay, assets)
    isomers = find(ISOMERS, required=False)  # copied later, on the lane, by `mount_isomers`
    return (test, assets, overlay, writer, check, archive, probe, token, marked is not None, own_models, runtime,
            w1_header, catalogue_env, isomers)


def _serve(test, assets, overlay, writer, check, archive, probe, token, marked, own_models, runtime, w1_header,
           catalogue_env, isomers_marker) -> None:
    header = json.loads((writer / "casmi-writer.json").read_text())
    # W1's tree, as its own kernel laid it out: the overlay's source, the assets' data under the overlay's models.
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
    # The writer's source beside W1's, copied so that its compiled caches have somewhere to go. Its modules find their
    # data from their own location (`casmi.cache.ROOT`, two levels up), so beside W1's `src` that is W1's tree: one
    # molecule cache and drawn-graph store for W1, omni and the writer, and F0 reads the records omni made in place.
    source = TREE / "src-writer"
    shutil.copytree(writer / "src", source)
    rerun = bool(os.environ.get(RERUN))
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

    def run(*args: object, path: Path = TREE / "src", module: bool = True, extra_env: dict | None = None,
            mounted: bool = False) -> None:
        """A stage, in its own interpreter; one handed a mount path is logged unless it holds the lane (`mounted`)."""
        print("+", *args, flush=True)
        if not mounted and (strays := unlocalized(TREE / "nonexistent", [*map(str, args), *(extra_env or {}).values(), *writer_env.values()])):
            stamp(f"MOUNT: a stage given mount paths, read behind the lane: {strays}")
        subprocess.run([sys.executable, *(["-m"] if module else []), *map(str, args)], check=True, cwd=TREE,
                       env={**os.environ, **writer_env, **(extra_env or {}), "PYTHONPATH": str(path)})

    sample = test.parent / "sample_submission.csv"
    out = WORK / "submission.csv"
    full, domains = (False, {}) if token is None else token_env(token, w1_header)
    if check is not None or (token is not None and not full):
        # A writer-stage check or an inverse-only token probe: diagnostics, which fail as they fail.
        diagnostic(header, test, rerun, check, keep, writer, source, compiler, work, workers, domains, catalogue_env,
                   sample, out, run)
        return
    ledger = TREE / "ledger.jsonl"
    ledger.unlink(missing_ok=True)
    writer_env[LEDGER] = str(ledger)
    isomers = None
    try:
        # The catalogues are copied beside the early stages: the inverse catalogue's mirror first (the pipeline waits
        # for it), then the guided seeds' (read hours later).
        if strays := unlocalized(TREE):
            stamp(f"MOUNT: {len(strays)} links into the mount under the tree, read behind the lane: {strays[:5]}")
        hardened = harden(test, TREE / "hardened/test.parquet")
        serving_test = commit_subset(header, hardened, rerun, check)
        mirroring, catalogue = start_mirror(catalogue_env, serving_test, TREE)
        isomers = mount_isomers(TREE, isomers_marker, after=mirroring)
        run("casmi.data.test_set", "--src", serving_test)
        stamp("test set converted")
        mount_entropy_reference(w1_header, overlay, assets, TREE)
        if mirroring is not None:
            mirroring.join()
        run(writer / "w1.py", "--release", writer, "--source", source, "--test", TREE / "data/test", "--work", work,
            "--workers", workers, *([] if probe is None else ["--probe", probe]),
            *([] if rerun else ["--keep", keep]), "--", "--mode", mode, "--sample", sample,
            "--workers", workers, "--out", out, module=False,
            extra_env={**catalogue, **domains})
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
    if not rerun:  # a commit run's output is kept; the rerun's is not
        harvest_compile_caches(runtime, TREE, WORK / COMPILE_OUT)
    qualify_on_lane(rerun)
    if LANE.strays:
        stamp(f"MOUNT: {len(LANE.strays)} mount reads outside the lane: {sorted(set(LANE.strays))[:5]}")
    stamp("mount lane: " + ", ".join(f"{what} {t1 - t0:.0f} s" for what, t0, t1 in LANE.spans))
    if report["fell_back"] and not rerun:
        raise SystemExit(f"a commit run fell back ({report['fell_back']}): its submission is not the release's")


def diagnostic(header, test, rerun, check, keep, writer, source, compiler, work, workers, domains, catalogue_env,
               sample, out, run) -> None:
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
    # The probe mirrors nothing: its inverse reads the pinned catalogue on the mount, so it holds the lane throughout.
    with LANE.held("inverse on the mounted catalogue") if catalogue_env else contextlib.nullcontext():
        run("casmi.submit", "--test", TREE / "data/test", "--mode", "inverse", "--sample", sample, "--workers", workers,
            "--work", TREE / "data/test/work", "--out", out, extra_env={**catalogue_env, **domains}, mounted=True)
    stamp("submission written (token probe)")
    qualify_on_lane(rerun)


if __name__ == "__main__":
    main()
