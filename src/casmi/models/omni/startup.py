"""CPU-staged Omni training: the plan, every training step collated and stored (`Steps`), and the readers' warmup
batches, under a key binding the recipe, the source that makes them and the input files (`binding`).

Every run's plan, staged or not, also comes from `PlanStore`: built once per input snapshot and source, and per value
of the configuration fields its build read (`recording`), so the sibling arms of a ladder (other model fields, the
same data recipe) and every rerun load it instead of building it again (49 s of omnirow-c's 68 s startup)."""
from __future__ import annotations

import ast
import contextlib
import fcntl
import functools
import hashlib
import importlib
import inspect
import json
import os
import shutil
import time
from dataclasses import asdict, fields
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import torch
from torch.utils.data import IterableDataset, get_worker_info

from casmi import receipt
from casmi.cache import ROOT, locked
from casmi.e2s import ktrain
from casmi.omni import data as odata
from casmi.omni.contracts import OmniShape
from casmi.spectra import CORPUS

# `PlanStore`'s default root: beside the other cross-run caches (the suite points CASMI_CACHE_ROOT at its own).
PLANS = Path(os.environ.get("CASMI_CACHE_ROOT") or ROOT / "data/cache") / "omni-plans"


def file_identity(path: Path) -> list[int]:
    return receipt.file_identity(path)


def file_tree(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    seen, files = set(), []
    for root, dirs, names in os.walk(path, followlinks=True):
        resolved = Path(root).resolve()
        if resolved in seen:
            dirs[:] = []
            continue
        seen.add(resolved)
        dirs.sort()
        files.extend(Path(root) / name for name in sorted(names))
    return files


PACKAGE = Path(__file__).resolve().parents[2]  # src/casmi
# What makes a plan and its steps: the plan builder and the collators (`casmi.omni.data`) and this module (the steps'
# packing and codec), each with every casmi module it imports (`source_closure`); and, of the trainer, only the code
# between the configuration and those (`GLUE`, by source). Not the model, the trainer's loop, the reads or the
# evaluation, which lines edit all the time: an edit there no longer re-prepares every arm (8 min each). What a
# dependency missing here would cost is a stale store, and no test can show none is: the byte-for-byte test of stored
# steps against live collation (`tests/models/test_omni_data.py`) runs both from the same code. The closure is read off the
# imports; the glue is every trainer object between the configuration and the stored bytes (reviewed by hand: the
# rest of what `GLUE`'s code names only validates or holds configuration).
# `casmi.omni.acquire`: the collators apply it (`training_collates` hands them an `Acquire`) with no import of it.
SEEDS = ("casmi.omni.data", "casmi.omni.startup", "casmi.omni.acquire")
GLUE = ("casmi.omni.train:OConfig", "casmi.omni.train:inputs", "casmi.omni.train:training_lists",
        "casmi.omni.train:training_collates", "casmi.omni.train:prepare_startup")


def _module_file(name: str) -> Path | None:
    """The source file of casmi module `name` (its __init__.py for a package), or None if there is none."""
    path = PACKAGE.parent.joinpath(*name.split("."))
    for file in (path / "__init__.py", path.with_suffix(".py")):
        if file.is_file():
            return file
    return None


def _imports(name: str, file: Path) -> set[str]:
    """The casmi modules module `name` (at `file`) imports, its statements inside functions too, with the packages
    each import runs on the way (their __init__.py). `from m import x` counts m.x where x is a module. Parsed once
    per version of the file in a process (`_parsed_imports`: keyed by its size and mtime, so an edit is read)."""
    st = file.stat()
    return set(_parsed_imports(name, str(file), st.st_size, st.st_mtime_ns))


@functools.cache
def _parsed_imports(name: str, path: str, size: int, mtime_ns: int) -> frozenset[str]:
    file = Path(path)
    package = name if file.name == "__init__.py" else name.rpartition(".")[0]
    found = set()
    for node in ast.walk(ast.parse(file.read_bytes(), str(file))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[: len(parts) - node.level + 1] + ([node.module] if node.module else []))
            found.add(base)
            found.update(f"{base}.{alias.name}" for alias in node.names)
    out = set()
    for module in found:
        parts = module.split(".")
        if parts[0] == "casmi" and _module_file(module):
            out.update(".".join(parts[:k]) for k in range(1, len(parts) + 1) if _module_file(".".join(parts[:k])))
    return frozenset(out)


def source_closure(seeds=SEEDS) -> dict[str, str]:
    """{source file relative to the package: digest} of the `seeds` modules and every casmi module they import,
    however deep: a static walk of their import statements, conservative (an import that a branch never takes still
    counts). What only a dynamic import (`importlib`) reaches is not seen; nothing on this path imports so."""
    seen, todo = set(), list(seeds)
    while todo:
        if (name := todo.pop()) in seen:
            continue
        seen.add(name)
        todo.extend(_imports(name, _module_file(name)))
    files = sorted({_module_file(name) for name in seen})
    return {file.relative_to(PACKAGE).as_posix(): receipt.file_digest(file) for file in files}


def glue_source(glue=GLUE) -> dict[str, str]:
    """{"module:name": digest of its source} of the `glue` objects."""
    out = {}
    for ref in glue:
        module, _, name = ref.partition(":")
        obj = getattr(importlib.import_module(module), name)
        out[ref] = hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()
    return out


def package_source() -> dict[str, str]:
    """{source file relative to the package: digest} of every module of the package: what the readers' warmup
    batches are bound to (the readers' layouts live with the trainer; they restage in seconds)."""
    return {p.relative_to(PACKAGE).as_posix(): receipt.file_digest(p) for p in sorted(PACKAGE.rglob("*.py"))}


def binding(cfg, setting_files: bool = True) -> dict:
    # Model and data files are immutable input snapshots. Inode and ctime also detect a replacement
    # or rewrite with matching size and mtime, without scanning multi-GB inputs inside a lease.
    paths = [Path(cfg.groups), cfg.edges_path(), Path(cfg.fwd)]
    if getattr(cfg, "sealed_fit", ""):
        paths += [Path(cfg.sel) / "s2.parquet", Path(cfg.sealed_fit)]
    else:
        paths += [Path(cfg.sel), *cfg.read_edges()]
    if cfg.mined:
        paths.append(Path(cfg.mined))
    if cfg.pin_shapes:
        paths.append(Path(cfg.pin_shapes))
    if cfg.acquire:  # stored steps hold its variants: its curves and the target's file, by content
        paths.append(Path(cfg.acquire))
        if cfg.acquire_target:
            paths.append(Path(cfg.acquire_target.partition(":")[0]))
    if names := getattr(cfg, "exclude", ""):
        from casmi.data import held_panels

        paths += [held_panels.CORPUS / "spectra_store/meta.parquet", held_panels.CORPUS / "structures.parquet"]
        for name in filter(None, names.split(",")):
            held = held_panels.PANELS[name]
            for field in ("corpus", "scans", "keys", "scaffolds", "identity_formulas"):
                paths += [table for table, _ in getattr(held, field)]
            if held.manifest:
                paths.append(held.manifest[0])
            if held.scaffolds:
                paths.append(held_panels.SCAFFOLDS[0])
    if cfg.lattice:
        paths += [*cfg.lattice_paths(), Path(cfg.lattice_dir) / "edges.json"]
    elif cfg.emission == "kinetics":
        paths += [Path(cfg.edges_dir) / "count.json", CORPUS / "spectra_store/adducts.txt"]
    else:
        paths.append(Path(cfg.base_dir) / "prepare.json")
    peak_off = CORPUS / "spectra_store/peak_off.npy"
    if peak_off.exists():
        paths.append(peak_off)
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"missing bound Omni startup input: {path}")
    config = asdict(cfg)
    # What no staged input depends on: where and how long a run goes, its loader, the full reads' fp32 agreement
    # pass (the staged reader batches hold both precisions' buffers: `train.prepare_startup`) and which steps the cull
    # reads at (`cull_reads`: the read sets and their batches are the same).
    for key in (
        "resume", "stop_after", "run_dir", "workers", "checkpoint_every", "fp32_reads", "cull_reads",
        "ce_missing", "frag_layers", "frag_cascade",
    ):
        config.pop(key, None)
    # Any other setting naming a file by a path is an input too (a table of members to hold or boost, say): bound by
    # its identity, not only its path, so a rewrite in place serves a fresh plan without each such option listed
    # here. Path-like values alone (a separator in them): a bare word ("default", "mle") is a choice, whatever file
    # of that name the working directory holds. A setting naming a directory is listed above, or bound by path.
    # (`setting_files` False: left to the caller, `PlanStore`, which binds those of the fields its build read.)
    if setting_files:
        paths += [Path(v) for v in config.values() if isinstance(v, str) and os.sep in v and Path(v).is_file()]
    data = {str(path.resolve()): file_identity(path) for root in paths for path in file_tree(root)}
    return json.loads(json.dumps({"format": 2, "config": config, "data": data, "source": source_closure(),
                                  "glue": glue_source(),
                                  "versions": {name: version(name) for name in ("numpy", "polars", "torch", "numba")}},
                                 sort_keys=True))


def _digest(source: dict | None) -> str | None:
    return None if source is None else hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()


def save_plan(plan: odata.OmniPlan, stage: Path) -> dict:
    """Writes `plan`'s arrays to `stage`/plan.npz; returns the rest of it and the payload's digest (`load_plan`'s)."""
    arrays, record = {}, {}
    for name in ("nll", "rank"):
        stream = getattr(plan, name)
        record[name] = type(stream).__name__ if stream is not None else None
        if stream is not None:
            arrays.update({f"{name}.{f.name}": getattr(stream, f.name) for f in fields(stream)
                           if getattr(stream, f.name) is not None})
    for name in ("comb_bucket", "negatives"):
        if (array := getattr(plan, name)) is not None:
            arrays[name] = array
    record.update(nll_shape=asdict(plan.nll_shape) if plan.nll_shape is not None else None,
                  comb_shapes=[asdict(shape) for shape in plan.comb_shapes])
    record.update({name: getattr(plan, name)
                   for name in ("steps_per_epoch", "nll_per_batch", "units_per_batch", "info", "units")})
    np.savez(stage / "plan.npz", **arrays)
    return {"record": record, "plan": receipt.file_digest(stage / "plan.npz")}


def load_plan(path: Path, meta: dict) -> odata.OmniPlan:
    """The plan `save_plan` wrote to `path`, `meta` its return; refused if the payload is not the one written."""
    plan = path / "plan.npz"
    if receipt.file_digest(plan) != meta["plan"]:
        raise ValueError("Omni startup plan payload changed")
    record = meta["record"]
    kind = {"Stream": ktrain.Stream, "UnitStream": odata.UnitStream}
    with np.load(plan, allow_pickle=False) as arrays:
        def stream(name):
            tag = record[name]
            if tag is None:
                return None
            stream_type = kind[tag]
            return stream_type(**{f.name: arrays[f"{name}.{f.name}"] for f in fields(stream_type)
                                  if f.name != "matched" or f"{name}.matched" in arrays})

        return odata.OmniPlan(
            nll=stream("nll"), rank=stream("rank"),
            nll_shape=OmniShape(**record["nll_shape"]) if record["nll_shape"] else None,
            comb_shapes=tuple(OmniShape(**shape) for shape in record["comb_shapes"]),
            comb_bucket=arrays.get("comb_bucket"),
            negatives=arrays.get("negatives"),
            **{name: record[name] for name in ("steps_per_epoch", "nll_per_batch", "units_per_batch", "info", "units")},
        )


def recording(cfg):
    """A view of dataclass `cfg` that reads as it does, and the set of the names of the fields read on it: read
    directly, through its methods and properties, or on a config `dataclasses.replace` derives from it (which reads
    every field it copies). What a build read is what its result can depend on."""
    names, seen = {f.name for f in fields(cfg)}, set()

    class Recorded(type(cfg)):
        def __getattribute__(self, name):
            if name in names:
                seen.add(name)
            return super().__getattribute__(name)

        def __reduce__(self):  # another process (a loader worker) gets the plain config: its reads are not this build's
            return _plain, (type(cfg), dict(object.__getattribute__(self, "__dict__")))

    view = object.__new__(Recorded)
    view.__dict__.update(cfg.__dict__)
    return view, seen


def _plain(cls, state: dict):
    cfg = object.__new__(cls)
    cfg.__dict__.update(state)
    return cfg


_ABSENT = object()  # a field an entry lists that this config no longer has: never equal to its value


def _jsonable(value):
    return value if value is _ABSENT else json.loads(json.dumps(value))


class PlanStore:
    """Plans by what makes them: under `root`, one directory per binding less its config (the input files'
    identities, the plan source, the library versions: `binding`), and in it one entry per plan built, keyed by the
    values of the config fields that build read (`recording`). A build reads a field or it cannot depend on it, so
    a config agreeing with an entry on every field it lists would build the same plan: it loads that entry. Builds
    and lookups under one binding serialise (siblings queued together build once). An entry unused for `KEEP`
    seconds is deleted when another is stored (each about 20 MB at omnirow-c's size).

    `view` is the config as the build must read it: everything that feeds the plan (the training lists, say) reads
    `view`, from the store's construction on, so its reads are the entry's fields."""

    KEEP = 14 * 86400

    def __init__(self, root: Path, cfg):
        self.cfg, self.root = cfg, root
        self.binding = self._binding()
        self.path = root / hashlib.sha256(json.dumps(self.binding, sort_keys=True).encode()).hexdigest()[:32]
        self.view, self.seen = recording(cfg)

    def _binding(self) -> dict:
        return {k: v for k, v in binding(self.cfg, setting_files=False).items() if k != "config"}

    def _value(self, k: str):
        """Field `k` as an entry records it: its value, and for a setting naming a file (`binding`'s rule) the
        file's identity too, so a file rewritten in place builds afresh while siblings naming files the build never
        reads (`--init`, say) still share."""
        v = _jsonable(getattr(self.cfg, k, _ABSENT))
        if isinstance(v, str) and os.sep in v and Path(v).is_file():
            return {"path": v, "file": file_identity(Path(v))}
        return v

    def plan(self, build, log=None) -> odata.OmniPlan:
        """The stored plan this config would build, else `build()`'s (reading `view`), stored. An entry whose
        payload no longer matches its manifest is deleted and rebuilt; a plan whose inputs changed while it was
        built serves this run (as a build without the store would) but is not stored."""
        say = log or (lambda m: None)
        start = time.perf_counter()
        with locked(self.path.with_suffix(".lock")):
            for manifest in sorted(self.path.glob("*/manifest.json")):
                meta = json.loads(manifest.read_text())
                if meta["binding"] == self.binding and all(self._value(k) == v for k, v in meta["fields"].items()):
                    try:
                        plan = load_plan(manifest.parent, meta)
                    except ValueError as e:
                        say(f"plan store: {manifest.parent.relative_to(self.root)} refused ({e}): rebuilt")
                        shutil.rmtree(manifest.parent)
                        break
                    os.utime(manifest)
                    say(f"plan store: {manifest.parent.relative_to(self.root)}, load {time.perf_counter() - start:.1f}s")
                    return plan
            plan = build()
            got = {k: self._value(k) for k in sorted(self.seen)}
            if self._binding() != self.binding or got != {k: self._value(k) for k in sorted(self.seen)}:
                say("plan store: inputs changed while the plan was built: served, not stored")
                return plan
            key = hashlib.sha256(json.dumps(got, sort_keys=True).encode()).hexdigest()[:32]
            self.path.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".plan-", dir=self.path) as temp:
                stage = Path(temp)
                meta = save_plan(plan, stage)
                receipt.write(stage / "manifest.json", {"binding": self.binding, "fields": got} | meta)
                if (self.path / key).exists():  # the same fields' entry (a NaN field never matches): replaced
                    shutil.rmtree(self.path / key)
                stage.rename(self.path / key)
            self.prune()
            say(f"plan store: built {self.path.name}/{key} on {len(got)} fields in {time.perf_counter() - start:.1f}s")
            return plan

    def prune(self) -> None:
        """Deletes the entries unused for `KEEP` seconds: this binding's (its lock held) and, under their locks, the
        others' (one busy now is skipped: it is in use)."""
        cutoff = time.time() - self.KEEP
        for base in [p for p in self.root.iterdir() if p.is_dir()]:
            with contextlib.ExitStack() as held:
                if base != self.path:
                    lock = held.enter_context(open(base.with_suffix(".lock"), "a"))
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                for manifest in base.glob("*/manifest.json"):
                    if manifest.stat().st_mtime < cutoff:
                        shutil.rmtree(manifest.parent, ignore_errors=True)


class Cache:
    def __init__(self, root: Path, cfg):
        self.binding = binding(cfg)
        key = hashlib.sha256(json.dumps(self.binding, sort_keys=True).encode()).hexdigest()
        self.path = root / key

    def load_plan(self) -> odata.OmniPlan:
        meta = json.loads((self.path / "manifest.json").read_text())
        if meta["binding"] != self.binding:
            raise ValueError("Omni startup plan has a different recipe, source or input snapshot")
        return load_plan(self.path, meta)

    def ensure_plan(self, cfg, build) -> odata.OmniPlan:
        with locked(self.path.with_suffix(".lock")):
            if self.path.exists():
                return self.load_plan()
            plan = build()
            with TemporaryDirectory(prefix=".plan-", dir=self.path.parent) as temp:
                stage = Path(temp)
                meta = save_plan(plan, stage)
                if binding(cfg) != self.binding:
                    raise ValueError("Omni startup inputs changed while fitting the plan")
                receipt.write(stage / "manifest.json", {"binding": self.binding} | meta)
                stage.rename(self.path)
            return plan

    def _group(self, group: str, source: dict | None) -> Path:
        """Where group `group` bound to `source` is staged: a directory of its own per source, so a prepare under
        edited source never touches the group a live trainer reads lazily (`Warmup.load`)."""
        return self.path / (group if source is None else f"{group}-{_digest(source)[:16]}")

    def save_batches(self, group: str, make_batches, cfg, source: dict | None = None) -> None:
        """Group `group`'s warmup batches, (name, buffer) from `make_batches()`, staged once, bound to `source` (a
        digest map, `package_source`'s say; None: the plan's own binding alone): other source stages its own."""
        path = self._group(group, source)
        with locked(path.with_suffix(".lock")):
            if path.exists():
                self.open_batches(group, source)
                return
            with TemporaryDirectory(prefix=".warm-", dir=self.path) as temp:
                stage = Path(temp)
                records = {}
                for name, buf in make_batches():
                    file = stage / f"{name}.npy"
                    np.save(file, buf.numpy(), allow_pickle=False)
                    records[name] = {"digest": receipt.file_digest(file), "identity": file_identity(file)}
                if binding(cfg) != self.binding:
                    raise ValueError("Omni startup inputs changed while packing warmup batches")
                receipt.write(stage / "manifest.json", {"plan_key": self.path.name, "group": group, "batches": records,
                                                        "source": _digest(source)})
                stage.rename(path)

    def save_steps(self, cursor: int, make_steps, cfg, plan, sized, stop: int | None = None) -> Steps:
        """Steps [cursor, stop) of `plan` stored once (`Steps`), from `make_steps()`: (step, bucket, nbytes,
        compressed buffer) in step order. A store that already holds them (one from this cursor, or an earlier one a
        resume reads on in) is opened, not packed again. `cfg` is the configuration the cache binds, `sized` the run's
        (`OConfig.sized`, which `Steps.check` reads). A short explicit stop stages a profile window on the full plan.
        """
        path = self.path / (f"steps-{cursor}" if stop is None else f"steps-{cursor}-{stop}")
        with locked(self.path / "steps.lock"):  # one packer a plan: the staging it finds is a dead one's
            try:
                held = self.open_steps(cursor, stop=stop)
                held.check(plan, sized, stop=stop)
                return held
            except FileNotFoundError:
                pass
            for stale in self.path.glob(".steps-*"):
                shutil.rmtree(stale)
            with TemporaryDirectory(prefix=".steps-", dir=self.path) as temp:
                stage = Path(temp)
                steps, buckets, sizes, offsets = [], [], [], [0]
                with open(stage / "steps.bin", "wb") as f:
                    for step, bucket, nbytes, blob in make_steps():
                        if step != cursor + len(steps):
                            raise ValueError(f"step {step} arrived where {cursor + len(steps)} was due")
                        f.write(blob)
                        steps.append(step), buckets.append(bucket), sizes.append(nbytes)
                        offsets.append(offsets[-1] + len(blob))
                    f.flush()
                    os.fsync(f.fileno())
                np.savez(stage / "index.npz", offsets=np.asarray(offsets, np.int64),
                         bucket=np.asarray(buckets, np.int64), nbytes=np.asarray(sizes, np.int64))
                if binding(cfg) != self.binding:
                    raise ValueError("Omni startup inputs changed while storing the steps")
                receipt.write(stage / "manifest.json", {
                    "plan_key": self.path.name, "first": cursor, "stop": cursor + len(steps), "codec": list(STEP_CODEC),
                    "identity": {name: file_identity(stage / name) for name in ("steps.bin", "index.npz")}})
                stage.rename(path)
            stored = self.open_steps(cursor, stop=stop)
            stored.check(plan, sized, stop=stop)
            return stored

    def open_steps(self, cursor: int, *, stop: int | None = None) -> Steps:
        """Read an exact profiling window if present, else a full store starting at or before the cursor."""
        path = self.path / f"steps-{cursor}-{stop}"
        if stop is None or not path.is_dir():
            firsts = (p.name.removeprefix("steps-") for p in self.path.glob("steps-*") if p.is_dir())
            held = [int(first) for first in firsts if first.isdecimal() and int(first) <= cursor]
            if not held:
                raise FileNotFoundError(f"no Omni step store in {self.path} starts at or before step {cursor}; "
                                        "run prepare-startup for this cursor")
            path = self.path / f"steps-{max(held)}"
        meta = json.loads((path / "manifest.json").read_text())
        if meta["plan_key"] != self.path.name or meta["codec"] != list(STEP_CODEC):
            raise ValueError(f"Omni step store {path} belongs to a different plan or codec")
        for name, identity in meta["identity"].items():
            if file_identity(path / name) != identity:
                raise ValueError(f"Omni step store changed: {path / name}")
        with np.load(path / "index.npz", allow_pickle=False) as index:
            return Steps(path, meta["first"], meta["stop"], index["offsets"], index["bucket"], index["nbytes"])

    def open_batches(self, group: str, source: dict | None = None) -> Warmup:
        """Group `group`'s staged warmup batches, checked against the plan and against `source` (`save_batches`)."""
        path = self._group(group, source)
        try:
            meta = json.loads((path / "manifest.json").read_text())
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"missing Omni startup group {path}; run prepare-startup for this cursor and "
                                    "source") from exc
        if meta["plan_key"] != self.path.name or meta["group"] != group:
            raise ValueError("Omni warmup cache belongs to a different plan, graph group or resume cursor")
        if meta.get("source") != _digest(source):
            raise ValueError(f"Omni warmup group {path} was staged by other source")
        warmup = Warmup(path, meta["batches"])
        for name in warmup.records:
            warmup.check_file(name)
        return warmup


class Warmup:
    def __init__(self, path: Path, records: dict):
        self.path, self.records = path, records

    def check_file(self, name: str) -> Path:
        file = self.path / f"{name}.npy"
        if file_identity(file) != self.records[name]["identity"]:
            raise ValueError(f"Omni warmup batch changed: {file}")
        return file

    def load(self, name: str, nbytes: int) -> torch.Tensor:
        file = self.check_file(name)
        data = np.load(file, mmap_mode="c", allow_pickle=False)
        if data.shape != (nbytes,) or data.dtype != np.uint8:
            raise ValueError(f"Omni warmup batch has the wrong static buffer: {file}")
        return torch.from_numpy(data)


# zstd at level 1 over LZ4: on npchem's control steps (24 MB buffers, a host at load ~110, one thread at nice 19),
# 2.0 MB a step against 3.8 MB and 11 ms (p90 26) decompressed against 5 ms (p90 14), at 85 ms a training step: half
# the disk and page cache for a cost one loader worker hides (data/tmp/omni2_20261121/loader/codec.json).
STEP_CODEC = ("zstd", 1)


def step_codec() -> pa.Codec:
    return pa.Codec(*STEP_CODEC)


class PackedSteps(odata.OmniStepBatches):
    """`odata.OmniStepBatches` (its order, workers and read-ahead), each step collated into a zeroed buffer
    (`odata.fresh`: the padding past each field's count is zeros, not a previous step's bytes, so a step's buffer is
    one value) and compressed whole, for `Cache.save_steps`."""

    def __iter__(self):
        codec = step_codec()
        for s, b, buf in super().__iter__():
            yield s, b, buf.nbytes, codec.compress(buf, asbytes=True)

    def collate(self, s: int, b: int, batches: tuple) -> np.ndarray:
        buf = odata.fresh(self.collates[b].nbytes)
        self.collates[b](*batches, out=buf, step=s)
        return buf


class Steps:
    """A run's training steps [first, stop), each collated once on CPU (`prepare-startup`, `PackedSteps`) and stored
    compressed in step order (steps.bin, offsets in index.npz): a step is one sequential read and one decompression
    (~11 ms a 24 MB buffer on one loaded core) rather than the collation's gathers from a molecule store larger than the page cache
    (~0.4 s a step under load, most of it blocked on reads). Byte for byte what the collators make (`fresh`)."""

    def __init__(self, path: Path, first: int, stop: int, offsets: np.ndarray, bucket: np.ndarray, nbytes: np.ndarray):
        self.path, self.first, self.stop = path, first, stop
        self.offsets, self.bucket, self.nbytes = offsets, bucket, nbytes
        self._map = None

    def __getstate__(self):  # a loader worker maps the file itself
        return self.__dict__ | {"_map": None}

    def check(self, plan, cfg, *, stop: int | None = None) -> None:
        """The store's index must cover the requested steps and match the plan's buckets."""
        required = cfg.steps if stop is None else stop
        if not self.first < required <= self.stop <= cfg.steps or (stop is None and self.stop != cfg.steps):
            raise ValueError(f"Omni step store {self.path} does not hold the plan's steps [{self.first}, {required})")
        intervals = ((b, min(e, self.stop), with_rank) for _, b, e, with_rank in phases(cfg, self.first))
        want = [plan.comb_bucket[b:e] if with_rank else np.zeros(e - b, np.int64)
                for b, e, with_rank in intervals if b < e]
        if not np.array_equal(self.bucket, np.concatenate(want)):
            raise ValueError(f"Omni step store {self.path} is indexed by different plan buckets")

    def load(self, s: int, nbytes: int) -> torch.Tensor:
        """Step s's buffer, which must be `nbytes` long (its shape's)."""
        if not self.first <= s < self.stop:
            raise IndexError(f"step {s} is outside the stored steps [{self.first}, {self.stop})")
        i = s - self.first
        if self.nbytes[i] != nbytes:
            raise ValueError(f"stored step {s} has {self.nbytes[i]} bytes where its shape has {nbytes}")
        if self._map is None:
            self._map = np.memmap(self.path / "steps.bin", np.uint8, "r")
        blob = self._map[self.offsets[i]:self.offsets[i + 1]]
        out = step_codec().decompress(blob, int(nbytes), asbytes=False)
        return torch.from_numpy(np.frombuffer(out, np.uint8))

    def batches(self, start: int, stop: int, nbytes: list[int]) -> StoredSteps:
        """Steps [start, stop) as `odata.OmniStepBatches` yields them, for shapes of `nbytes` (a bucket's)."""
        return StoredSteps(self, start, stop, nbytes)


class StoredSteps(IterableDataset):
    """(step, bucket, {"buf"}) for steps [start, stop) of a `Steps`, round-robin over loader workers as
    `ktrain.StepBatches`."""

    def __init__(self, steps: Steps, start: int, stop: int, nbytes: list[int]):
        self.steps, self.start, self.stop, self.nbytes = steps, start, stop, nbytes

    def __iter__(self):
        info = get_worker_info()
        st = self.steps
        for s in range(self.start + (info.id if info else 0), self.stop, info.num_workers if info else 1):
            b = int(st.bucket[s - st.first])
            yield s, b, {"buf": st.load(s, self.nbytes[b])}


def phases(cfg, cursor: int = 0):
    return [("A", max(0, cursor), cfg.boundary, cfg.arm == "full"),
            ("B", max(cfg.boundary, cursor), cfg.steps, False)]


def checkpoint_cursor(path: Path) -> int:
    """Read the cursor on the host without paging in the weight and optimizer tensors."""
    return int(torch.load(path, weights_only=False, map_location="cpu", mmap=True)["state"]["step"])


def warm_steps(plan, start, stop, with_rank):
    buckets = plan.comb_bucket[start:stop] if with_rank else np.zeros(stop - start, np.int64)
    for bucket in np.unique(buckets).tolist():
        yield bucket, start + int(np.flatnonzero(buckets == bucket)[0])


def read_key(fp32, bucket):
    return f"reader-{int(fp32)}-{bucket}"
