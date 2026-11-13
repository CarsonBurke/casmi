"""Run a complete submission population in separately queued, resumable phases.

Execute a writable, independent clone of the staged release, with its package on
PYTHONPATH and the clone as cwd. Chemistry caches write inside that runtime tree;
retain the pristine published release separately for upload and kernel admission.
Raw evidence is scored in bounded row/acquisition shards, then combined before
any query-relative ranking. Analog search runs once for all queries.
Only completed phases with identical inputs and outputs are reused. This checks
deployment execution and CSV integrity; it computes no accuracy or truth labels.

The population is the sample submission's: the 400 visible test molecules, or held-out
eval queries converted to the test format, run with `--exclusions` so each sees the hidden
test's condition (`casmi.exclusions`). Without exclusions every phase is the Kaggle path.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath

import numpy as np
import polars as pl

import casmi
from casmi import submit
from casmi.cache import locked
from casmi.exclusions import Exclusions
from casmi.ranker_artifact import MANIFEST
from casmi.receipt import file_digest, write

PHASES = {
    "prepare": (),
    "analog-search": ("prepare",),
    "base-plan": ("prepare",),
    "base-evidence-shard": ("prepare", "base-plan", "analog-search"),
    "base-evidence": ("prepare", "base-plan", "analog-search"),
    "guided": ("prepare", "base-evidence"),
    "guided-plan": ("guided",),
    "guided-evidence-shard": ("guided", "guided-plan", "analog-search"),
    "guided-evidence": ("base-evidence", "guided", "guided-plan", "analog-search"),
    "finalize": ("prepare", "guided", "guided-evidence"),
}
OUTPUTS = {
    "prepare": ("queries.parquet", "masses.parquet", "pool.parquet"),
    "analog-search": ("analogs.parquet",),
    "base-plan": ("plan.json",),
    "base-evidence-shard": ("evidence.parquet",),
    "base-evidence": ("evidence.parquet",),
    "guided": ("pool.parquet", "new.parquet", "references.parquet"),
    "guided-evidence": ("evidence.parquet",),
    "guided-plan": ("plan.json",),
    "guided-evidence-shard": ("evidence.parquet",),
    "finalize": ("ranked.parquet", "answers.parquet", "submission.csv"),
}
GPU_PHASES = {"base-evidence-shard", "guided-evidence-shard", "finalize"}
TEST_QUERIES, TEST_SPECTRA = 400, 1213
LEGACY_PREPARE_SOURCE = "6007a692d4ca4950c2e7d6afa55cb2b9e922e5869c74b88a9a52327e9e531501"
# Declared Stage-2 manifests of a production release, by backend (`kaggle/build_assets.py stage2_header`).
STAGE2_MANIFESTS = {"poe": {"data/models/ranker_s2/poe_artifact.json"},
                    "lightgbm": {None, f"data/models/ranker_s2/{MANIFEST}"}}
PACKAGES = ("numpy", "polars", "pyarrow", "rdkit", "torch", "numba", "lightgbm", "duckdb", "ms-entropy", "scipy")


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _files(paths: dict[str, Path]) -> dict:
    return {name: file_digest(path) for name, path in paths.items()}


def release_binding(root: Path, *, active: bool = True) -> dict:
    """Verify declared bytes and require execution of this release's package.

    Runtime chemistry caches and Python bytecode may be added beside declared
    inputs; every declared payload remains independently content checked.
    """
    root = root.resolve()
    package = root / "src/casmi"
    if active and (Path(casmi.__file__).resolve().parent != package or Path(__file__).resolve().parent != package):
        raise ValueError("execute the staged package with PYTHONPATH=<release>/src; active source is outside release")
    for name, module in list(sys.modules.items()):
        if active and (name == "casmi" or name.startswith("casmi.")):
            source = getattr(module, "__file__", None)
            if source is not None and not Path(source).resolve().is_relative_to(package):
                raise ValueError(f"active module is outside the staged package: {name}")
    manifest = _json(root / "casmi-release.json")
    if manifest.get("format") != "casmi.release.v1" or not isinstance(manifest.get("files"), dict) or not manifest["files"]:
        raise ValueError("missing or invalid completed release manifest")
    for name, receipt in manifest["files"].items():
        relative = PurePosixPath(name)
        path = root / name
        if (relative.is_absolute() or ".." in relative.parts or "\\" in name
                or relative.as_posix() != name or not path.resolve().is_relative_to(root) or path.is_symlink()):
            raise ValueError(f"unsafe release path: {name}")
        if file_digest(path) != receipt:
            raise ValueError(f"release payload changed: {name}")
    # Discovery APIs read model-directory membership as well as file bytes.
    # Only known derived cache locations may grow inside a runtime clone.
    declared = set(manifest["files"]) | {"casmi-release.json", "dataset-metadata.json"}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        cache = relative.parts[:2] == ("data", "cache")
        bytecode = (relative.parts[:2] == ("src", "casmi") and "__pycache__" in relative.parts
                    and path.suffix in {".pyc", ".nbc", ".nbi"})
        if str(relative) not in declared and not cache and not bytecode:
            raise ValueError(f"release contains undeclared input: {relative}")
    return {"root": str(root), "manifest": file_digest(root / "casmi-release.json")}


def keys_digest(keys: pl.DataFrame) -> str:
    table = keys.select("qid", "ik14").to_arrow().combine_chunks()
    digest = hashlib.sha256(table.schema.serialize())
    for batch in table.to_batches(max_chunksize=8192):
        digest.update(batch.serialize())
    return digest.hexdigest()


def plan_shards(keys: pl.DataFrame, queries: pl.DataFrame, max_rows: int, max_pairs: int) -> dict:
    """Partition every candidate row exactly once; a query may span shards.

    These bounds cover raw candidate-local scoring only. Every selected query
    always supplies its complete acquisition list, and analogs remain global.
    """
    if min(max_rows, max_pairs) < 1:
        raise ValueError("shard row and spectrum-pair budgets must be positive")
    counts = queries.select("qid", pl.col("spectra").list.len().alias("n_spectra"))
    weighted = keys.join(counts, on="qid", how="left", validate="m:1", maintain_order="left")
    if weighted["n_spectra"].null_count() or (weighted["n_spectra"] < 1).any():
        raise ValueError("every candidate query needs complete nonempty acquisitions")
    prefix = np.r_[0, weighted["n_spectra"].to_numpy().astype(np.int64).cumsum()]
    mapping = dict(queries.select("qid", "spectra").iter_rows())
    shards, start = [], 0
    while start < keys.height:
        stop = min(keys.height, start + max_rows, int(np.searchsorted(prefix, prefix[start] + max_pairs, side="right")) - 1)
        if stop <= start:
            raise ValueError("one candidate exceeds the configured spectrum-pair budget")
        part = keys.slice(start, stop - start)
        spectra = [[int(q), mapping[q]] for q in part["qid"].unique(maintain_order=True)]
        shards.append({"index": len(shards), "start": start, "stop": stop, "rows": stop - start,
                       "spectrum_pairs": int(prefix[stop] - prefix[start]), "keys_sha256": keys_digest(part),
                       "query_spectra_sha256": hashlib.sha256(json.dumps(spectra).encode()).hexdigest()})
        start = stop
    return {"rows": keys.height, "spectrum_pairs": int(prefix[-1]), "shards": shards}


def prepare_ast(path: Path) -> str:
    """Compare the precise prepare implementation, independent of whitespace."""
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Rehearsal")
    execute = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "execute")
    branch = execute.body[1]  # args = self.args; if phase == "prepare": ...
    if not isinstance(branch, ast.If) or ast.unparse(branch.test) != "phase == 'prepare'":
        raise ValueError("prepare implementation cannot be established")
    return ast.dump(branch, include_attributes=False)


def publish_phase(staging: Path, target: Path, binding: dict, execution: dict, **provenance) -> None:
    outputs = _files({name: staging / name for name in OUTPUTS[binding["phase"]]})
    for name in outputs:
        with (staging / name).open("rb") as stream:
            os.fsync(stream.fileno())
    write(staging / "complete.json", {"binding": binding, "execution_runtime": execution,
                                       "outputs": outputs, **provenance})
    for path in (staging / "complete.json", staging):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    staging.rename(target)
    fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def runtime_binding(*, gpu: bool) -> dict:
    result = {"python": platform.python_version(), "machine": platform.machine(),
              "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
              "polars_threads": pl.thread_pool_size(),
              "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
              "threads": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS")}}
    if gpu:
        import torch

        from casmi.cuda_graph import use_expandable_segments

        use_expandable_segments()
        if not torch.cuda.is_available():
            raise ValueError("this phase requires a queued CUDA job; no CPU fallback")
        result["cuda"] = {"build": torch.version.cuda, "device": torch.cuda.get_device_name(),
                          "capability": list(torch.cuda.get_device_capability())}
    return result


def begin_execution(*, gpu: bool) -> dict:
    runtime = runtime_binding(gpu=gpu)
    if gpu:
        import torch

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    return runtime


def finish_execution(runtime: dict, started: float, *, gpu: bool) -> dict:
    result = dict(runtime)
    if gpu:
        import torch

        torch.cuda.synchronize()
        result["max_memory_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result["max_memory_reserved_bytes"] = torch.cuda.max_memory_reserved()
    result["wall_seconds"] = time.monotonic() - started
    return result


def validate_population(queries: pl.DataFrame, sample: Path, spectra_count: int, held_out: bool = False) -> None:
    """The sample's complete population: without exclusions the competition's visible test (`TEST_QUERIES`
    molecules, `TEST_SPECTRA` spectra); a held-out population is defined by its sample."""
    order = pl.read_csv(sample, columns=["molecule_id"])
    if not held_out and (queries.height, spectra_count) != (TEST_QUERIES, TEST_SPECTRA):
        raise ValueError(f"rehearsal requires all {TEST_QUERIES} test queries and {TEST_SPECTRA} spectra "
                         "(a held-out population runs with --exclusions)")
    if not order.height or queries.height != order.height:
        raise ValueError(f"rehearsal requires a query for each of the {order.height} sample molecules")
    for frame, column in ((queries, "qid"), (queries, "molecule_id"), (order, "molecule_id")):
        if frame[column].null_count() or frame[column].n_unique() != frame.height:
            raise ValueError(f"population {column} must be non-null and unique")
    if set(queries["molecule_id"]) != set(order["molecule_id"]):
        raise ValueError("query molecule IDs differ from the complete sample")
    for ids in queries["spectra"].to_list():
        if (not ids or len(ids) != len(set(ids))
                or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < spectra_count for i in ids)):
            raise ValueError("invalid or repeated query acquisition IDs")
    acquisitions = [sid for ids in queries["spectra"].to_list() for sid in ids]
    if sorted(acquisitions) != list(range(spectra_count)):
        raise ValueError("query acquisition IDs must cover every stored spectrum exactly once")


def validate_submission(path: Path, sample: Path) -> None:
    table = pl.read_csv(path)
    order = pl.read_csv(sample, columns=["molecule_id"])
    if table.columns != ["molecule_id", "smiles"] or table.height != order.height:
        raise ValueError("submission must have the expected columns and one row per sample molecule")
    if not table["molecule_id"].equals(order["molecule_id"]) or table["molecule_id"].n_unique() != order.height:
        raise ValueError("submission molecule IDs/order differ from the complete sample")
    for value in table["smiles"]:
        answers = value.split(";") if value else []
        if len(answers) != submit.MAX_RANK or any(not answer.strip() for answer in answers) or len(set(answers)) != len(answers):
            raise ValueError("every rehearsal query requires exactly 25 distinct nonempty answers")


def completed_phase(path: Path, binding: dict) -> dict:
    if not (path / "complete.json").is_file():
        raise ValueError(f"phase is absent or incomplete: {path}")
    receipt = _json(path / "complete.json")
    if receipt.get("binding") != binding:
        raise ValueError(f"phase dependencies changed: {path}")
    expected = OUTPUTS[binding["phase"]]
    if set(receipt.get("outputs", {})) != set(expected) or {p.name for p in path.iterdir()} != {*expected, "complete.json"}:
        raise ValueError(f"phase output inventory changed: {path}")
    if _files({name: path / name for name in expected}) != receipt["outputs"]:
        raise ValueError(f"phase output bytes changed: {path}")
    return receipt


class Rehearsal:
    def __init__(self, args):
        self.args = args
        self.root, self.out = args.release_root.resolve(), args.out.resolve()
        if self.out.is_relative_to(self.root):
            raise ValueError("--out must be outside the immutable release")
        self.release = release_binding(self.root)
        header = _json(self.root / "casmi-assets.json")
        stage2 = header.get("stage2")
        if (not isinstance(stage2, dict) or stage2.get("backend") not in STAGE2_MANIFESTS
                or stage2.get("artifact") != "data/models/ranker_s2"
                or stage2.get("manifest") not in STAGE2_MANIFESTS[stage2["backend"]]):
            raise ValueError("rehearsal requires an explicitly declared production Stage-2 release")
        self.backend = stage2["backend"]
        if header.get("stage1_guided") != "data/models/ranker_guided":
            raise ValueError("rehearsal requires the explicitly staged W1 guided Stage-1 ranker")
        for name in ("guided_k", "guided_refs"):
            if type(header.get(name)) is not int or header[name] < 1:
                raise ValueError(f"release requires positive {name}")
        self.guided_k, self.guided_refs = header["guided_k"], header["guided_refs"]
        self.models = self.root / "data/models"
        self.inverse = submit.inverse_models(None)
        assets = stage2.get("assets", {})
        canonical = {"readout": "data/models/readout.pt", "envprior": "data/models/envprior.npz"}
        if not isinstance(assets, dict) or any(name not in canonical or path != canonical[name] for name, path in assets.items()):
            raise ValueError("invalid declared Stage-2 producer paths")
        self.readout = self.root / assets["readout"] if "readout" in assets else None
        self.envprior = self.root / assets["envprior"] if "envprior" in assets else None
        self.poe = submit.stage2_model(self.backend, self.models / "ranker_s2", self.models / "forward.pt",
                                       self.readout, self.envprior, inverse_names=self.inverse)
        paths = {"queries": args.test / "queries.parquet", "sample": args.sample}
        paths.update({f"spectra/{p.name}": p for p in sorted((args.test / "spectra_store").iterdir()) if p.is_file()})
        if args.exclusions is not None:
            paths["exclusions"] = args.exclusions
        self.inputs = {"paths": {name: str(path.resolve()) for name, path in paths.items()}, "files": _files(paths)}
        self.queries = submit.read_queries(args.test / "queries.parquet").select("qid", "molecule_id", "spectra")
        self.qstore = submit.SpectrumStore(args.test / "spectra_store")
        validate_population(self.queries, args.sample, len(self.qstore), held_out=args.exclusions is not None)
        self.exclusions = None if args.exclusions is None else Exclusions.read(args.exclusions, self.queries)
        self.config = {"ppm": args.ppm, "workers": args.workers, "top": args.top,
                       "unseen_lib": args.unseen_lib, "guided_k": self.guided_k, "guided_refs": self.guided_refs,
                       "max_rows": args.max_rows, "max_pairs": args.max_pairs}
        self.runtime = runtime_binding(gpu=False)

    def binding(self, phase: str) -> dict:
        memo = {}

        def visit(name):
            if name in memo:
                return memo[name]
            parents = {}
            for parent in PHASES[name]:
                completed_phase(self.out / parent, visit(parent))
                parents[parent] = file_digest(self.out / parent / "complete.json")
            value = {"format": "casmi.submission-rehearsal.v2", "phase": name, "release": self.release,
                     "inputs": self.inputs, "config": self.config, "runtime": self.runtime, "parents": parents}
            memo[name] = value
            if name in {"base-evidence", "guided-evidence"}:
                stage = name.removesuffix("-evidence")
                shards = {}
                for shard in self.plan(stage)["shards"]:
                    path = self.shard_path(stage, shard["index"])
                    completed_phase(path, {**visit(f"{stage}-evidence-shard"), "shard": shard})
                    shards[str(shard["index"])] = file_digest(path / "complete.json")
                value["shards"] = shards
            return value

        return visit(phase)

    def read(self, phase: str, name: str) -> pl.DataFrame:
        return pl.read_parquet(self.out / phase / f"{name}.parquet")

    def plan(self, stage: str) -> dict:
        return _json(self.out / f"{stage}-plan/plan.json")

    def shard_path(self, stage: str, index: int) -> Path:
        return self.out / f"{stage}-evidence-shards" / f"{index:05d}"

    def pool_path(self, stage: str) -> Path:
        return self.out / ("prepare/pool.parquet" if stage == "base" else "guided/new.parquet")

    def check_inputs(self) -> None:
        if (release_binding(self.root) != self.release
                or _files({name: Path(path) for name, path in self.inputs["paths"].items()}) != self.inputs["files"]):
            raise ValueError("release or test inputs changed during phase execution")

    def run_shard(self, stage: str, index: int) -> None:
        started = time.monotonic()
        phase = f"{stage}-evidence-shard"
        self.out.mkdir(parents=True, exist_ok=True)
        with locked(self.out / ".phase.lock"):
            parent_binding = self.binding(phase)
            plan = self.plan(stage)
            if not 0 <= index < len(plan["shards"]):
                raise ValueError("shard index is outside the completed plan")
            shard = plan["shards"][index]
            binding = {**parent_binding, "shard": shard}
            target = self.shard_path(stage, index)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                completed_phase(target, binding)
                print(f"reused {phase} {index}", flush=True)
                return
            rows = pl.scan_parquet(self.pool_path(stage)).slice(shard["start"], shard["rows"]).collect()
            if rows.height != shard["rows"] or keys_digest(rows) != shard["keys_sha256"]:
                raise ValueError("shard candidate keys differ from its plan")
            queries = self.queries.filter(pl.col("qid").is_in(rows["qid"].unique().implode()))
            execution = begin_execution(gpu=True)
            with tempfile.TemporaryDirectory(prefix=f".{index:05d}.", dir=target.parent) as scratch:
                staging = Path(scratch)
                evidence, _ = submit.stage1_evidence(
                    rows, queries, self.qstore, self.inverse, self.args.unseen_lib,
                    self.out / f"work/{phase}/{index:05d}", self.args.workers,
                    lambda message: print(message, flush=True), self.read("analog-search", "analogs"),
                    exclusions=self.exclusions)
                if not evidence.select("qid", "ik14").equals(rows.select("qid", "ik14")):
                    raise ValueError("raw evidence must retain every shard key in order")
                evidence.write_parquet(staging / "evidence.parquet")
                self.check_inputs()
                if self.binding(phase) != parent_binding:
                    raise ValueError("shard dependencies changed during execution")
                publish_phase(staging, target, binding, finish_execution(execution, started, gpu=True))
            print(f"completed {phase} {index}: {shard['rows']} rows, {shard['spectrum_pairs']} spectrum pairs", flush=True)

    def adopt_prepare(self, old_root: Path, old_run: Path) -> None:
        """Import the exact v1 prepare result, preserving its original receipt.

        Only a release differing from this one in the coordinator alone, with the same prepare implementation,
        qualifies. The exclusion input changed both the prepare branch and the retrieval and generation modules,
        so no prepare from before it can be adopted: rerun `prepare`. Held-out runs never adopt."""
        if self.exclusions is not None:
            raise ValueError("a held-out rehearsal runs its own prepare; adoption is for the v1 test population")
        old_root, old_run = old_root.resolve(), old_run.resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        with locked(self.out / ".phase.lock"):
            binding = self.binding("prepare")
            target = self.out / "prepare"
            if target.exists():
                completed_phase(target, binding)
                return
            old_release = release_binding(old_root, active=False)
            old_files = _json(old_root / "casmi-release.json")["files"]
            new_files = _json(self.root / "casmi-release.json")["files"]
            helper = "src/casmi/rehearsal.py"
            if old_files.get(helper, {}).get("sha256") != LEGACY_PREPARE_SOURCE:
                raise ValueError("prepare adoption requires the exact reviewed v1 coordinator")
            if {k: v for k, v in old_files.items() if k != helper} != {k: v for k, v in new_files.items() if k != helper}:
                raise ValueError("prepare adoption permits only the coordinator source to change")
            original_ast = prepare_ast(old_root / helper)
            if original_ast != prepare_ast(self.root / helper):
                raise ValueError("prepare implementation changed; cached generation cannot be adopted")
            old_config = {k: v for k, v in self.config.items() if k not in {"max_rows", "max_pairs"}}
            expected = {**binding, "format": "casmi.submission-rehearsal.v1", "release": old_release, "config": old_config}
            original = completed_phase(old_run / "prepare", expected)
            proof = {"operation": "verified v1 prepare import; generation was not rerun",
                     "original_receipt": original, "original_receipt_file": file_digest(old_run / "prepare/complete.json"),
                     "original_path": str(old_run / "prepare"), "old_helper_sha256": LEGACY_PREPARE_SOURCE,
                     "prepare_ast_sha256": hashlib.sha256(original_ast.encode()).hexdigest(),
                     "other_release_payloads_equal": True}
            with tempfile.TemporaryDirectory(prefix=".adopt-prepare.", dir=self.out) as scratch:
                staging = Path(scratch)
                for name in OUTPUTS["prepare"]:
                    subprocess.run(["cp", "--reflink=auto", "--", str(old_run / "prepare" / name), str(staging / name)], check=True)
                if _files({name: staging / name for name in OUTPUTS["prepare"]}) != original["outputs"]:
                    raise ValueError("adopted output bytes differ from the original prepare")
                if (completed_phase(old_run / "prepare", expected) != original
                        or file_digest(old_run / "prepare/complete.json") != proof["original_receipt_file"]):
                    raise ValueError("original prepare receipt changed during adoption")
                if release_binding(old_root, active=False) != old_release:
                    raise ValueError("old release changed during prepare adoption")
                self.check_inputs()
                publish_phase(staging, target, binding, self.runtime, adoption=proof)

    def run(self, phase: str) -> None:
        started = time.monotonic()
        if phase.endswith("-evidence-shard"):
            raise ValueError("shard actions require an explicit --shard index")
        self.out.mkdir(parents=True, exist_ok=True)
        with locked(self.out / ".phase.lock"):
            binding = self.binding(phase)
            target = self.out / phase
            if target.exists():
                completed_phase(target, binding)
                print(f"reused completed {phase}: {target}", flush=True)
                return
            execution = begin_execution(gpu=phase in GPU_PHASES)
            with tempfile.TemporaryDirectory(prefix=f".{phase}.", dir=self.out) as scratch:
                staging = Path(scratch)
                self.execute(phase, staging)
                # Detect payload/input changes during computation before publication.
                self.check_inputs()
                if self.binding(phase) != binding:
                    raise ValueError("phase dependencies changed during execution")
                publish_phase(staging, target, binding, finish_execution(execution, started, gpu=phase in GPU_PHASES))
            print(f"completed {phase}: {target}", flush=True)

    def seed_truth(self, qid: pl.DataType) -> pl.DataFrame | None:
        """The generators' `c3_truth`: each query's absent structures, if any."""
        return None if self.exclusions is None else self.exclusions.seed_truth(qid)

    def execute(self, phase: str, out: Path) -> None:
        args = self.args
        if phase == "prepare":
            masses = submit.query_masses(self.queries, self.qstore.meta.select("adduct", "precursor_mz"))
            retrieved = submit.build_candidates(masses, submit.library_structures(), args.ppm, exclusions=self.exclusions)
            generated = submit.generate(masses, args.ppm, args.workers, c3_truth=self.seed_truth(masses["qid"].dtype))
            pool = submit.merge_generated(retrieved.with_columns(is_true=pl.lit(False)), generated, None, args.workers)
            self.queries.write_parquet(out / "queries.parquet")
            masses.write_parquet(out / "masses.parquet")
            pool.write_parquet(out / "pool.parquet")
            return
        if phase == "analog-search":
            reference = submit.reference_store()
            index = submit.build_index(reference, np.ones(len(reference), bool), self.out / "work/analog_index",
                                       args.workers)
            searched = (self.queries.select("qid", "spectra") if self.exclusions is None
                        else self.exclusions.analog_queries(self.queries))
            analogs = submit.search_analogs(searched, self.qstore, index, args.workers, rows=True)
            analogs.write_parquet(out / "analogs.parquet")
            return
        if phase.endswith("-plan"):
            stage = phase.removesuffix("-plan")
            keys = pl.read_parquet(self.pool_path(stage), columns=["qid", "ik14"])
            plan = plan_shards(keys, self.queries, args.max_rows, args.max_pairs)
            write(out / "plan.json", plan)
            print(f"{stage}: {plan['rows']} rows, {plan['spectrum_pairs']} spectrum pairs, {len(plan['shards'])} shards", flush=True)
            return
        if phase == "guided":
            from casmi.generate.guided import guided, reference_smiles

            pool = self.read("prepare", "pool")
            ranked = submit.aligned(pool, self.read("base-evidence", "evidence"))
            ranked = ranked.with_columns(pl.Series("score", submit.predict(
                self.models / "ranker", ranked, submit.held_out(self.exclusions, ranked["qid"]))))
            refs = reference_smiles(ranked.lazy(), ranked.lazy(), self.guided_refs, "score")
            masses = pool.group_by("qid").agg(pl.col("query_mass").first()).sort("qid")
            products = guided(masses, refs, self.guided_k, args.ppm, args.workers, c3_truth=self.seed_truth(masses["qid"].dtype))
            grown = submit.merge_guided(pool, products, None, args.workers)
            new = grown.join(pool.select("qid", "ik14"), on=["qid", "ik14"], how="anti").sort("qid", "ik14")
            grown.write_parquet(out / "pool.parquet")
            new.write_parquet(out / "new.parquet")
            refs.write_parquet(out / "references.parquet")
            return
        if phase in {"base-evidence", "guided-evidence"}:
            stage = phase.removesuffix("-evidence")
            pool_path = self.out / ("prepare/pool.parquet" if stage == "base" else "guided/pool.parquet")
            keys = pl.read_parquet(pool_path, columns=["qid", "ik14"])
            tables = [self.read("base-evidence", "evidence")] if stage == "guided" else []
            tables.extend(pl.read_parquet(self.shard_path(stage, shard["index"]) / "evidence.parquet")
                          for shard in self.plan(stage)["shards"])
            if not tables:
                raise ValueError("base candidate pool cannot be empty")
            submit.extend(keys, tables).write_parquet(out / "evidence.parquet")
            return
        pool = submit.aligned(self.read("guided", "pool"), self.read("guided-evidence", "evidence"))
        pool = pool.with_columns(pl.Series("score", submit.predict(
            self.models / "ranker_guided", pool, submit.held_out(self.exclusions, pool["qid"]))))
        ranked = submit.rerank(pool, self.queries, self.qstore, self.models / "forward.pt",
                               self.models / "ranker_s2", args.top, args.workers, backend=self.backend,
                               readout=self.readout, envprior=self.envprior, work=self.out / "work/finalize",
                               poe_ranker=self.poe, exclusions=self.exclusions)
        answers = submit.top_answers(ranked, "score", args.workers)
        submit.write_submission(answers, self.queries, args.sample, out / "submission.csv")
        validate_submission(out / "submission.csv", args.sample)
        ranked.write_parquet(out / "ranked.parquet")
        answers.write_parquet(out / "answers.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=[*PHASES, "adopt-prepare"])
    parser.add_argument("--release-root", "--assets", type=Path, default=Path("data/kaggle/assets"))
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="absolute rehearsal directory outside the staged release")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--top", type=int, default=500)
    parser.add_argument("--unseen-lib", default="unknown")
    parser.add_argument("--max-rows", type=int, default=100_000)
    parser.add_argument("--max-pairs", type=int, default=250_000)
    parser.add_argument("--shard", type=int, help="zero-based index from the completed base/guided plan")
    parser.add_argument("--from-release", type=Path, help="unchanged v1 runtime release for prepare adoption")
    parser.add_argument("--from-run", type=Path, help="v1 phase directory containing the completed prepare")
    parser.add_argument("--exclusions", type=Path,
                        help="held-out population: what each query must not see (casmi.exclusions)")
    args = parser.parse_args()
    if not all(path.is_absolute() for path in (args.test, args.sample, args.out, *filter(None, [args.exclusions]))):
        parser.error("--test, --sample, --out and --exclusions must be absolute paths")
    if min(args.workers, args.max_rows, args.max_pairs) < 1 or args.top != 500 or not np.isfinite(args.ppm) or args.ppm <= 0:
        parser.error("workers must be positive; the production rehearsal requires top=500 and positive finite ppm")
    if args.phase.endswith("-evidence-shard") and (args.shard is None or args.shard < 0):
        parser.error("raw-evidence shard actions require a nonnegative --shard")
    if args.phase == "adopt-prepare" and (args.from_release is None or args.from_run is None):
        parser.error("adopt-prepare requires --from-release and --from-run")
    job = Rehearsal(args)
    if args.phase == "adopt-prepare":
        job.adopt_prepare(args.from_release, args.from_run)
    elif args.phase.endswith("-evidence-shard"):
        job.run_shard(args.phase.removesuffix("-evidence-shard"), args.shard)
    else:
        job.run(args.phase)


if __name__ == "__main__":
    main()
