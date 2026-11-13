"""Source-aware fresh scoring; v1 remains an immutable, unexecuted proposal.

Historical feature caches are admitted per family only when every required
source and runtime binding is present and unchanged. Otherwise that entire
family is rescored on the physical union. Checkpoint or fixed-data changes are
hard errors. This is still the declared mixed-producer conditional comparison
with the historical original shortlist, not a producer-parity qualification.
"""

from __future__ import annotations

import argparse
import ast
import importlib.metadata
import importlib.util
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import rdBase

from casmi.studies import chimera_fresh_scores as frozen
from casmi.studies.chimera_readout import BASE_MANIFEST, atomic_json, atomic_parquet, bind, digest, verify

ROOT, FRESH, OLD = frozen.ROOT, frozen.FRESH, frozen.OLD
base = frozen.base
FAMILIES = {**frozen.FAMILIES, "environment": base.ENV_COLS}
ENTRY_MODULES = {"inverse": "casmi.inverse.score", "forward": "casmi.forward.score",
                 "analog": "casmi.analogs", "environment": "casmi.envprior"}
PRIOR_STAGES = {"inverse": "inverse_00of01", "forward": "forward_00of01",
                "analog": "cpu", "environment": "cpu"}
COMPILE_POLICY = {"inverse": "score_joint capture=True, fullgraph=True, suppress_errors=False",
                  "forward": "scatter, checkpoint compile mode, GraphedForward, no eager fallback"}
SCOPE = frozen.SCOPE + "; v2 source-aware cache admission and whole-family current-producer rescoring"


def source_closure(entries: list[str], root: Path = ROOT) -> list[Path]:
    """Conservative transitive local import closure, including function imports.

    Imported training modules are included when the scoring entry imports them.
    This avoids hand-maintained model-only dependency lists that omit numerical
    helpers. External library identity is captured in the runtime fingerprint.
    """
    source = root / "src"
    pending, seen, paths = list(entries), set(), set()
    while pending:
        module = pending.pop()
        if module in seen or not module.startswith("casmi"):
            continue
        seen.add(module)
        stem = source.joinpath(*module.split("."))
        path = stem.with_suffix(".py") if stem.with_suffix(".py").is_file() else stem / "__init__.py"
        if not path.is_file():
            if module in entries:
                raise ValueError(f"producer entry source is missing: {module}")
            continue  # imported attributes are not necessarily modules
        paths.add(path)
        for parent in path.parents:
            if parent == source:
                break
            if (parent / "__init__.py").is_file():
                paths.add(parent / "__init__.py")
                pending.append(".".join(parent.relative_to(source).parts))
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                pending.extend(alias.name for alias in node.names if alias.name.startswith("casmi"))
            elif isinstance(node, ast.ImportFrom):
                imported = node.module or ""
                if node.level:
                    imported = importlib.util.resolve_name("." * node.level + imported, package)
                if imported.startswith("casmi"):
                    pending.append(imported)
                    pending.extend(f"{imported}.{alias.name}" for alias in node.names if alias.name != "*")
    return sorted(paths)


def external_versions(sources: list[Path]) -> dict:
    modules = {"numba", "llvmlite", "ms_entropy", "triton", "pyarrow", "scipy"}
    for path in sources:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                modules.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                modules.add(node.module.split(".")[0])
    distributions = importlib.metadata.packages_distributions()
    versions = {}
    for module in sorted(modules - sys.stdlib_module_names - {"casmi", "__future__"}):
        found = {}
        for distribution in distributions.get(module, [module]):
            try:
                found[distribution] = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                found[distribution] = None
        versions[module] = found
    return versions


def compiler_fingerprint() -> dict:
    compilers = {}
    for key, default in (("CC", "cc"), ("CXX", "c++")):
        argv = shlex.split(os.environ.get(key, default))
        executable = shutil.which(argv[0]) if argv else None
        if executable:
            version = subprocess.run([*argv, "--version"], capture_output=True, text=True, check=True, timeout=10).stdout
            compilers[key] = {"argv": argv, "executable": str(Path(executable).resolve()),
                              "sha256": digest(executable), "version": version.strip()}
        else:
            compilers[key] = {"argv": argv, "executable": None}
    return {"host": compilers, "flags": {k: os.environ.get(k) for k in
            ("CFLAGS", "CXXFLAGS", "CUDA_HOME", "TRITON_PTXAS_PATH", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")}}


def runtime_fingerprint(sources: list[Path]) -> dict:
    import torch

    # Reading build versions does not initialize/use CUDA in a CPU prepare job.
    return {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "numpy": np.__version__, "polars": pl.__version__, "rdkit": rdBase.rdkitVersion,
            "torch_git": torch.version.git_version, "torch_build_config": torch.__config__.show(),
            "external_versions": external_versions(sources), "compiler": compiler_fingerprint(),
            "precision": "native_cuda_bfloat16", "compiled": True, "compile_policy": COMPILE_POLICY}


def cache_admission(recorded: dict[str, str], required_sources: list[str], current: dict[str, str | None],
                    old_runtime: dict | None, new_runtime: dict, checkpoint: str | None = None) -> dict:
    """Source gaps invalidate reuse; changed fixed data/checkpoints never adapt."""
    reasons = []
    for path, old_sha in recorded.items():
        actual = current.get(path)
        if Path(path).suffix != ".py":
            if actual != old_sha:
                kind = "checkpoint" if path == checkpoint or Path(path).suffix == ".pt" else "fixed data"
                raise ValueError(f"{kind} changed: {path}; old={old_sha}, current={actual}")
        elif actual != old_sha:
            reasons.append({"kind": "source_changed", "path": path, "old_sha256": old_sha,
                            "current_sha256": actual})
    for path in required_sources:
        if path not in recorded:
            reasons.append({"kind": "source_binding_missing", "path": path, "old_sha256": None,
                            "current_sha256": current.get(path)})
    if old_runtime != new_runtime:
        reasons.append({"kind": "runtime_binding_missing" if old_runtime is None else "runtime_changed",
                        "old": old_runtime, "current": new_runtime})
    return {"reuse_allowed": not reasons, "decision": "exact_CORE_reuse" if not reasons else "rescore_entire_family",
            "reasons": reasons}


def admitted_cache(rows, prior, columns, admission):
    potential, missing = frozen.exact_cache(rows, prior, columns)
    if admission["reuse_allowed"]:
        return potential, missing, potential.height
    return potential.head(0), rows.sort(frozen.PHYSICAL), potential.height


def old_records() -> dict:
    records = {name: json.loads((OLD / f"{name}.json").read_text())
               for name in ("prepare", "cpu", "inverse_00of01", "forward_00of01", "merge")}
    for mode in ("prepare", "cpu", "inverse", "forward", "merge"):
        base.check_stage(argparse.Namespace(out=OLD), mode)
    return records


def producer_snapshot() -> dict:
    closures = {family: [str(p.resolve()) for p in source_closure([entry])]
                for family, entry in ENTRY_MODULES.items()}
    wrappers = [Path(__file__), Path(frozen.__file__), Path(base.__file__),
                ROOT / "src/casmi/studies/chimera_readout.py"]
    sources = sorted({Path(p) for paths in closures.values() for p in paths} | set(wrappers))
    return {"family_source_paths": closures, "source_bindings": bind(sources), "runtime": runtime_fingerprint(sources)}


def prior_references(records: dict, family: str) -> dict:
    primary = records[PRIOR_STAGES[family]]
    return {**primary["references"], str(Path(base.__file__).resolve()): primary["source_sha256"]}


def fixed_checkpoint_check(records, current):
    manifest = json.loads(BASE_MANIFEST.read_text())
    for family, run, key in (("inverse", "inverse/v3_mined8x", "inverse_mined8x"),
                             ("forward", "forward/v2", "forward_v2")):
        path = str((ROOT / f"runs/{run}/best.pt").resolve())
        old_sha = records[PRIOR_STAGES[family]]["references"].get(path)
        if not old_sha or manifest["inputs"][key]["sha256"] != old_sha or current.get(path) != old_sha:
            raise ValueError(f"fixed program checkpoint changed or lacks its original binding: {path}")


def prepare(args) -> dict:
    frozen.require_unpublished(args)
    generation = frozen.receipt(args.source / "report.json")
    if generation["queries"] != 1146:
        raise ValueError("fresh generation must cover all 1,146 eligible C3 queries")
    records = old_records()
    fixed_checkpoint_check(records, args.input_bindings)
    # Old preparation's data universe is fixed, even for a family we rescore.
    verify({p: sha for p, sha in records["prepare"]["references"].items() if Path(p).suffix != ".py"})
    admissions = {}
    for family in FAMILIES:
        checkpoint = None
        if family in ("inverse", "forward"):
            run = "inverse/v3_mined8x" if family == "inverse" else "forward/v2"
            checkpoint = str((ROOT / f"runs/{run}/best.pt").resolve())
        admissions[family] = cache_admission(prior_references(records, family),
            args.producer["family_source_paths"][family], args.input_bindings,
            records[PRIOR_STAGES[family]].get("producer_runtime"), args.producer["runtime"], checkpoint)
    tables = {p: pl.read_parquet(frozen.policy_source(args, p) / "new_rows.parquet") for p in frozen.POLICIES}
    union = frozen.physical_union(tables)
    atomic_parquet(args.out / "physical_rows.parquet", union)
    old = pl.read_parquet(base.SHORT, columns=[*base.KEYS, "smiles", "formula"])
    pool = base.matches(base.POOL, union.select(base.KEYS).unique(),
                        [c for c in pl.read_parquet_schema(base.POOL) if c != "is_true"])
    policies = {}
    for policy, rows in tables.items():
        destination = frozen.policy_out(args, policy)
        destination.mkdir(parents=True, exist_ok=True)
        provenance = pl.read_parquet(frozen.policy_source(args, policy) / "provenance.parquet")
        base.unique_keys(provenance)
        if any(provenance[c].null_count() for c in ("policy", "seed_rank", "metric_key")) \
                or provenance.height != rows.height or provenance.filter(
                    (pl.col("policy") != policy) | ~pl.col("seed_rank").is_between(1, 20)).height:
            raise ValueError(f"{policy}: invalid policy-local provenance")
        kept, ids, old_ids, audit = base.identity_cleanup(rows, provenance, old, args.workers)
        if len(kept) != len(rows) or not kept.sort(base.KEYS).equals(rows.sort(base.KEYS)):
            raise ValueError("fresh admission cannot be silently modified or backfilled")
        metadata = base.metadata(rows, pool, pl.read_parquet_schema(base.SHORT))
        for name, table in (("prepared_rows", metadata), ("new_metric_ids", ids), ("old_metric_ids", old_ids),
                            ("provenance", provenance)):
            atomic_parquet(destination / f"{name}.parquet", table)
        policies[policy] = {"rows": rows.height, "core_sha256": frozen.core_digest(rows), "seed_k": 20,
                            "mechanisms": frozen.POLICIES[policy], "backfill": False,
                            "identity_rows_removed": 0, "identity_audit": audit}
    prior = pl.read_parquet(OLD / "new_rows_evidence.parquet")
    counts = {}
    for family, columns in FAMILIES.items():
        cached, missing, potential = admitted_cache(union, prior, columns, admissions[family])
        atomic_parquet(args.out / f"{family}_cached.parquet", cached)
        atomic_parquet(args.out / f"{family}_missing.parquet", missing)
        counts[family] = {"cached": len(cached), "missing": len(missing), "old_exact_CORE_rows": potential,
                          "missing_unique_smiles": missing["smiles"].n_unique(), **admissions[family]}
    return {"policies": policies, "physical_rows": len(union), "unique_smiles": union["smiles"].n_unique(),
            "queries": union["qid"].n_unique(), "physical_core_sha256": frozen.core_digest(union),
            "cache": counts, "library_policy": "fixed per-query lookup artifact; novel keys remain null"}


def cpu(args) -> dict:
    from casmi.analogs import analog_features
    from casmi.envprior import EnvCounts, env_scores

    rows = pl.read_parquet(args.out / "physical_rows.parquet")
    missing = pl.read_parquet(args.out / "analog_missing.parquet")
    if len(missing):
        structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"])
        raw = analog_features(missing, pl.read_parquet(base.ANALOGS), structures.cast({"mol_id": pl.Int64}), args.workers)
        analog = frozen.attach_physical(missing, raw, base.ANA_COLS)
    else:
        analog = pl.read_parquet(args.out / "analog_cached.parquet").head(0)
    atomic_parquet(args.out / "analog_new.parquet", analog)
    missing = pl.read_parquet(args.out / "environment_missing.parquet")
    if len(missing):
        counts = EnvCounts.load(ROOT / "data/tmp/v10_iso/envprior.npz")
        parts = [frozen.attach_physical(t, env_scores(t, counts, args.workers), base.ENV_COLS)
                 for t in frozen.representation_groups(missing)]
        environment = pl.concat(parts)
    else:
        environment = pl.read_parquet(args.out / "environment_cached.parquet").head(0)
    atomic_parquet(args.out / "environment_new.parquet", environment)
    library = base.matches(base.LIB, rows.select(base.KEYS).unique())
    atomic_parquet(args.out / "library.parquet", rows.select(frozen.PHYSICAL).join(
        library, on=base.KEYS, how="left", validate="m:1"))
    return {"analog_new": len(analog), "environment_new": len(environment)}


def neural(args) -> dict:
    result = frozen.neural(args)
    if result["rows"]:
        import torch

        graphs = int(torch._dynamo.utils.counters["stats"]["unique_graphs"])
        if graphs <= 0:
            raise ValueError("no compiled graph execution; eager fallback is prohibited")
        result["compiled_graphs"] = graphs
    return result


def publish(args) -> dict:
    prepared = frozen.receipt(args.out / "prepare.json")
    rows = pl.read_parquet(args.out / "physical_rows.parquet")
    for family, columns in FAMILIES.items():
        scores = frozen.covered(rows, [pl.read_parquet(args.out / f"{family}_{k}.parquet") for k in ("cached", "new")], columns)
        rows = rows.join(scores, on=frozen.PHYSICAL, validate="1:1")
    library = pl.read_parquet(args.out / "library.parquet")
    frozen.physical_unique(library, "library")
    if len(library) != len(rows) or rows.select(frozen.PHYSICAL).join(
            library.select(frozen.PHYSICAL), on=frozen.PHYSICAL, how="anti").height:
        raise ValueError("library does not cover the physical union")
    rows = rows.join(library, on=frozen.PHYSICAL, validate="1:1").sort(frozen.PHYSICAL)
    physical = args.out / "physical_evidence.parquet"
    if physical.exists():
        if not pl.read_parquet(physical).equals(rows):
            raise ValueError("existing physical publication differs; no overwrite")
    else:
        atomic_parquet(physical, rows)
    schema = {c: t for c, t in pl.read_parquet_schema(base.SHORT).items() if c not in [*base.TARGETS, "fwd_readout"]}
    outputs = {}
    for policy in frozen.POLICIES:
        out = frozen.policy_out(args, policy)
        metadata = pl.read_parquet(out / "prepared_rows.parquet")
        evidence = metadata.join(rows.select(*frozen.PHYSICAL, *base.EVIDENCE), on=frozen.PHYSICAL, validate="1:1")
        if set(evidence.columns) != set(schema):
            raise ValueError("published schema differs from the fixed baseline contract")
        evidence = evidence.select(list(schema)).cast(schema).sort(base.KEYS)
        if frozen.core_digest(evidence) != prepared["policies"][policy]["core_sha256"]:
            raise ValueError("published CORE differs from admission")
        sources = [args.source / "report.json", args.source / "manifest.json", physical, Path(__file__), Path(frozen.__file__),
                   *(frozen.policy_source(args, policy) / f for f in ("new_rows.parquet", "provenance.parquet")),
                   *(args.out / f"{m}.json" for m in ("prepare", "cpu", "inverse", "forward"))]
        bindings = bind(sources)
        target = out / "evidence.json"
        if target.exists():
            prior = frozen.receipt(target)
            if prior["bindings"] != bindings or prior["policy"] != policy or not pl.read_parquet(
                    out / "new_rows_evidence.parquet").equals(evidence):
                raise ValueError("completed policy publication differs; no overwrite")
        else:
            atomic_parquet(out / "new_rows_evidence.parquet", evidence)
            files = [out / f for f in ("prepared_rows.parquet", "new_metric_ids.parquet", "old_metric_ids.parquet",
                                       "new_rows_evidence.parquet", "provenance.parquet")]
            atomic_json(target, {"complete": True, "policy": policy, "scope": SCOPE, **prepared["policies"][policy],
                "cache_admission": prepared["cache"], "producer_snapshot": prepared["producer_snapshot"],
                "bindings": bindings, "outputs": bind(files), "physical_evidence": str(physical.resolve())})
        outputs[policy] = str(out / "new_rows_evidence.parquet")
    return {"physical_rows": len(rows), "policies": outputs}


def stage_inputs(args, records) -> list[Path]:
    inputs = [Path(__file__), Path(frozen.__file__), Path(base.__file__), BASE_MANIFEST,
              *(Path(p) for p in args.producer["source_bindings"])]
    # Bind recorded data/checkpoints and every existing source before classifying
    # cache admission. Missing old source is a rescore reason; missing data fails.
    old_refs = {p: sha for r in records.values() for p, sha in r.get("references", {}).items()}
    inputs += [Path(p) for p in old_refs if Path(p).suffix != ".py" or Path(p).exists()]
    if args.mode == "prepare":
        return [*inputs, *frozen.stage_inputs(args)]
    prepared = frozen.receipt(args.out / "prepare.json")
    inputs += [args.out / "prepare.json", *(Path(p) for p in prepared["outputs"])]
    if args.mode == "cpu":
        inputs += [base.LIB, base.ANALOGS, ROOT / "data/tmp/v10_iso/envprior.npz", ROOT / "data/corpus/structures.parquet"]
    elif args.mode in ("inverse", "forward"):
        inputs += [ROOT / "data/splits/queries.parquet", *sorted((ROOT / "data/corpus/spectra_store").iterdir())]
    else:
        for mode in ("cpu", "inverse", "forward"):
            prior = frozen.receipt(args.out / f"{mode}.json")
            if prior["producer_snapshot"] != args.producer:
                raise ValueError("family receipts name different current producers")
            inputs += [args.out / f"{mode}.json", *(Path(p) for p in prior["outputs"])]
    return inputs


def stage_outputs(args):
    if args.mode == "prepare":
        return [*frozen.stage_outputs(args), *(args.out / f"environment_{k}.parquet" for k in ("cached", "missing"))]
    if args.mode == "cpu":
        return [args.out / f"{n}.parquet" for n in ("analog_new", "environment_new", "library")]
    return frozen.stage_outputs(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["prepare", "cpu", "inverse", "forward", "publish"])
    ap.add_argument("--source", type=Path, default=FRESH / "c3")
    ap.add_argument("--out", type=Path, default=FRESH / "scores/union_v2")
    ap.add_argument("--stage2", type=Path, default=FRESH / "stage2")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.workers < 1 or args.out.resolve() == (FRESH / "scores/union").resolve():
        ap.error("positive workers and a versioned v2 output namespace are required")
    frozen.immutable_namespace(args)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    args.producer = producer_snapshot()
    records = old_records()
    args.input_bindings = bind(stage_inputs(args, records))
    verify(args.producer["source_bindings"])
    fixed_checkpoint_check(records, args.input_bindings)
    settings = {"version": 2, "source": str(args.source.resolve()), "out": str(args.out.resolve()),
                "stage2": str(args.stage2.resolve()), "workers": args.workers, "capture": True,
                "unseen_lib": "unknown", "own_library": False, "precision": "cuda_bfloat16"}
    if args.mode != "prepare":
        prior = frozen.receipt(args.out / "prepare.json")
        if prior["settings"] != settings or prior["producer_snapshot"] != args.producer:
            raise ValueError("current producer/settings changed after preparation; new namespace required")
    target = args.out / f"{args.mode}.json"
    if target.exists():
        prior = frozen.receipt(target)
        if prior["bindings"] != args.input_bindings or prior["settings"] != settings \
                or prior["producer_snapshot"] != args.producer:
            raise ValueError("completed v2 namespace has different producer inputs")
        print(f"reuse complete {args.mode}", flush=True)
        return
    result = {"prepare": prepare, "cpu": cpu, "inverse": neural, "forward": neural, "publish": publish}[args.mode](args)
    verify(args.input_bindings)
    verify(args.producer["source_bindings"])
    record = {"complete": True, "stage": args.mode, "scope": SCOPE, "settings": settings,
              "producer_snapshot": args.producer, "bindings": args.input_bindings,
              "outputs": bind(stage_outputs(args)), "seconds": time.monotonic() - started, **result}
    atomic_json(target, record)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
