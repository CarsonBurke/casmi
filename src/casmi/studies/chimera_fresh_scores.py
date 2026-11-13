"""Isolated physical-evidence cache for the two fresh one-site policies.

The physical union is not assumed to equal M01: separate budgets can select
different representatives. Neural APIs preserve candidate-row order; SMILES is
reattached only after checking their returned key sequence. Policy metadata is
assembled separately and no raw union route flags enter the model table.

This retains the declared current mixed-producer conditional assay. Reusing
exact physical inputs does not establish parity with the historical producer.
All substantive modes belong in root-submitted mlq jobs, capped at 15 minutes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import polars as pl

from casmi.studies import chimera_scores as base
from casmi.studies.chimera_readout import atomic_json, atomic_parquet, bind, verify

ROOT = base.ROOT
FRESH = ROOT / "data/tmp/refactor_20261107/chimera_one_site"
OLD = ROOT / "data/tmp/refactor_20261106/chimera_stage2"
PHYSICAL = [*base.KEYS, "smiles"]
POLICIES = {"m0_299": ["M0"], "m01_299": ["M0", "M1"]}
FAMILIES = {"inverse": base.INV_COLS, "forward": base.FWD_COLS, "analog": base.ANA_COLS}
SCOPE = ("fresh identity-before-budget M0 versus M0+M1; exact physical union; "
         "current mixed-producer conditional assay, not historical producer parity")


def physical_unique(t: pl.DataFrame, name: str) -> None:
    if t.select(PHYSICAL).is_duplicated().any() or any(t[c].null_count() for c in PHYSICAL):
        raise ValueError(f"{name}: missing or duplicate physical representation")


def core_digest(t: pl.DataFrame) -> str:
    rows = t.select(base.CORE).sort(PHYSICAL).write_ndjson()
    return hashlib.sha256(rows.encode()).hexdigest()


def physical_union(policies: dict[str, pl.DataFrame]) -> pl.DataFrame:
    tables = []
    for policy, t in policies.items():
        base.unique_keys(t)
        if any(t[c].null_count() for c in base.CORE):
            raise ValueError(f"{policy}: missing admitted core fields")
        if t.group_by("qid").len()["len"].max() and t.group_by("qid").len()["len"].max() > 299:
            raise ValueError(f"{policy}: admission exceeds 299; no truncation in the scorer")
        tables.append(t.select(base.CORE))
    all_rows = pl.concat(tables)
    distinct = all_rows.unique(base.CORE, maintain_order=True)
    physical_unique(distinct, "cross-policy union")  # Same spelling with conflicting CORE must fail.
    return distinct.sort(PHYSICAL)


def exact_cache(rows: pl.DataFrame, prior: pl.DataFrame, columns: list[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Reuse actual stored nulls, but only for an exact six-field CORE match."""
    physical_unique(rows, "requested cache rows")
    physical_unique(prior, "prior cache")
    cached = rows.join(prior.select(*base.CORE, *columns), on=base.CORE, how="inner", validate="1:1")
    cached = cached.select(*PHYSICAL, *columns).sort(PHYSICAL)
    missing = rows.join(cached.select(PHYSICAL), on=PHYSICAL, how="anti").sort(PHYSICAL)
    return cached, missing


def attach_physical(rows: pl.DataFrame, scored: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """Raw model APIs return in input row order, including duplicate IK keys."""
    if len(rows) != len(scored) or not rows.select(base.KEYS).equals(scored.select(base.KEYS)):
        raise ValueError("raw scorer changed candidate row keys/order")
    result = rows.select(PHYSICAL).hstack(scored.select(columns))
    physical_unique(result, "returned model scores")
    return result


def covered(rows: pl.DataFrame, parts: list[pl.DataFrame], columns: list[str]) -> pl.DataFrame:
    scores = pl.concat([t.select(*PHYSICAL, *columns) for t in parts])
    physical_unique(scores, "score coverage")
    if scores.height != rows.height or rows.select(PHYSICAL).join(
        scores.select(PHYSICAL), on=PHYSICAL, how="anti"
    ).height:
        raise ValueError("scores do not cover exactly the declared physical union")
    return scores.sort(PHYSICAL)


def representation_groups(rows: pl.DataFrame) -> list[pl.DataFrame]:
    """One exact SMILES per IK in each env-prior call, without inventing IKs.

    A novel IK can have different physical representatives in the two policies.
    Scoring their actual environments separately avoids letting M1 choose M0's
    first spelling. The existing global A3 env lookup remains unchanged.
    """
    representatives = rows.select("ik14", "smiles").unique().sort("ik14", "smiles").with_columns(
        (pl.col("ik14").cum_count().over("ik14") - 1).alias("cohort"))
    assigned = rows.join(representatives, on=["ik14", "smiles"], validate="m:1")
    return [t.drop("cohort").sort(PHYSICAL) for t in assigned.partition_by("cohort", maintain_order=True)]


def receipt(path: Path) -> dict:
    data = json.loads(path.read_text())
    if data.get("complete") is not True:
        raise ValueError(f"incomplete receipt: {path}")
    verify(data["bindings"])
    verify(data["outputs"])
    return data


def policy_source(args, policy: str) -> Path:
    return args.source / policy


def policy_out(args, policy: str) -> Path:
    return args.stage2 / policy


def immutable_namespace(args) -> None:
    # Completed fresh output is immutable; historical/source paths are never outputs.
    forbidden = [ROOT / "data/tmp/refactor_20261106", args.source]
    for path in (args.out, args.stage2):
        resolved = path.resolve()
        if any(resolved.is_relative_to(p.resolve()) or p.resolve().is_relative_to(resolved) for p in forbidden):
            raise ValueError("fresh outputs must be outside historical and generator input namespaces")
    if args.out.resolve() == args.stage2.resolve() or args.out.resolve().is_relative_to(args.stage2.resolve()) \
            or args.stage2.resolve().is_relative_to(args.out.resolve()):
        raise ValueError("physical and policy output namespaces must be separate")


def require_unpublished(args) -> None:
    for policy in POLICIES:
        if (policy_out(args, policy) / "evidence.json").exists():
            raise ValueError("completed policy publication exists; preparation cannot overwrite it")


def prepare(args) -> dict:
    require_unpublished(args)
    generation = receipt(args.source / "report.json")
    if generation["queries"] != 1146:
        raise ValueError("fresh generation must cover all 1,146 eligible C3 queries")
    tables = {p: pl.read_parquet(policy_source(args, p) / "new_rows.parquet") for p in POLICIES}
    union = physical_union(tables)
    atomic_parquet(args.out / "physical_rows.parquet", union)
    old = pl.read_parquet(base.SHORT, columns=[*base.KEYS, "smiles", "formula"])
    key_rows = union.select(base.KEYS).unique()
    pool = base.matches(base.POOL, key_rows, [c for c in pl.read_parquet_schema(base.POOL) if c != "is_true"])
    schema = pl.read_parquet_schema(base.SHORT)
    policies = {}
    for policy, rows in tables.items():
        destination = policy_out(args, policy)
        destination.mkdir(parents=True, exist_ok=True)
        provenance = pl.read_parquet(policy_source(args, policy) / "provenance.parquet")
        base.unique_keys(provenance)
        if any(provenance[c].null_count() for c in ("policy", "seed_rank", "metric_key")) \
                or provenance.height != rows.height or provenance.filter(
            (pl.col("policy") != policy) | ~pl.col("seed_rank").is_between(1, 20)
        ).height:
            raise ValueError(f"{policy}: provenance policy/rank contract differs")
        kept, ids, old_ids, identity = base.identity_cleanup(rows, provenance, old, args.workers)
        if identity["retained_rows"] != rows.height or not kept.sort(base.KEYS).equals(rows.sort(base.KEYS)):
            raise ValueError(f"{policy}: fresh identity admission needs modification; no silent drop/backfill")
        metadata = base.metadata(rows, pool, schema)
        atomic_parquet(destination / "prepared_rows.parquet", metadata)
        atomic_parquet(destination / "new_metric_ids.parquet", ids)
        atomic_parquet(destination / "old_metric_ids.parquet", old_ids)
        atomic_parquet(destination / "provenance.parquet", provenance)
        policies[policy] = {"rows": rows.height, "core_sha256": core_digest(rows), "seed_k": 20,
                            "mechanisms": POLICIES[policy], "backfill": False, "identity_rows_removed": 0,
                            "identity_audit": identity}
    # The old table is consumed only after checking all of its actual output receipts.
    for mode in ("prepare", "cpu", "inverse", "forward", "merge"):
        base.check_stage(argparse.Namespace(out=OLD), mode)
    for mode in ("inverse_00of01", "forward_00of01"):
        primary = json.loads((OLD / f"{mode}.json").read_text())
        if primary.get("dtype") != "torch.bfloat16" or primary.get("compiled") is not True:
            raise ValueError("prior neural cache is not the declared BF16 compiled producer")
        verify(primary["references"])
    prior = pl.read_parquet(OLD / "new_rows_evidence.parquet")
    counts = {}
    for family, columns in FAMILIES.items():
        cached, missing = exact_cache(union, prior, columns)
        atomic_parquet(args.out / f"{family}_cached.parquet", cached)
        atomic_parquet(args.out / f"{family}_missing.parquet", missing)
        counts[family] = {"cached": cached.height, "missing": missing.height,
                          "missing_unique_smiles": missing["smiles"].n_unique()}
    shared_keys = tables["m0_299"].select(base.KEYS).join(tables["m01_299"].select(base.KEYS), on=base.KEYS)
    shared_physical = tables["m0_299"].select(base.CORE).join(tables["m01_299"].select(base.CORE), on=base.CORE)
    return {"policies": policies, "physical_rows": union.height, "unique_smiles": union["smiles"].n_unique(),
            "queries": union["qid"].n_unique(), "metadata_pool_hits": pool.height,
            "physical_core_sha256": core_digest(union),
            "shared_ik_keys": shared_keys.height, "shared_exact_core": shared_physical.height,
            "duplicate_union_ik_keys": union.select(base.KEYS).is_duplicated().sum(), "cache": counts}


def cpu(args) -> dict:
    from casmi.analogs import analog_features
    from casmi.envprior import EnvCounts, env_scores

    rows = pl.read_parquet(args.out / "physical_rows.parquet")
    missing = pl.read_parquet(args.out / "analog_missing.parquet")
    if missing.height:
        structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"])
        raw = analog_features(missing, pl.read_parquet(base.ANALOGS), structures.cast({"mol_id": pl.Int64}), args.workers)
        analog = attach_physical(missing, raw, base.ANA_COLS)
    else:
        analog = pl.read_parquet(args.out / "analog_cached.parquet").head(0)
    atomic_parquet(args.out / "analog_new.parquet", analog)
    # These priors retain A3's own key semantics: global first spelling per IK,
    # and sparse per-query library lookup; neither is invented for a fresh route.
    stored = pl.read_parquet(base.ENV).select("ik14", *base.ENV_COLS).unique("ik14", keep="first", maintain_order=True)
    environment = rows.select(PHYSICAL).join(stored, on="ik14", how="left", validate="m:1")
    known_ik = stored.select("ik14")
    absent = rows.join(known_ik, on="ik14", how="anti").sort(PHYSICAL)
    if absent.height:
        counts = EnvCounts.load(ROOT / "data/tmp/v10_iso/envprior.npz")
        parts = [attach_physical(group, env_scores(group, counts, args.workers), base.ENV_COLS)
                 for group in representation_groups(absent)]
        scored = pl.concat(parts)
        environment = pl.concat([environment.join(absent.select(PHYSICAL), on=PHYSICAL, how="anti"), scored])
    atomic_parquet(args.out / "environment.parquet", environment.sort(PHYSICAL))
    library = base.matches(base.LIB, rows.select(base.KEYS).unique())
    atomic_parquet(args.out / "library.parquet", rows.select(PHYSICAL).join(library, on=base.KEYS, how="left", validate="m:1"))
    return {"analog_new": analog.height, "env_new_rows": absent.height}


def neural(args) -> dict:
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(args.out / "compiler_cache/inductor"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(args.out / "compiler_cache/triton"))
    import torch

    from casmi.device import amp_dtype
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False) \
            or amp_dtype() is not torch.bfloat16:
        raise RuntimeError("queued native CUDA BF16 required; no CPU/fp32/eager neural fallback")
    torch._dynamo.config.suppress_errors = False
    torch.set_num_threads(8)
    rows = pl.read_parquet(args.out / f"{args.mode}_missing.parquet").sort(PHYSICAL)
    columns = FAMILIES[args.mode]
    if rows.height:
        queries = read_queries(ROOT / "data/splits/queries.parquet").filter(pl.col("qid").is_in(rows["qid"].unique().implode()))
        if args.mode == "inverse":
            from casmi.inverse.score import load_inverse, score_joint

            model, cfg = load_inverse(ROOT / "runs/inverse/v3_mined8x/best.pt", torch.device("cuda"),
                                      unseen_lib="unknown", own_library=False)
            raw = score_joint(model, cfg, rows, queries, SpectrumStore(), torch.device("cuda"), args.workers, capture=True)
        else:
            from casmi.forward.score import forward_scores

            raw = forward_scores(ROOT / "runs/forward/v2/best.pt", rows,
                                 dict(queries.select("qid", "spectra").iter_rows()), SpectrumStore(), args.workers)
        scored = attach_physical(rows, raw, columns)
    else:
        scored = pl.read_parquet(args.out / f"{args.mode}_cached.parquet").head(0)
    atomic_parquet(args.out / f"{args.mode}_new.parquet", scored)
    return {"rows": rows.height, "compiled": True, "precision": "cuda_bfloat16", "runtime": {
        "torch": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name()}}


def publish(args) -> dict:
    prepared = receipt(args.out / "prepare.json")
    for mode in ("cpu", "inverse", "forward"):
        receipt(args.out / f"{mode}.json")
    rows = pl.read_parquet(args.out / "physical_rows.parquet")
    for family, columns in FAMILIES.items():
        scores = covered(rows, [pl.read_parquet(args.out / f"{family}_{kind}.parquet") for kind in ("cached", "new")], columns)
        rows = rows.join(scores, on=PHYSICAL, validate="1:1")
    for name in ("environment", "library"):
        scores = pl.read_parquet(args.out / f"{name}.parquet")
        physical_unique(scores, name)
        if scores.height != rows.height or rows.select(PHYSICAL).join(scores.select(PHYSICAL), on=PHYSICAL, how="anti").height:
            raise ValueError(f"{name}: incomplete physical coverage")
        rows = rows.join(scores, on=PHYSICAL, validate="1:1")
    physical_path = args.out / "physical_evidence.parquet"
    physical = rows.sort(PHYSICAL)
    if physical_path.exists():
        if not pl.read_parquet(physical_path).equals(physical):
            raise ValueError("existing physical evidence differs; no completed artifacts are overwritten")
    else:
        atomic_parquet(physical_path, physical)
    expected = {c: t for c, t in pl.read_parquet_schema(base.SHORT).items() if c not in [*base.TARGETS, "fwd_readout"]}
    outputs = {}
    for policy in POLICIES:
        destination = policy_out(args, policy)
        metadata = pl.read_parquet(destination / "prepared_rows.parquet")
        evidence = metadata.join(rows.select(*PHYSICAL, *base.EVIDENCE), on=PHYSICAL, how="left", validate="1:1")
        if set(evidence.columns) != set(expected):
            raise ValueError(f"{policy}: evidence schema differs")
        evidence = evidence.select(list(expected)).cast(expected).sort(base.KEYS)
        if core_digest(evidence) != prepared["policies"][policy]["core_sha256"]:
            raise ValueError(f"{policy}: evidence changed admitted CORE")
        files = [destination / f for f in ("prepared_rows.parquet", "new_metric_ids.parquet", "old_metric_ids.parquet",
                                          "new_rows_evidence.parquet", "provenance.parquet")]
        sources = [args.source / "report.json", args.source / "manifest.json",
                   policy_source(args, policy) / "new_rows.parquet", policy_source(args, policy) / "provenance.parquet",
                   *(args.out / f"{m}.json" for m in ("prepare", "cpu", "inverse", "forward")), physical_path, Path(__file__)]
        policy_bindings = bind(sources)
        if (destination / "evidence.json").exists():
            previous = receipt(destination / "evidence.json")
            if previous["bindings"] != policy_bindings or previous["policy"] != policy \
                    or previous["core_sha256"] != prepared["policies"][policy]["core_sha256"] \
                    or not pl.read_parquet(destination / "new_rows_evidence.parquet").equals(evidence):
                raise ValueError("completed policy differs; it cannot be overwritten")
            outputs[policy] = str(destination / "new_rows_evidence.parquet")
            continue
        atomic_parquet(destination / "new_rows_evidence.parquet", evidence)
        atomic_json(destination / "evidence.json", {"complete": True, "policy": policy, "scope": SCOPE,
            **prepared["policies"][policy], "bindings": policy_bindings, "outputs": bind(files),
            "physical_evidence": str((args.out / "physical_evidence.parquet").resolve())})
        outputs[policy] = str(destination / "new_rows_evidence.parquet")
    return {"physical_rows": rows.height, "policies": outputs}


def stage_inputs(args) -> list[Path]:
    common = [Path(__file__), Path(base.__file__)]
    if args.mode == "prepare":
        return [*common, args.source / "report.json", args.source / "manifest.json", base.SHORT, base.POOL,
                *(policy_source(args, p) / f for p in POLICIES for f in ("new_rows.parquet", "provenance.parquet")),
                OLD / "new_rows_evidence.parquet", *(OLD / f for f in (
                    "prepare.json", "cpu.json", "inverse_00of01.json", "forward_00of01.json", "merge.json"))]
    prepared = receipt(args.out / "prepare.json")
    # Input-bound stages check all preparation outputs, including exact missing rows.
    common += [args.out / "prepare.json", *(Path(p) for p in prepared["outputs"])]
    if args.mode == "cpu":
        return [*common, base.ENV, base.ANALOGS, base.LIB, ROOT / "data/tmp/v10_iso/envprior.npz",
                ROOT / "data/corpus/structures.parquet", ROOT / "src/casmi/analogs.py", ROOT / "src/casmi/envprior.py"]
    if args.mode in ("inverse", "forward"):
        model = "inverse/v3_mined8x" if args.mode == "inverse" else "forward/v2"
        return [*common, ROOT / f"runs/{model}/best.pt", ROOT / f"src/casmi/{args.mode}/score.py",
                ROOT / f"src/casmi/{args.mode}/model.py", ROOT / "data/splits/queries.parquet",
                *sorted((ROOT / "data/corpus/spectra_store").iterdir())]
    for mode in ("cpu", "inverse", "forward"):
        prior = receipt(args.out / f"{mode}.json")
        common += [args.out / f"{mode}.json", *(Path(p) for p in prior["outputs"])]
    return common


def stage_outputs(args) -> list[Path]:
    if args.mode == "prepare":
        files = [args.out / "physical_rows.parquet"]
        files += [args.out / f"{m}_{k}.parquet" for m in FAMILIES for k in ("cached", "missing")]
        files += [policy_out(args, p) / f for p in POLICIES for f in (
            "prepared_rows.parquet", "new_metric_ids.parquet", "old_metric_ids.parquet", "provenance.parquet")]
        return files
    if args.mode == "cpu":
        return [args.out / f"{n}.parquet" for n in ("analog_new", "environment", "library")]
    if args.mode == "publish":
        return [args.out / "physical_evidence.parquet", *(policy_out(args, p) / f for p in POLICIES
                for f in ("new_rows_evidence.parquet", "evidence.json"))]
    return [args.out / f"{args.mode}_new.parquet"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["prepare", "cpu", "inverse", "forward", "publish"])
    ap.add_argument("--source", type=Path, default=FRESH / "c3")
    ap.add_argument("--out", type=Path, default=FRESH / "scores/union")
    ap.add_argument("--stage2", type=Path, default=FRESH / "stage2")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("workers must be positive")
    immutable_namespace(args)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    inputs = bind(stage_inputs(args))
    settings = {"source": str(args.source.resolve()), "out": str(args.out.resolve()), "stage2": str(args.stage2.resolve()),
                "workers": args.workers, "capture": True, "unseen_lib": "unknown",
                "own_library": False, "precision": "cuda_bfloat16"}
    if args.mode != "prepare" and receipt(args.out / "prepare.json")["settings"] != settings:
        raise ValueError("stage settings differ from fresh preparation")
    path = args.out / f"{args.mode}.json"
    if path.exists():
        previous = receipt(path)
        if previous["bindings"] != inputs or previous["settings"] != settings:
            raise ValueError("fresh namespace belongs to different frozen inputs/settings")
        print(f"reuse complete {args.mode}", flush=True)
        return
    result = {"prepare": prepare, "cpu": cpu, "inverse": neural, "forward": neural, "publish": publish}[args.mode](args)
    verify(inputs)
    outputs = bind(stage_outputs(args))
    record = {"complete": True, "stage": args.mode, "scope": SCOPE, "bindings": inputs,
              "outputs": outputs, "settings": settings,
              "seconds": time.monotonic() - started, **result}
    atomic_json(path, record)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
