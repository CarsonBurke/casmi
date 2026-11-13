"""Truth-blind identity cleanup and matched A3 evidence for admitted chimeras.

Run prepare/cpu/merge through mlq on CPU; inverse/forward require queued CUDA.
The original shortlist is never modified. Genuine neural support failures remain
null, as in the old evidence; fwd_readout is omitted for the matched ablation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl
from rdkit import RDLogger

from casmi.chem import metric_key
from casmi.eval.candidates import _hill
from casmi.structure.skeleton import skeleton_digest
from casmi.studies.poe import SHORT

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data/tmp/refactor_20261106/chimera_stage2"
SOURCE = ROOT / "data/tmp/refactor_20261106/chimera_c3"
POOL = ROOT / "data/eval_v2g/pool.parquet"
P1 = ROOT / "data/tmp/w2_p1_20261022"
INV = P1 / "scores/inv_v3_mined8x_g.parquet"
FWD = P1 / "scores/fwd_v2_pk_union.parquet"
ANA = ROOT / "data/eval_v2g/scores/analogs_k.parquet"
# Guided A3 reused this fixed retrieval table; eval_v2g has feature scores only.
ANALOGS = ROOT / "data/eval_v2/analogs_k.parquet"
LIB = ROOT / "data/eval_v2/scores/library_k.parquet"
ENV = P1 / "scores/envprior_union.parquet"
KEYS = ["qid", "ik14"]
CORE = [*KEYS, "smiles", "formula", "mono", "query_mass"]
INV_COLS = ["inv_mean", "inv_max", "xe_mean", "xe_max", "joint_mean", "joint_max"]
FWD_COLS = ["fwd_ll", "fwd_explained"]
ANA_COLS = ["ana_max", "ana_wmean", "ana_t1", "ana_tmax5", "ana_s1"]
LIB_COLS = ["lib_sim_max", "lib_sim_mean", "lib_frag_max", "lib_n"]
ENV_COLS = ["env_ratio", "env_np", "env_np_min", "env_seen"]
EVIDENCE = [*INV_COLS, *FWD_COLS, *ANA_COLS, *LIB_COLS, *ENV_COLS]
TARGETS = ["is_true", "rank_score", "rank_score_non_np"]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    df.write_parquet(temporary)
    temporary.replace(path)


def unique_keys(df: pl.DataFrame) -> None:
    if df.select(KEYS).is_duplicated().any() or df.select(KEYS).null_count().sum_horizontal().item():
        raise ValueError("missing or repeated candidate keys")


def matches(path: Path, keys: pl.DataFrame, columns: list[str] | None = None) -> pl.DataFrame:
    lf = pl.scan_parquet(path)
    if columns is not None:
        lf = lf.select(columns)
    result = lf.join(keys.lazy(), on=KEYS, how="semi").collect(engine="streaming")
    unique_keys(result)
    return result


def _key_chunk(smiles: list[str]) -> list[str | None]:
    RDLogger.DisableLog("rdApp.*")
    return [metric_key(s) for s in smiles]


def _skeleton_chunk(smiles: list[str]) -> list[int | None]:
    """`skeleton_digest` of each SMILES; None where it does not parse."""
    return [skeleton_digest(s) or None for s in smiles]


def structure_values(smiles: pl.Series, fn, workers: int, dtype=pl.String) -> pl.DataFrame:
    """One pure structure computation per distinct admitted spelling, no labels."""
    values = smiles.unique(maintain_order=True).to_list()
    chunks = [values[i:i + 256] for i in range(0, len(values), 256)]
    if workers == 1:
        computed = [fn(chunk) for chunk in chunks]
    else:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver")) as pool:
            computed = list(pool.map(fn, chunks))
    return pl.DataFrame({"smiles": values, "value": [x for chunk in computed for x in chunk]},
                        schema={"smiles": pl.String, "value": dtype})


def identity_cleanup(candidates: pl.DataFrame, ids: pl.DataFrame, old: pl.DataFrame,
                     workers: int) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict]:
    """Remove official-identity duplicates using no target fields or score ranks.

    Every possibly equivalent old row is canonicalized; formula and skeleton (`casmi.structure.skeleton`)
    are necessary conditions for the project's tautomer identity. Invalid old
    SMILES cannot equal an admitted valid structure.
    """
    unique_keys(candidates)
    unique_keys(ids)
    if candidates.height != ids.height or candidates.select(KEYS).join(ids.select(KEYS), on=KEYS, how="anti").height:
        raise ValueError("an admitted candidate lacks its uniformly computed metric ID")
    t = candidates.join(ids.select(*KEYS, "metric_key"), on=KEYS, validate="1:1")
    if t["metric_key"].null_count() or t.filter(pl.col("metric_key").str.len_chars() != 14).height:
        raise ValueError("all admitted metric IDs must be known")
    before = t.height
    t = t.sort(KEYS).unique(["qid", "metric_key"], keep="first", maintain_order=True)
    after_new = t.height
    t = t.with_columns(pl.Series("_identity_formula", [_hill(s) for s in t["formula"]]))
    t = t.join(structure_values(t["smiles"], _skeleton_chunk, workers, pl.UInt64).rename({"value": "skeleton"}),
               on="smiles", validate="m:1", maintain_order="left")
    if t["skeleton"].null_count():
        raise ValueError("admitted structure is unparsable")
    relevant = old.select(*KEYS, "smiles", "formula").with_columns(
        pl.Series("_identity_formula", [_hill(s) for s in old["formula"]]))
    relevant = relevant.join(t.select("qid", "_identity_formula").unique(),
                             on=["qid", "_identity_formula"], how="semi")
    skel = structure_values(relevant["smiles"], _skeleton_chunk, workers, pl.UInt64).rename({"value": "skeleton"})
    near = relevant.join(skel, on="smiles").join(
        t.select("qid", "_identity_formula", "skeleton").unique(),
        on=["qid", "_identity_formula", "skeleton"], how="semi")
    old_ids = near.join(structure_values(near["smiles"], _key_chunk, workers).rename({"value": "metric_key"}),
                        on="smiles", validate="m:1")
    if old_ids["metric_key"].null_count():
        raise ValueError("a potentially equivalent old structure failed canonicalization")
    t = t.join(old_ids.select("qid", "metric_key").unique(), on=["qid", "metric_key"], how="anti").sort(KEYS)
    result_ids = t.select(*KEYS, "metric_key")
    return t.select(CORE), result_ids, old_ids, {
        "admitted_rows": before, "new_metric_duplicates_removed": before - after_new,
        "old_metric_overlaps_removed": after_new - t.height, "retained_rows": t.height,
        "old_rows_considered": relevant.height, "old_rows_canonicalized": near.height,
        "identity_policy": "qid/formula/skeleton (certificate-v1) prefilter; current stereo-free tautomer metric; lowest ik14 representative; no backfill",
    }


def reuse_scores(candidates: pl.DataFrame, source_rows: pl.DataFrame, scores: pl.DataFrame,
                 columns: list[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Coverage means key presence, including actual stored nulls; spelling must agree."""
    spelling = source_rows.select(*KEYS, pl.col("smiles").alias("source_smiles"))
    compatible = candidates.join(spelling, on=KEYS, how="inner", validate="1:1").filter(
        pl.col("smiles") == pl.col("source_smiles")).select(KEYS)
    cached = compatible.join(scores.select(*KEYS, *columns), on=KEYS, how="inner", validate="1:1")
    return cached, candidates.join(cached.select(KEYS), on=KEYS, how="anti")


def metadata(candidates: pl.DataFrame, pool: pl.DataFrame, schema: pl.Schema) -> pl.DataFrame:
    """Keep admitted spellings; reuse allowed per-query priors and add one route."""
    names = [c for c in schema if c not in (*CORE, *TARGETS, *EVIDENCE, "fwd_readout")]
    source = pool.select(*KEYS, *[c for c in names if c in pool.columns]).with_columns(_pool=pl.lit(True))
    t = candidates.join(source, on=KEYS, how="left", validate="1:1", maintain_order="left")
    zero = {"pc_n_cids", "pc_literature", "pc_patents", "pc_synonyms", "pc_sids", "n_routes", "guided_routes"}
    out = []
    for c in names:
        default = pl.lit(False if schema[c] == pl.Boolean else 0 if c in zero else None, dtype=schema[c])
        expr = pl.when(pl.col("_pool").fill_null(False)).then(pl.col(c)).otherwise(default) if c in source.columns else default
        if c == "generated":
            expr = pl.lit(True)
        elif c == "n_routes":
            expr = expr.fill_null(0) + 1
        out.append(expr.cast(schema[c]).alias(c))
    return t.select(*CORE, *out)


def prepare(args) -> dict:
    cands = pl.read_parquet(args.candidates)
    ids = pl.read_parquet(args.metric_ids, columns=[*KEYS, "metric_key"])
    old = pl.read_parquet(SHORT, columns=[*KEYS, "smiles", "formula"])
    cands, ids, old_ids, report = identity_cleanup(cands, ids, old, args.workers)
    write(ids, args.out / "new_metric_ids.parquet")
    write(old_ids, args.out / "old_metric_ids.parquet")
    pool = matches(POOL, cands.select(KEYS), [c for c in pl.read_parquet_schema(POOL) if c != "is_true"])
    meta = metadata(cands, pool, pl.read_parquet_schema(SHORT))
    write(meta, args.out / "prepared_rows.parquet")
    report["metadata_pool_hits"] = pool.height
    for name, path, columns in (("inverse", INV, INV_COLS), ("analog", ANA, ANA_COLS)):
        cached, missing = reuse_scores(cands, pool, matches(path, cands.select(KEYS)), columns)
        write(cached, args.out / f"{name}_cached.parquet")
        write(missing, args.out / f"{name}_missing.parquet")
        report[f"{name}_cached"] = cached.height
        report[f"{name}_missing"] = missing.height
    # The union scorer's original source spellings, in its construction order.
    fwd_sources = pl.concat([pl.read_parquet(ROOT / "data/eval_v2g/shortlist_v3_frag_nosid_f.parquet", columns=[*KEYS, "smiles"]),
                             pl.read_parquet(P1 / "fwd_missing_candidates.parquet", columns=[*KEYS, "smiles"])])
    fwd_sources = fwd_sources.unique(KEYS, keep="first", maintain_order=True)
    cached, missing = reuse_scores(cands, fwd_sources, matches(FWD, cands.select(KEYS)), FWD_COLS)
    write(cached, args.out / "forward_cached.parquet")
    write(missing, args.out / "forward_missing.parquet")
    report.update(forward_cached=cached.height, forward_missing=missing.height)
    lib = matches(LIB, cands.select(KEYS))
    write(cands.select(KEYS).join(lib, on=KEYS, how="left", validate="1:1"), args.out / "library.parquet")
    return report


def cpu(args) -> dict:
    from casmi.analogs import analog_features
    from casmi.envprior import EnvCounts, env_scores

    cands = pl.read_parquet(args.out / "prepared_rows.parquet")
    missing = pl.read_parquet(args.out / "analog_missing.parquet")
    if missing.height:
        analogs = pl.read_parquet(ANALOGS)
        structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"])
        scored = analog_features(missing, analogs, structures.cast({"mol_id": pl.Int64}), args.workers)
    else:
        scored = pl.read_parquet(args.out / "analog_cached.parquet").head(0)
    write(scored, args.out / "analog_new.parquet")
    stored = pl.read_parquet(ENV).select("ik14", *ENV_COLS).unique("ik14", keep="first", maintain_order=True)
    known = cands.select(KEYS).join(stored, on="ik14", how="inner", validate="m:1")
    miss = cands.join(known.select(KEYS), on=KEYS, how="anti")
    new = env_scores(miss, EnvCounts.load(ROOT / "data/tmp/v10_iso/envprior.npz"), args.workers) if miss.height else known.head(0)
    write(pl.concat([known, new]).sort(KEYS), args.out / "environment.parquet")
    return {"analog_new_rows": scored.height, "env_cached_rows": known.height, "env_new_rows": new.height}


def neural(args) -> dict:
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(args.out / "compiler_cache/inductor"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(args.out / "compiler_cache/triton"))
    import torch

    from casmi.device import amp_dtype
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    if not torch.cuda.is_available():
        raise RuntimeError("queued CUDA scoring required; no neural CPU fallback")
    torch.set_num_threads(8)
    cands = pl.read_parquet(args.out / f"{args.mode}_missing.parquet")
    qids = pl.read_parquet(args.out / "prepared_rows.parquet", columns=["qid"])["qid"].unique().sort()
    cands = cands.filter(pl.col("qid").is_in(qids.gather_every(args.shards, args.shard).implode())).sort(KEYS)
    queries = read_queries(ROOT / "data/splits/queries.parquet").filter(pl.col("qid").is_in(cands["qid"].unique().implode()))
    if cands.height == 0:
        scored = pl.read_parquet(args.out / f"{args.mode}_cached.parquet").head(0)
    elif args.mode == "inverse":
        from casmi.inverse.score import load_inverse, score_joint

        model, cfg = load_inverse(ROOT / "runs/inverse/v3_mined8x/best.pt", torch.device("cuda"))
        scored = score_joint(model, cfg, cands, queries, SpectrumStore(), torch.device("cuda"),
                             args.workers, capture=True)
    else:
        from casmi.forward.score import forward_scores

        scored = forward_scores(ROOT / "runs/forward/v2/best.pt", cands,
                                dict(queries.select("qid", "spectra").iter_rows()), SpectrumStore(), args.workers)
    write(scored, args.out / f"{args.mode}_new_{args.shard:02d}of{args.shards:02d}.parquet")
    return {"rows": cands.height, "queries": cands["qid"].n_unique(), "dtype": str(amp_dtype()),
            "compiled": True, "shard": args.shard, "shards": args.shards}


def merge(args) -> dict:
    rows = pl.read_parquet(args.out / "prepared_rows.parquet")
    check_stage(args, "cpu")
    for mode in ("inverse", "forward"):
        for i in range(args.shards):
            check_stage(args, mode, i, args.shards)
    for name, columns in (("inverse", INV_COLS), ("forward", FWD_COLS), ("analog", ANA_COLS)):
        parts = [pl.read_parquet(args.out / f"{name}_cached.parquet")]
        parts += ([pl.read_parquet(args.out / f"{name}_new_{i:02d}of{args.shards:02d}.parquet") for i in range(args.shards)]
                  if name != "analog" else [pl.read_parquet(args.out / "analog_new.parquet")])
        scores = pl.concat(parts)
        unique_keys(scores)
        if rows.select(KEYS).join(scores.select(KEYS), on=KEYS, how="anti").height or scores.height != rows.height:
            raise ValueError(f"{name} scoring does not cover exactly the retained candidates")
        rows = rows.join(scores.select(*KEYS, *columns), on=KEYS, how="left", validate="1:1")
    for filename in ("library.parquet", "environment.parquet"):
        rows = rows.join(pl.read_parquet(args.out / filename), on=KEYS, how="left", validate="1:1")
    if set(TARGETS) & set(rows.columns):
        raise ValueError("target fields reached evidence producer")
    expected = set(pl.read_parquet_schema(SHORT)) - {*TARGETS, "fwd_readout"}
    if set(rows.columns) != expected:
        raise ValueError(f"evidence schema mismatch: missing {expected-set(rows.columns)}, extra {set(rows.columns)-expected}")
    rows = rows.select([c for c in pl.read_parquet_schema(SHORT) if c in expected]).cast(
        {c: t for c, t in pl.read_parquet_schema(SHORT).items() if c in expected})
    write(rows.sort(KEYS), args.out / "new_rows_evidence.parquet")
    return {"rows": rows.height, "queries": rows["qid"].n_unique(),
            "nulls": rows.null_count().to_dicts()[0], "fwd_readout": "omitted for matched uniform ablation"}


def stage_files(args) -> list[Path]:
    if args.mode == "prepare":
        names = ["prepared_rows", "new_metric_ids", "old_metric_ids", "library"]
        names += [f"{m}_{kind}" for m in ("inverse", "forward", "analog") for kind in ("cached", "missing")]
    elif args.mode == "cpu":
        names = ["analog_new", "environment"]
    elif args.mode == "merge":
        names = ["new_rows_evidence"]
    else:
        names = [f"{args.mode}_new_{args.shard:02d}of{args.shards:02d}"]
    return [args.out / f"{n}.parquet" for n in names]


def check_stage(args, mode: str, shard: int = 0, shards: int = 1) -> None:
    suffix = f"_{shard:02d}of{shards:02d}" if mode in ("inverse", "forward") else ""
    saved = json.loads((args.out / f"{mode}{suffix}.json").read_text())
    prepare = json.loads((args.out / "prepare.json").read_text())
    for key in ("candidate_sha256", "metric_ids_sha256", "source_sha256", "prepared_rows_sha256"):
        if saved[key] != prepare[key]:
            raise ValueError(f"{mode} has stale {key}")
    if mode in ("inverse", "forward") and (saved["shard"], saved["shards"]) != (shard, shards):
        raise ValueError(f"{mode} has a different query partition")
    if any(digest(Path(path)) != sha for path, sha in saved["outputs"].items()):
        raise ValueError(f"{mode} output changed after completion")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["prepare", "cpu", "inverse", "forward", "merge"])
    ap.add_argument("--candidates", type=Path, default=SOURCE / "new_rows.parquet")
    ap.add_argument("--metric-ids", type=Path, default=SOURCE / "provenance.parquet")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    if not 0 <= args.shard < args.shards:
        raise ValueError("shard must be in [0, shards)")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    result = {"mode": args.mode, "source_sha256": digest(Path(__file__)),
              "candidate_sha256": digest(args.candidates), "metric_ids_sha256": digest(args.metric_ids)}
    if args.mode != "prepare":
        saved = json.loads((args.out / "prepare.json").read_text())
        if any(saved[k] != result[k] for k in ("source_sha256", "candidate_sha256", "metric_ids_sha256")):
            raise ValueError("prepared candidates were made from different inputs or code")
        check_stage(args, "prepare")
    prepared_digest = digest(args.out / "prepared_rows.parquet") if args.mode != "prepare" else None
    spectra_inputs = list((ROOT / "data/corpus/spectra_store").iterdir())
    query_inputs = [ROOT / "data/splits/queries.parquet", *spectra_inputs]
    references = {"prepare": [SHORT, POOL, INV, FWD, ANA, LIB,
                              ROOT / "data/eval_v2g/shortlist_v3_frag_nosid_f.parquet",
                              P1 / "fwd_missing_candidates.parquet"],
                  "cpu": [ENV, ROOT / "data/tmp/v10_iso/envprior.npz", ANALOGS,
                          ROOT / "data/corpus/structures.parquet"],
                  "inverse": [ROOT / "runs/inverse/v3_mined8x/best.pt", ROOT / "src/casmi/inverse/score.py",
                              ROOT / "src/casmi/inverse/model.py", *query_inputs],
                  "forward": [ROOT / "runs/forward/v2/best.pt", ROOT / "src/casmi/forward/score.py",
                              ROOT / "src/casmi/forward/model.py", *query_inputs], "merge": []}
    result["references"] = {str(path): digest(path) for path in references[args.mode]}
    result.update({"prepare": prepare, "cpu": cpu, "inverse": neural, "forward": neural, "merge": merge}[args.mode](args))
    if (result["source_sha256"] != digest(Path(__file__)) or result["candidate_sha256"] != digest(args.candidates)
            or result["metric_ids_sha256"] != digest(args.metric_ids)
            or (prepared_digest is not None and prepared_digest != digest(args.out / "prepared_rows.parquet"))
            or any(digest(Path(path)) != sha for path, sha in result["references"].items())):
        raise ValueError("scoring inputs or source changed during execution")
    result["prepared_rows_sha256"] = digest(args.out / "prepared_rows.parquet")
    result["outputs"] = {str(path): digest(path) for path in stage_files(args)}
    result["seconds"] = time.monotonic() - started
    suffix = f"_{args.shard:02d}of{args.shards:02d}" if args.mode in ("inverse", "forward") else ""
    (args.out / f"{args.mode}{suffix}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
