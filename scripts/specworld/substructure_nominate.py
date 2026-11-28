"""Nominate catalogue candidates with the V7 posterior and first legacy formula."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.compile_cache import grant
from scripts.frag_physics.roster import Inputs

QUERY = ["panel", "qid", "bag_id"]
V7_ROLES_SHA = "4acb2f5da2dc3e2203742d6d10da94a306a0035908b7009042dd81c54caebbc1"
NOMINATION_SCHEMA = {
    "panel": pl.String, "qid": pl.Int64, "bag_id": pl.Int64, "formula": pl.String,
    "metric_key": pl.String, "source_rank": pl.UInt16, "isomer_row": pl.Int64,
    "substructure_ll": pl.Float32, "substructure_score": pl.Float32,
}


def first_formula(roles: pl.DataFrame, legacy: pl.DataFrame) -> pl.DataFrame:
    """Find the first readable legacy nominee using only its serving rank and formula."""
    nominees = legacy.select(*QUERY, "rank", "formula", "ok")
    nominees = nominees.filter(pl.col("ok") & pl.col("formula").is_not_null() & (pl.col("formula") != ""))
    if nominees["rank"].null_count() or nominees.select(*QUERY, "rank").is_duplicated().any():
        raise ValueError("readable legacy nominees must carry an unambiguous rank")
    first = nominees.sort("rank").unique(QUERY, keep="first").drop("rank", "ok")
    return roles.select(QUERY).join(first, on=QUERY, how="left", validate="1:1", maintain_order="left")


def prepare(prep: Path, legacy: Path, queries: Path, v7: Path, out: Path) -> dict:
    """Replace the formula covariate before querying the frozen posterior."""
    from scripts.specworld.evaluate_substructure_v2 import DENSE_NAMES
    from scripts.specworld.substructure_data import formula_features
    from scripts.specworld.substructure_families import BITS

    inputs = Inputs()
    held = json.loads(inputs.bind(v7 / "encoded/encode.json").read_text())
    if not held.get("candidate_l2") or held["bits"] != BITS:
        raise ValueError("expected the frozen V7 expanded L2 posterior")
    prep_meta = json.loads(inputs.bind(prep / "prep.json").read_text())
    spectra = inputs.bind(prep / "spectral-inputs.npz", held["spectra"])
    roles = pl.read_parquet(inputs.bind(prep / "query-roles.parquet", V7_ROLES_SHA), columns=QUERY)
    if roles.height != held["queries"] or roles.select("panel", "qid").is_duplicated().any():
        raise ValueError("physical query pack differs from the frozen V7 roles")
    nominees = pl.read_parquet(inputs.bind(legacy), columns=[*QUERY, "rank", "formula", "ok"])
    roster = pl.read_parquet(inputs.bind(queries), columns=QUERY)
    if roster.is_empty() or roster.select("panel", "qid").is_duplicated().any():
        raise ValueError("query roster must uniquely name every requested query")
    if (roster.join(roles, on=QUERY, how="anti").height
            or nominees.join(roster, on=QUERY, how="anti").height):
        raise ValueError("query roster or legacy nominees lack signed physical query inputs")
    selected = roles.with_row_index("input_row").join(
        first_formula(roster, nominees), on=QUERY, how="inner", validate="1:1", maintain_order="left",
    )
    available = selected.filter(pl.col("formula").is_not_null())
    if available.is_empty():
        raise ValueError("no selected queries have a readable legacy formula")
    rows = available["input_row"].to_numpy()
    out.mkdir(parents=True, exist_ok=False)
    with np.load(spectra, allow_pickle=False) as raw:
        arrays = {name: raw[name][rows] for name in DENSE_NAMES if name != "formula"}
    formulas = available["formula"].unique(maintain_order=True)
    formula = formula_features(formulas)
    index = dict(zip(formulas, range(len(formulas)), strict=True))
    arrays["formula"] = formula[[index[f] for f in available["formula"]]]
    np.savez(out / "spectral-inputs.npz", **arrays)
    selected.select(*QUERY, "formula").write_parquet(out / "queries.parquet")
    report = {
        "inputs": inputs.digests, "checkpoint": held["checkpoint"],
        "whole_fp_stamp": prep_meta["whole_fp_stamp"], "queries": len(selected),
        "queries_encoded": len(available),
        "outputs": {name: receipt.file_digest(out / name)
                    for name in ("spectral-inputs.npz", "queries.parquet")},
    }
    (out / "prep.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def drawing_winners(scores: np.ndarray, identities: np.ndarray, reps: int) -> np.ndarray:
    """Retain the best-scoring drawing of each catalogue identity."""
    best = np.full(reps, -np.inf, dtype=scores.dtype)
    np.maximum.at(best, identities, scores)
    tied = np.flatnonzero(np.isfinite(scores) & (scores == best[identities]))
    winner = np.full(reps, len(scores), dtype=np.int64)
    np.minimum.at(winner, identities[tied], tied)
    return np.sort(winner[winner < len(scores)])


def ranked_prefix(rows: np.ndarray, scores: np.ndarray, limit: int) -> np.ndarray:
    """Select the highest exact scores, using ascending physical rows for ties."""
    if len(rows) > limit:
        pivot = np.partition(scores, len(scores) - limit)[len(scores) - limit]
        better = np.flatnonzero(scores > pivot)
        tied = np.flatnonzero(scores == pivot)[:limit - len(better)]
        selected = np.r_[better, tied]
        rows, scores = rows[selected], scores[selected]
    return rows[np.lexsort((rows, -scores))]


def nominate_batch(requests, key_reader, limit: int) -> list[tuple[np.ndarray, list[str]]]:
    """Read keys only for rows reaching the frontier and refill after masking or deduplication."""
    resolved = {}
    cursors = [0] * len(requests)
    keys = [[] for _ in requests]
    rows = [[] for _ in requests]
    seen = [set(excluded) | {b""} for _, _, excluded in requests]
    while True:
        offers = []
        for (drawings, scores, _), start, found in zip(requests, cursors, rows, strict=True):
            need = limit - len(found)
            if need and start < len(drawings):
                offers.append(ranked_prefix(drawings, scores, start + need)[start:])
            else:
                offers.append(np.empty(0, np.int64))
        if not any(len(part) for part in offers):
            break
        required = np.unique(np.concatenate(offers))
        missing = np.asarray([row for row in required if row not in resolved], dtype=np.int64)
        if len(missing):
            resolved.update(zip(missing, key_reader(missing), strict=True))
        for i, part in enumerate(offers):
            for row in part:
                key = resolved[row]
                if key not in seen[i]:
                    seen[i].add(key)
                    rows[i].append(row)
                    keys[i].append(key.decode("ascii"))
            cursors[i] += len(part)
    return [(np.asarray(part, dtype=np.int64), k) for part, k in zip(rows, keys, strict=True)]


def exclusions(table: pl.DataFrame, queries: pl.DataFrame) -> dict:
    """Validate query-specific C3 embargo keys, kept separate from ranker inputs."""
    table = table.select(*QUERY, "metric_key")
    if (table.filter(~pl.col("metric_key").str.contains(r"^[A-Z]{14}$").fill_null(False)).height
            or table.join(queries, on=QUERY, how="anti").height):
        raise ValueError("C3 mask contains an invalid key or addresses an unknown query")
    return {role: {key.encode("ascii") for key in group["metric_key"]}
            for role, group in table.group_by(QUERY)}


def formula_buckets(plan, pair_budget=2_000_000):
    """Bound live score pairs while sharing each catalogue pass among same-formula queries."""
    bucket, total = [], 0
    for group, query in plan:
        size = group.stop - group.start
        width = max(1, pair_budget // size)
        for start in range(0, len(query), width):
            part = query[start:start + width]
            pairs = size * len(part)
            if bucket and total + pairs > pair_budget:
                yield bucket
                bucket, total = [], 0
            bucket.append((group, part))
            total += pairs
    if bucket:
        yield bucket


def score_frontiers(catalogue, extra, feature, beta, bucket, weights):
    """Yield physical drawing winners and their exact scores before key resolution."""
    from scripts.specworld.evaluate_substructure_families import candidate_scale, catalogue_extra
    from scripts.specworld.evaluate_substructure_v2 import packed_score
    from scripts.specworld.substructure_families import packed_nnz

    store = catalogue.store
    slopes = [weights[[q["index"] for q in many]] for _, many in bucket]
    packed, row_off, score_off, extra_nnz = catalogue_extra(store, extra, bucket, slopes, count_extra=True)
    for i, ((group, many), coeff) in enumerate(zip(bucket, slopes, strict=True)):
        lo, hi = group.start, group.stop
        fp = store.fp[lo:hi]
        raw = packed_score(fp, coeff[:, :fp.shape[1] * 64])
        raw += packed[score_off[i]:score_off[i + 1]].reshape(hi - lo, len(many))
        raw *= candidate_scale(packed_nnz(fp) + extra_nnz[row_off[i]:row_off[i + 1]])[:, None]
        source = feature(store, np.arange(lo, hi)) @ beta
        served = (raw + source[:, None]).astype(np.float32)
        identities = catalogue.identities(group)
        for j, q in enumerate(many):
            winners = drawing_winners(served[:, j], identities, group.reps)
            yield q, winners + lo, raw[winners, j].astype(np.float32), served[winners, j]


def frontier_offers(query, rows, raw, served, picked, keys):
    selected = np.searchsorted(rows, picked)
    return pl.DataFrame({
        **{name: query[name] for name in (*QUERY, "formula")},
        "metric_key": keys, "source_rank": np.arange(1, len(picked) + 1, dtype=np.uint16),
        "isomer_row": picked, "substructure_ll": raw[selected], "substructure_score": served[selected],
    }, schema=NOMINATION_SCHEMA)


def score_bucket(catalogue, extra, feature, beta, bucket, weights, masks, limit, workers):
    scored = list(score_frontiers(catalogue, extra, feature, beta, bucket, weights))
    frontiers = [(rows, served, masks.get(tuple(q[name] for name in QUERY), ())) for q, rows, _, served in scored]
    winners = nominate_batch(frontiers, lambda at: catalogue.store.metric_keys(at, workers=workers), limit)
    return [frontier_offers(*score, rows, keys) for score, (rows, keys) in zip(scored, winners, strict=True) if len(rows)]


def score(prep: Path, encoded: Path, v7: Path, mask: Path, out: Path, limit: int) -> dict:
    from casmi.data.curated import TABLE
    from scripts.specworld.evaluate_stage1 import FormulaCatalogue
    from scripts.specworld.substructure_families import BITS, CATALOGUE_SHA, ExtraCatalogue
    from scripts.specworld.substructure_source import FEATURES, SourceFeatures

    started = time.perf_counter()
    inputs = Inputs()
    plan_info = json.loads(inputs.bind(prep / "prep.json").read_text())
    encode_path = inputs.bind(encoded / "encode.json")
    model_info = json.loads(encode_path.read_text())
    base = json.loads(inputs.bind(v7 / "encoded/encode.json").read_text())
    laws_path = inputs.bind(v7 / "laws/encode.json")
    laws = json.loads(laws_path.read_text())
    source = json.loads(inputs.bind(v7 / "eval/report.json").read_text())
    if (plan_info["checkpoint"] != model_info["checkpoint"] or base["checkpoint"] != model_info["checkpoint"]
            or laws["checkpoint"] != model_info["checkpoint"]
            or model_info["spectra"] != plan_info["outputs"]["spectral-inputs.npz"]
            or not model_info.get("candidate_l2") or not source.get("candidate_l2")
            or source["inverse_sha"] != CATALOGUE_SHA or source["features"] != list(FEATURES)
            or receipt.file_digest(laws_path) not in source["inputs"].values()
            or laws["weights"] not in source["inputs"].values()):
        raise ValueError("posterior, source calibration and served formula receipts disagree")
    beta = np.asarray(source["coef"], dtype=np.float64)
    if beta.shape != (len(FEATURES),) or not np.isfinite(beta).all():
        raise ValueError("invalid source calibration coefficients")
    queries = pl.read_parquet(inputs.bind(prep / "queries.parquet", plan_info["outputs"]["queries.parquet"]))
    available = queries.filter(pl.col("formula").is_not_null()).with_row_index("index")
    if ("query_row" in queries.columns or "formula_requests" in model_info) and (
        model_info.get("formula_requests") != plan_info["outputs"]["queries.parquet"]
        or model_info.get("formula_lanes") != len(available)
    ):
        raise ValueError("formula slopes were encoded for a different ordered lane tape")
    weights = np.load(inputs.bind(encoded / "query-weights.npy", model_info["weights"]),
                      mmap_mode="r", allow_pickle=False)
    if weights.shape != (len(available), BITS) or not np.isfinite(weights).all():
        raise ValueError("encoded slopes do not address each selected query and bit")
    masks = exclusions(pl.read_parquet(inputs.bind(mask), columns=[*QUERY, "metric_key"]), queries)
    catalogue = FormulaCatalogue(inputs)
    if receipt.file_identity(catalogue.store.path / "fp.npy") != plan_info["whole_fp_stamp"]:
        raise ValueError("catalogue fingerprint store changed since the signed spectral prep")
    feature, extra = SourceFeatures(inputs), ExtraCatalogue(catalogue.store)
    source_flags = inputs.digests[str(TABLE.resolve())]
    if source_flags not in source["inputs"].values():
        raise ValueError("candidate source flags differ from the V7 source calibration")
    by_group, missing = defaultdict(list), 0
    for (formula,), many in available.group_by("formula", maintain_order=True):
        try:
            group = catalogue.store.group(formula)
        except KeyError:
            missing += len(many)
            continue
        by_group[group].extend(many.iter_rows(named=True))
    blocks = []
    for bucket in formula_buckets(by_group.items()):
        blocks.extend(score_bucket(catalogue, extra, feature, beta, bucket, weights, masks, limit, min(8, grant())))
    slate = pl.concat(blocks) if blocks else pl.DataFrame(schema=NOMINATION_SCHEMA)
    out.mkdir(parents=True, exist_ok=False)
    slate.write_parquet(out / "nominations.parquet")
    report = {
        "queries": len(queries), "missing_selected_formula": len(queries) - len(available),
        "formula_absent_from_catalogue": missing, "queries_with_offers": slate.select(QUERY).unique().height,
        "mask_queries": len(masks), "limit": limit, "offers": len(slate), "wall_s": time.perf_counter() - started,
        "inputs": inputs.digests, "nominations": receipt.file_digest(out / "nominations.parquet"),
    }
    if "formula_requests" in model_info:
        report["formula_encode"] = {"path": str(encode_path.resolve()), **inputs.digests[str(encode_path.resolve())]}
    (out / "nomination.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def unsealed_path(value: str) -> Path:
    from casmi.specworld.data import check_unsealed

    return check_unsealed(Path(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prep = stages.add_parser("prepare")
    for name in ("prep", "legacy", "queries", "v7", "out"):
        prep.add_argument("--" + name, type=unsealed_path, required=True)
    encoder = stages.add_parser("encode")
    for name in ("prep", "checkpoint", "out"):
        encoder.add_argument("--" + name, type=unsealed_path, required=True)
    encoder.add_argument("--fp16", action="store_true", help="use the T4 inference precision")
    encoder.add_argument("--formula-requests", type=unsealed_path,
                         help="signed formula lanes whose query_row indexes the distinct physical input rows")
    scorer = stages.add_parser("score")
    for name in ("prep", "encoded", "v7", "mask", "out"):
        scorer.add_argument("--" + name, type=unsealed_path, required=True)
    scorer.add_argument("--limit", type=int, choices=range(1, 513), default=512, metavar="1–512")
    args = vars(parser.parse_args())
    stage = args.pop("stage")
    if stage == "encode":
        import torch

        from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
        from scripts.specworld.evaluate_substructure_families import encode

        fp16 = args.pop("fp16")
        use_expandable_segments()
        use_blocking_sync()
        if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_available():
            parser.error("requires GPU admission")
        if not fp16 and not torch.cuda.is_bf16_supported(including_emulation=False):
            parser.error("requires native BF16 or explicit --fp16")
        manifest = json.loads((args["prep"] / "prep.json").read_text())
        if receipt.file_digest(args["checkpoint"]) != manifest["checkpoint"]:
            parser.error("checkpoint does not match signed formula preparation")
        if receipt.file_digest(args["prep"] / "spectral-inputs.npz") != manifest["outputs"]["spectral-inputs.npz"]:
            parser.error("spectra do not match signed formula preparation")
        requests = args["formula_requests"]
        if requests is not None and receipt.file_digest(requests) != manifest["outputs"]["queries.parquet"]:
            parser.error("formula requests do not match signed formula preparation")
        encode(**args, precision=torch.float16 if fp16 else torch.bfloat16)
    else:
        result = (prepare if stage == "prepare" else score)(**args)
        print(json.dumps({k: v for k, v in result.items() if k != "inputs"}), flush=True)


if __name__ == "__main__":
    main()
