"""Issue an exact-key V7 formula union and score its fixed wrong-spectrum slate."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cache, lru_cache
from hashlib import blake2b
from heapq import heapify, heappop, heappush
from itertools import batched
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt, usage
from casmi.cache import locked
from casmi.chem import MORGAN_BITS
from casmi.compile_cache import grant
from casmi.fingerprint_bits import _popcount
from casmi.inverse.catalogue import MANIFEST as INVERSE_MANIFEST
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.specworld.encode_union_v7_fold import FORMAT as SLOPE_FORMAT
from scripts.specworld.encode_union_v7_fold import PREFIX, WEIGHTS, WRONG_WEIGHTS, issue_lanes
from scripts.specworld.evaluate_stage1 import FormulaCatalogue
from scripts.specworld.evaluate_substructure_families import candidate_scale, stream_shard
from scripts.specworld.substructure_families import (
    BITS,
    CATALOGUE_ROOT,
    CATALOGUE_SHA,
    ExtraCatalogue,
    packed_nnz,
)
from scripts.specworld.substructure_multiformula import LANE, _allocation_rows, _issue, _pick_score
from scripts.specworld.substructure_nominate import (
    NOMINATION_SCHEMA,
    QUERY,
    exclusions,
    formula_buckets,
    frontier_offers,
    ranked_prefix,
    score_bucket,
    score_frontiers,
)
from scripts.specworld.substructure_source import FEATURES, TABLE, SourceFeatures

FORMAT = "casmi-specworld-v7-fold-nomination-v1"
SOURCE_FORMAT = "casmi.specworld.substructure-fold-source-v1"
PANEL = "v4"
PAIR_BUDGET = 2_000_000
FORMULA_LIMIT = 3
FORMULA_LIMITS = (FORMULA_LIMIT, PREFIX)
SCORER = "posterior_rank"
WRONG_COLUMNS = ("wrong_substructure_ll", "wrong_substructure_score", "wrong_source_rank")
TRAIN_HEAD, TRAIN_TAIL, TRAIN_DEPTH = 32, 8, 512
TRAINING_SAMPLING = {
    "policy": "top32-uniform8-v1", "prefix": TRAIN_HEAD, "tail_samples": TRAIN_TAIL,
    "tail_first_rank": TRAIN_HEAD + 1, "tail_last_rank": TRAIN_DEPTH, "max_emitted": TRAIN_HEAD + TRAIN_TAIL,
}


def _read(inputs, path, expected=None):
    return json.loads(inputs.bind(check_unsealed(path), expected).read_text())


def source_coefficients(source, encoder, catalogue, inputs):
    """Bind the signed source law to exactly this V7 fold and its catalogue."""
    if (source["format"] != SOURCE_FORMAT or source["features"] != list(FEATURES)
            or source["fold_scope"] != encoder["scope"] or source["checkpoint"] != encoder["checkpoint"]):
        raise ValueError("source calibration must bind the same recipient V7 checkpoint and fold")
    beta = np.asarray(source["coef"], dtype=np.float64)
    if beta.shape != (len(FEATURES),) or not np.isfinite(beta).all():
        raise ValueError("invalid signed V7 source calibration")
    prep = [(Path(path), digest) for path, digest in source["inputs"].items() if Path(path).name == "prep.json"]
    if len(prep) != 1:
        raise ValueError("source calibration does not name one guarded reserve preparation")
    guard = _read(inputs, *prep[0])
    store = catalogue.store
    if (guard["fold_scope"] != encoder["scope"]
            or guard["outputs"]["candidates.npz"] not in source["inputs"].values()):
        raise ValueError("source calibration candidates differ from their checked reserve")
    for path in (store.path / "meta.json", TABLE):
        inputs.bind(check_unsealed(path), guard["inputs"][str(path.resolve())])
    return beta


def parts_from_manifest(parts, queries, lanes, *, plan=None, profile=None, queries_per_part=None,
                        formula_limit=FORMULA_LIMIT):
    """Check contiguous coverage of physical owners and lane rows."""
    if formula_limit not in FORMULA_LIMITS:
        raise ValueError("nomination requires a supported formula prefix")
    query_stop = lane_stop = 0
    numbers = range(len(parts)) if profile is None else profile
    if profile is not None and (profile != sorted(set(profile)) or not queries_per_part):
        raise ValueError("invalid encoder profile part selection")
    for number, part in zip(numbers, parts, strict=True):
        if profile is not None:
            start = number * queries_per_part
            if (number < 0 or not query_stop <= start < queries or part["query_start"] != start
                    or part["query_stop"] != min(start + queries_per_part, queries)
                    or part["lane_start"] < lane_stop):
                raise ValueError("encoder profile parts differ from their planned query and lane bounds")
            query_stop, lane_stop = start, part["lane_start"]
        if (part["number"] != number or part["folder"] != f"parts/{number:06d}"
                or part["query_start"] != query_stop or part["lane_start"] != lane_stop
                or plan is not None and part["plan"] != plan
                or not query_stop < part["query_stop"] <= queries
                or not lane_stop <= part["lane_stop"] <= lanes
                or part["lane_stop"] - lane_stop > formula_limit * (part["query_stop"] - query_stop)):
            raise ValueError("encoder parts split or omit the signed recipient roster")
        query_stop, lane_stop = part["query_stop"], part["lane_stop"]
    if profile is None and (query_stop, lane_stop) != (queries, lanes):
        raise ValueError("encoder parts do not cover the complete measured roster")


def _scope(query):
    return query.with_columns(panel=pl.lit(PANEL), bag_id=pl.col("qid"))


def load_part(encoder, part, physical, paired, inputs, *, formula_limit=FORMULA_LIMIT):
    root = check_unsealed(encoder / part["folder"])
    if _read(inputs, root / "part.json") != part:
        raise ValueError("encoder part receipt differs from its sealed manifest")
    named = inputs.bind(check_unsealed(root / "lanes.parquet"), part["outputs"]["lanes.parquet"])
    lanes = pl.read_parquet(named)
    ranks = lanes.rename({"formula_rank": "rank", "formula_posterior": "posterior"})
    if not issue_lanes(physical, ranks, formula_limit=formula_limit).equals(lanes):
        raise ValueError("encoder part lanes differ from their physical query prefix")
    if len(lanes) != part["lane_stop"] - part["lane_start"]:
        raise ValueError("encoder part has less than its full slope assignment")
    arrays = []
    for name in ((WEIGHTS, WRONG_WEIGHTS) if paired else (WEIGHTS,)):
        path = inputs.bind(check_unsealed(root / name), part["outputs"][name])
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.shape != (len(lanes), BITS) or array.dtype != np.float32:
            raise ValueError("invalid V7 lane slope shape")
        arrays.append(array)
    return _scope(lanes).with_row_index("index"), arrays


def ordinal(rows: pl.DataFrame, limit: int) -> pl.DataFrame:
    """Share K across lanes using the already measured posterior-ordinal policy."""
    r = pl.col("lane_rank").cast(pl.Float64)
    utility = pl.col("formula_posterior") / (r * (r + 1))
    return _issue(_pick_score(rows.with_columns(_utility=utility), "_utility", limit).drop("_utility"))


@dataclass
class LaneFrontier:
    query: dict
    rows: np.ndarray
    raw: np.ndarray
    served: np.ndarray
    seen: set
    cursor: int = 0
    picked: list[int] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)

    def priority(self, rank: int) -> tuple[float, int, int]:
        return -self.query["formula_posterior"] / (rank * (rank + 1)), self.query["formula_rank"], rank

    def available(self, limit: int) -> int:
        return min(limit, len(self.picked) + len(self.rows) - self.cursor)


def _next_lane_depths(lanes, need, limit):
    depths = [len(lane.picked) for lane in lanes]
    capacities = [lane.available(limit) for lane in lanes]
    queue = [(*lane.priority(depth + 1), i) for i, (lane, depth, cap) in
             enumerate(zip(lanes, depths, capacities, strict=True)) if depth < cap]
    heapify(queue)
    for _ in range(need):
        if not queue:
            break
        _, _, rank, i = heappop(queue)
        depths[i] = rank
        if rank < capacities[i]:
            heappush(queue, (*lanes[i].priority(rank + 1), i))
    return depths


def _extend_lane_prefixes(requests, key_reader):
    """Fill one exact valid lane prefix, refilling past empty, excluded or duplicate keys."""
    while requests:
        probes = [ranked_prefix(lane.rows, lane.served, lane.cursor + need)[lane.cursor:]
                  for lane, need, _ in requests]
        required, inverse = np.unique(np.concatenate(probes), return_inverse=True)
        keys = key_reader(required)[inverse]
        next_requests = []
        offset = 0
        for (lane, need, query_keys), probe in zip(requests, probes, strict=True):
            for row, key in zip(probe, keys[offset:offset + len(probe)], strict=True):
                if key not in lane.seen:
                    lane.seen.add(key)
                    query_keys.add(key)
                    lane.picked.append(row)
                    lane.keys.append(key.decode("ascii"))
                    need -= 1
            lane.cursor += len(probe)
            offset += len(probe)
            if need and lane.cursor < len(lane.rows):
                next_requests.append((lane, need, query_keys))
        requests = next_requests


def joint_frontier(scored, masks, key_reader, limit):
    """Resolve the monotone global ordinal prefix, probing extra keys only on a shortfall."""
    by_query = defaultdict(list)
    for query, rows, raw, served in scored:
        if len(rows):
            identity = tuple(query[name] for name in QUERY)
            by_query[identity].append(LaneFrontier(query, rows, raw, served, set(masks.get(identity, ())) | {b""}))
    unresolved = [(lanes, set()) for lanes in by_query.values()]
    while unresolved:
        requests, active = [], []
        for lanes, keys in unresolved:
            if len(keys) >= limit:
                continue
            depths = _next_lane_depths(lanes, limit - len(keys), limit)
            wanted = [(lane, depth - len(lane.picked), keys)
                      for lane, depth in zip(lanes, depths, strict=True) if depth > len(lane.picked)]
            if wanted:
                active.append((lanes, keys))
                requests.extend(wanted)
        _extend_lane_prefixes(requests, key_reader)
        # Each round covers the next global priority prefix. Positions lost to
        # exhausted lanes or cross-lane duplicates leave exactly a shortfall.
        unresolved = active
    return [frontier_offers(lane.query, lane.rows, lane.raw, lane.served,
                            np.asarray(lane.picked, dtype=np.int64), lane.keys)
            for lanes in by_query.values() for lane in lanes if lane.picked]


def _plans(store, lanes, lookup=None):
    if lookup is None:
        lookup = store.group
    by_group = defaultdict(list)
    for (formula,), group in lanes.group_by("formula", maintain_order=True):
        try:
            index = lookup(formula)
        except KeyError:
            continue
        by_group[index].extend(group.iter_rows(named=True))
    return sorted(by_group.items())


@njit(cache=True, nogil=True)
def _paired_morgan(packed, lane, slopes):
    """Accumulate the same reversed-byte R2 bit order, once per issued drawing."""
    out = np.zeros(len(packed), dtype=np.float64)
    for i in range(len(packed)):
        for word_id, value in enumerate(packed[i]):
            word = value
            while word:
                bit = _popcount((word - np.uint64(1)) & ~word)
                bit = (word_id * 64 + bit) ^ np.uint64(7)
                out[i] += slopes[lane[i], bit]
                word &= word - np.uint64(1)
    return out


def paired_scores(store, extra, rows, lane, slopes, feature, beta):
    """Evaluate exact catalogue scores only on the physically issued drawings."""
    # Stream the registered extra fingerprint shards in drawing order. Each
    # group has one slope, so the archived kernel writes one value per row.
    unique_lane, lane_at, count = np.unique(lane, return_inverse=True, return_counts=True)
    permutation = np.argsort(lane_at, kind="stable")
    row_off = np.r_[0, np.cumsum(count)]
    group = lane_at[permutation].astype(np.int32)
    fp_by_lane = np.ascontiguousarray(slopes[unique_lane, MORGAN_BITS:])
    db = store.db_row[rows[permutation]]
    order = np.argsort(db)
    physical = db[order]
    if physical[0] < 0 or physical[-1] >= extra.ends[-1]:
        raise ValueError("issued catalogue drawings are outside the pinned extra-bit cache")
    limits = np.r_[0, np.searchsorted(physical, extra.ends)]
    values = np.empty(len(rows), dtype=np.float64)
    extras = np.empty(len(rows), dtype=np.uint16)
    query_off = np.arange(len(row_off))
    for shard, (start, stop) in enumerate(zip(limits[:-1], limits[1:], strict=True)):
        if start == stop:
            continue
        cols = extra.columns(shard)
        base = extra.ends[shard - 1] if shard else 0
        local = physical[start:stop].astype(np.int64) - base
        if (cols["off"][local + 1] <= cols["off"][local]).any():
            raise ValueError("an issued drawing has no signed inverse fingerprint")
        stream_shard(cols["idx"], cols["off"], local, order[start:stop], group, row_off,
                     query_off, row_off, fp_by_lane, values, extras)
    fp = store.fp[rows[permutation]]
    raw = _paired_morgan(fp, lane_at[permutation], slopes[unique_lane])
    raw += values
    raw *= candidate_scale(packed_nnz(fp) + extras)
    served = (raw + feature(store, rows[permutation]) @ beta).astype(np.float32)
    lookup = np.argsort(permutation)
    return raw[lookup].astype(np.float32), served[lookup]


def wrong_rank(rows):
    """Recompute source order on the exact fixed candidate set, leaving missing swaps empty."""
    paired = rows.filter(pl.col("swap_qid").is_not_null())
    ranks = (
        paired.sort(*LANE, "wrong_substructure_score", "isomer_row",
                    descending=[False] * len(LANE) + [True, False])
        .with_columns(lane_rank=pl.col("metric_key").cum_count().over(LANE))
        .with_row_index("_row")
    )
    return rows.join(
        ordinal(ranks, rows["source_rank"].max() or 1).select(
            *QUERY, "metric_key", wrong_source_rank="source_rank",
        ),
        on=[*QUERY, "metric_key"], how="left", validate="1:1", maintain_order="left",
    )


def _sample_tail(qid: int, last: int) -> list[int]:
    if last <= TRAIN_HEAD + TRAIN_TAIL:
        return list(range(TRAIN_HEAD + 1, last + 1))
    # Floyd sampling. Domain-separated keyed draws and rejection avoid modulo bias.
    picked = set()
    for rank in range(last - TRAIN_TAIL + 1, last + 1):
        width = rank - TRAIN_HEAD
        bound = (1 << 64) - (1 << 64) % width
        attempt = 0
        while True:
            digest = blake2b(pack("<qHQ", qid, rank, attempt), digest_size=8, person=b"casmi-v7-k40-v1").digest()
            bits = int.from_bytes(digest, "little")
            if bits < bound:
                break
            attempt += 1
        selected = TRAIN_HEAD + 1 + bits % width
        picked.add(rank if selected in picked else selected)
    return sorted(picked)


def training_slate(rows: pl.DataFrame) -> pl.DataFrame:
    """Select the head and a uniform tail sample from each exact, contiguous right prefix."""
    tail = rows.filter(pl.col("source_rank") > TRAIN_HEAD)
    depths = tail.group_by("qid").agg(pl.col("source_rank").max())
    selected = pl.DataFrame(
        [(qid, rank) for qid, depth in depths.iter_rows() for rank in _sample_tail(qid, depth)],
        schema={"qid": rows.schema["qid"], "source_rank": rows.schema["source_rank"]}, orient="row",
    )
    return pl.concat([rows.filter(pl.col("source_rank") <= TRAIN_HEAD),
                      tail.join(selected, on=["qid", "source_rank"], how="semi", maintain_order="left")])


def nominate_part(physical, lanes, arrays, masks, catalogue, extra, feature, beta, limit, workers, *,
                  plan=None, timing=None, frontier="independent", training_sample=False):
    if training_sample and limit != TRAIN_DEPTH:
        raise ValueError("training sampling requires exact issuance through rank 512")
    if plan is None:
        plan = _plans(catalogue.store, lanes)
    buckets = formula_buckets(plan, PAIR_BUDGET)
    if frontier == "joint":
        scored = (lane for bucket in buckets for lane in score_frontiers(catalogue, extra, feature, beta, bucket,
                                                                       arrays[0]))
        blocks = joint_frontier(scored, masks, lambda at: catalogue.store.metric_keys(at, workers=workers), limit)
    elif frontier == "independent":
        blocks = [block for bucket in buckets for block in
                  score_bucket(catalogue, extra, feature, beta, bucket, arrays[0], masks, limit, workers)]
    else:
        raise ValueError("expected joint or independent exact key frontier")
    offers = pl.concat(blocks) if blocks else pl.DataFrame(schema=NOMINATION_SCHEMA)
    result = ordinal(_allocation_rows(lanes, offers, limit), limit)
    if result.join(
        pl.DataFrame([(qid, key.decode("ascii")) for (_, qid, _), blocked in masks.items() for key in blocked],
                     schema={"qid": pl.Int64, "metric_key": pl.String}, orient="row"),
        on=["qid", "metric_key"], how="semi",
    ).height:
        raise ValueError("an excluded catalogue key entered the V7 fixed slate")
    if timing is not None:
        timing["right_issued"] += len(result)
    if training_sample:
        result = training_slate(result)
    if len(arrays) == 2:
        started = perf_counter()
        result = (result.join(physical, on="qid", how="left", validate="m:1", maintain_order="left")
                  .join(lanes.select(*LANE, "index"), on=LANE, validate="m:1", maintain_order="left"))
        matched = np.flatnonzero(result["swap_qid"].is_not_null().to_numpy())
        raw, served = (np.full(len(result), np.nan, dtype=np.float32) for _ in range(2))
        if len(matched):
            emitted_rows = result["isomer_row"].to_numpy()[matched]
            lane_idx = result["index"].to_numpy()[matched]
            raw[matched], served[matched] = paired_scores(catalogue.store, extra, emitted_rows, lane_idx,
                                                          arrays[1], feature, beta)
            if not np.isfinite(raw[matched]).all() or not np.isfinite(served[matched]).all():
                raise ValueError("issued drawing lacks its matched wrong-spectrum V7 score")
        result = wrong_rank(result.with_columns(
            pl.Series(WRONG_COLUMNS[0], raw, nan_to_null=True),
            pl.Series(WRONG_COLUMNS[1], served, nan_to_null=True),
        ).drop("index"))
        if timing is not None:
            timing["wrong_score_s"] += perf_counter() - started
            timing["wrong_pairs"] += len(matched)
    return result.sort("qid", "metric_key"), sum((g.stop - g.start) * len(q) for g, q in plan)


def _part(path, record, result, pairs):
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}-") as scratch:
        stage = Path(scratch)
        result.write_parquet(stage / "nominations.parquet")
        report = record | {"output": receipt.file_digest(stage / "nominations.parquet"),
                           "offers": len(result), "drawing_pairs": pairs}
        receipt.write(stage / "part.json", report)
        stage.rename(path)
    return report


def _blocks(parts, queries, encoder, paired, inputs, *, formula_limit):
    physical = [queries.slice(part["query_start"], part["query_stop"] - part["query_start"]) for part in parts]
    loaded = [load_part(encoder, part, q, paired, inputs, formula_limit=formula_limit)
              for part, q in zip(parts, physical, strict=True)]
    if len(parts) == 1:
        lanes, arrays = loaded[0]
    else:
        lanes = pl.concat([local.drop("index") for local, _ in loaded]).with_row_index("index")
        arrays = [np.concatenate(views) for views in zip(*(views for _, views in loaded), strict=True)]
    return physical, lanes, arrays, np.r_[0, np.cumsum([len(local) for local, _ in loaded])]


def _partition_result(result, physical, offsets, plan):
    """Restore source encoder parts after exact joint formula-side scoring."""
    counts = np.zeros(offsets[-1], dtype=np.int64)
    for group, requests in plan:
        counts[[request["index"] for request in requests]] = group.stop - group.start
    rows = result["qid"].to_numpy()
    for i, query in enumerate(physical):
        start = np.searchsorted(rows, query["qid"][0], side="left")
        stop = np.searchsorted(rows, query["qid"][-1], side="right")
        yield result.slice(int(start), int(stop - start)), int(counts[offsets[i]:offsets[i + 1]].sum())


def nominate(
    encoder: Path, source: Path, mask: Path, out: Path, *, limit: int,
    mask_sha256: str, parts: list[int] | None = None, block_parts: int = 1, frontier: str = "joint",
    training_sample: bool = False,
) -> dict:
    if not 1 <= limit <= 512 or not 1 <= block_parts <= 4 or not os.environ.get("MLQ_JOB_ID"):
        raise ValueError("nomination needs CPU admission and a pre-registered shared K up to 512")
    if training_sample and limit != TRAIN_DEPTH:
        raise ValueError("training sampling requires exact issuance through rank 512")
    encoder, source, mask, out = map(check_unsealed, (encoder, source, mask, out))
    out.mkdir(parents=True, exist_ok=True)
    with locked(out / ".lock"), usage.Scope() as accounting:
        inputs = Inputs()
        manifest = encoder / "manifest.json"
        if not manifest.exists() and parts is not None:
            manifest = encoder / "profile.json"
        model = _read(inputs, manifest)
        planned = _read(inputs, encoder / "plan.json", model["plan"])
        # The encoder omits the width only for its default five lanes.
        formula_limit = planned.get("formula_limit", PREFIX)
        if (model["format"] != SLOPE_FORMAT or model["bits"] != BITS or model["view"] != "right"
                or formula_limit not in FORMULA_LIMITS
                or any(model.get(key) != value for key, value in planned.items())):
            raise ValueError("expected a signed Top3 or Top5 fold recipient slope tape")
        paired = model["paired_queries"] is not None
        columns = ["qid", "swap_qid"] if paired else ["qid"]
        query_path = inputs.bind(check_unsealed(encoder / "queries.parquet"), model["outputs"]["queries.parquet"])
        queries = pl.read_parquet(query_path, columns=columns)
        if (queries["qid"].dtype != pl.Int64 or not queries["qid"].is_sorted() or queries["qid"].is_duplicated().any()
                or queries["qid"].null_count() or len(queries) != model["queries"]
                or paired and queries["swap_qid"].is_not_null().sum() != model["paired_queries"]):
            raise ValueError("invalid sealed recipient roster")
        profile = planned.get("profile_parts")
        if (profile is not None) != (manifest.name == "profile.json"):
            raise ValueError("encoder profile cannot seal complete fold nominations")
        parts_from_manifest(model["parts"], len(queries), model["formula_lanes"], plan=model["plan"],
                            profile=profile, queries_per_part=planned.get("queries_per_part"),
                            formula_limit=formula_limit)
        available = {row["number"] for row in model["parts"]}
        if parts is not None and (not parts or len(set(parts)) != len(parts)
                                  or not set(parts) <= available):
            raise ValueError("profile requires distinct valid encoder part numbers")
        masks = exclusions(_scope(pl.read_parquet(
            inputs.bind(mask, mask_sha256), columns=["qid", "metric_key"],
        ).cast({"qid": pl.Int64})), _scope(queries))
        catalogue = FormulaCatalogue(inputs)
        beta = source_coefficients(_read(inputs, source), model, catalogue, inputs)
        inputs.bind(check_unsealed(CATALOGUE_ROOT / INVERSE_MANIFEST), CATALOGUE_SHA)
        extra = ExtraCatalogue(catalogue.store)
        extra.columns = cache(extra.columns)
        group = lru_cache(maxsize=32768)(catalogue.store.group)
        feature = SourceFeatures(inputs)
        key_reader = catalogue.store.metric_keys
        timing = {"slope_read_s": 0., "score_s": 0., "write_s": 0., "frontier_key_s": 0.,
                  "frontier_key_calls": 0, "frontier_key_rows": 0, "right_issued": 0,
                  "wrong_score_s": 0., "wrong_pairs": 0}

        def metric_keys(rows, workers):
            started = perf_counter()
            keys = key_reader(rows, workers)
            timing["frontier_key_s"] += perf_counter() - started
            timing["frontier_key_calls"] += 1
            timing["frontier_key_rows"] += len(rows)
            return keys

        catalogue.store.metric_keys = metric_keys
        bind = {
            "format": FORMAT, "scope": model["scope"], "checkpoint": model["checkpoint"],
            "inputs": inputs.digests.copy(), "limit": limit, "formula_limit": formula_limit,
            "policy": SCORER, "frontier": frontier, "queries": len(queries),
            "catalogue_mask": {"digest": inputs.digests[str(mask)], "queries": len(masks)},
            "inputs_code": receipt.source_digests(), "paired_queries": model["paired_queries"],
            "wrong_rank": "posterior ordinal within the issued key set; original recipient formula posterior",
            "queries_file": model["outputs"]["queries.parquet"],
        }
        if training_sample:
            bind["training_sampling"] = TRAINING_SAMPLING
        plan_path = out / "plan.json"
        if plan_path.is_file():
            if json.loads(plan_path.read_text()) != bind:
                raise ValueError("nomination resume cannot substitute any input or the total budget")
        else:
            receipt.write(plan_path, bind)
        plan = receipt.file_digest(plan_path)
        parts_dir = out / "parts"
        parts_dir.mkdir(exist_ok=True)
        receipts = {}
        missing = []
        workers = min(8, grant())
        final = out / "manifest.json"
        for part in model["parts"]:
            if parts is not None and part["number"] not in parts:
                continue
            record = {"source_part": part, "plan": plan, "folder": part["folder"]}
            dest = out / part["folder"]
            if dest.is_dir():
                report = _read(inputs, dest / "part.json")
                if any(report.get(key) != value for key, value in record.items()):
                    raise ValueError("nomination resume part has a different input binding")
                inputs.bind(check_unsealed(dest / "nominations.parquet"), report["output"])
            else:
                if final.is_file():
                    raise ValueError("a completed V7 nomination has lost a sealed output part")
                missing.append(part)
                continue
            receipts[part["number"]] = report
        for block in batched(missing, block_parts):
            started = perf_counter()
            physical, lanes, arrays, offsets = _blocks(block, queries, encoder, paired, inputs,
                                                       formula_limit=formula_limit)
            timing["slope_read_s"] += perf_counter() - started
            started = perf_counter()
            merged = pl.concat(physical) if len(block) > 1 else physical[0]
            local_masks = {key: masks[key] for key in _scope(merged).select(QUERY).iter_rows() if key in masks}
            work = _plans(catalogue.store, lanes, group)
            result, _ = nominate_part(merged, lanes, arrays, local_masks, catalogue, extra,
                                      feature, beta, limit, workers, plan=work, timing=timing, frontier=frontier,
                                      training_sample=training_sample)
            del arrays
            timing["score_s"] += perf_counter() - started
            started = perf_counter()
            for part, (issued, pairs) in zip(block, _partition_result(result, physical, offsets, work), strict=True):
                record = {"source_part": part, "plan": plan, "folder": part["folder"]}
                receipts[part["number"]] = _part(out / part["folder"], record, issued, pairs)
            timing["write_s"] += perf_counter() - started
        ordered = [receipts[number] for number in sorted(receipts)]
        result = bind | {"plan": plan, "parts": ordered, "offers": sum(row["offers"] for row in ordered),
                         "drawing_pairs": sum(row["drawing_pairs"] for row in ordered), "usage": accounting.report()}
        if parts is not None:
            profiled = result | {"profile_parts": parts, "block_parts": block_parts, "timing": timing,
                                 "scored_parts": [row["number"] for row in missing],
                                 "profile_queries": sum(row["source_part"]["query_stop"]
                                                        - row["source_part"]["query_start"] for row in ordered)}
            receipt.write(out / "profile.json", profiled)
            return profiled
        if final.exists():
            saved = _read(inputs, final)
            if any(saved.get(key) != value for key, value in result.items() if key != "usage"):
                raise ValueError("completed V7 nomination changed during resume")
            return saved
        receipt.write(final, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("encoder", "source", "mask", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mask-sha256", required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--training-sample", action="store_true",
                        help="keep ranks 1–32 and sample eight absolute tail ranks from an exact K512 prefix")
    parser.add_argument("--block-parts", type=int, choices=range(1, 5), default=1,
                        help="group adjacent work parts for the same catalogue pass")
    parser.add_argument("--frontier", choices=("joint", "independent"), default="joint")
    parser.add_argument("--part", type=int, action="append", dest="parts",
                        help="profile a real encoder part without sealing the complete fold; repeatable")
    result = nominate(**vars(parser.parse_args()))
    fields = ("queries", "offers", "drawing_pairs", "usage", "profile_queries", "timing")
    print(json.dumps({key: result[key] for key in fields if key in result}), flush=True)


if __name__ == "__main__":
    main()
