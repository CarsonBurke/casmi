"""Issue V7 hard negatives from the measured formula of each V4 training owner."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cache
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.cache import locked
from casmi.compile_cache import grant
from casmi.inverse.catalogue import MANIFEST as INVERSE_MANIFEST
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.neuralms.fitdata import V4_CORPUS
from scripts.specworld.encode_union_v7_fold import FORMAT as SLOPE_FORMAT
from scripts.specworld.encode_union_v7_fold import TRAINING_FORMULA_POLICY
from scripts.specworld.evaluate_stage1 import FormulaCatalogue
from scripts.specworld.nominate_union_v7_fold import (
    PAIR_BUDGET,
    TRAIN_DEPTH,
    TRAIN_HEAD,
    TRAIN_TAIL,
    _read,
    load_part,
    source_coefficients,
)
from scripts.specworld.substructure_families import BITS, CATALOGUE_ROOT, CATALOGUE_SHA, ExtraCatalogue
from scripts.specworld.substructure_fold_roles import family_routes
from scripts.specworld.substructure_nominate import formula_buckets, ranked_prefix, score_frontiers
from scripts.specworld.substructure_source import SourceFeatures

FORMAT = "casmi-specreader-v7-negatives-v1"
SAMPLE_DOMAIN = 0xB4AC05FA3859B617
BUCKETS_PER_PART = 16
SCHEMA = {
    "qid": pl.Int64, "metric_key": pl.String, "formula": pl.String, "isomer_row": pl.Int64,
    "source_rank": pl.UInt16, "catalogue_rank": pl.UInt32,
}


class Slopes:
    """Read only the slope rows in the current formula bucket from sealed mmaps."""

    def __init__(self, parts):
        self.parts = parts
        self.stops = np.cumsum([len(part) for part in parts])

    def __getitem__(self, positions):
        indices = np.asarray(positions, dtype=np.int64)
        parts = np.searchsorted(self.stops, indices, side="right")
        out = np.empty((len(indices), BITS), dtype=np.float32)
        for part in np.unique(parts):
            selection = np.flatnonzero(parts == part)
            base = self.stops[part - 1] if part else 0
            out[selection] = self.parts[part][indices[selection] - base]
        return out


@dataclass
class Frontier:
    query: dict
    rows: np.ndarray
    scores: np.ndarray
    seen: set[bytes]
    ordered: np.ndarray = field(init=False)
    head_cursor: int = 0
    tail_cursor: int = 0
    tail_order: np.ndarray | None = None
    head: list = field(default_factory=list)
    tail: list = field(default_factory=list)

    def __post_init__(self):
        self.ordered = ranked_prefix(self.rows, self.scores, min(TRAIN_DEPTH, len(self.rows)))

    def head_probe(self):
        need = TRAIN_HEAD - len(self.head)
        stop = min(len(self.rows), self.head_cursor + need)
        if stop > len(self.ordered):
            self.ordered = ranked_prefix(self.rows, self.scores, min(len(self.rows), stop + TRAIN_HEAD))
        return np.arange(self.head_cursor, stop, dtype=np.int64)

    def tail_probe(self):
        if self.tail_order is None:
            order = np.arange(self.head_cursor, min(TRAIN_DEPTH, len(self.rows)), dtype=np.int64)
            rng = np.random.Generator(np.random.PCG64(SAMPLE_DOMAIN ^ self.query["qid"]))
            self.tail_order = rng.permutation(order)
        return self.tail_order[self.tail_cursor:self.tail_cursor + TRAIN_TAIL - len(self.tail)]


def resolve(frontiers, blocked, read_keys):
    """Find the exact eligible head, then rejection-sample the scored catalogue tail."""
    known = {}
    for lane, probe, cursor in (("head", Frontier.head_probe, "head_cursor"),
                                ("tail", Frontier.tail_probe, "tail_cursor")):
        pending = frontiers
        while pending:
            candidates = [(item, probe(item)) for item in pending]
            candidates = [(item, ranks) for item, ranks in candidates if len(ranks)]
            if not candidates:
                break
            required = np.unique(np.concatenate([item.ordered[ranks] for item, ranks in candidates]))
            missing = np.asarray([row for row in required if row not in known], dtype=np.int64)
            if len(missing):
                known.update(zip(missing, read_keys(missing), strict=True))
            for item, ranks in candidates:
                for rank in ranks:
                    row = item.ordered[rank]
                    key = known[row]
                    if key and key not in blocked and key not in item.seen:
                        item.seen.add(key)
                        getattr(item, lane).append((int(rank) + 1, int(row), key.decode("ascii")))
                setattr(item, cursor, getattr(item, cursor) + len(ranks))
            pending = [item for item, _ in candidates]
    return [
        (item.query["qid"], key, item.query["formula"], row, number, rank)
        for item in frontiers
        for number, (rank, row, key) in enumerate(item.head + sorted(item.tail), 1)
    ]


def open_encoder(encoder, routes, fold, inputs):
    model = _read(inputs, encoder / "manifest.json")
    plan = _read(inputs, encoder / "plan.json", model["plan"])
    if (model["format"] != SLOPE_FORMAT or plan["scope"]["excluded_fold"] != fold
            or plan["bits"] != BITS or plan["view"] != "right" or plan["formula_limit"] != 1
            or plan["formula_policy"] != TRAINING_FORMULA_POLICY or plan["paired_queries"] is not None
            or "profile_parts" in plan or any(model.get(key) != value for key, value in plan.items())):
        raise ValueError("expected a complete one-formula V4 training tape")
    _, keys = family_routes(routes, inputs)
    for artifact in (routes / "manifest.json", routes / "keys.parquet"):
        inputs.bind(artifact, plan["inputs"][str(artifact.resolve())])
    corpus = check_unsealed(V4_CORPUS)
    v4 = _read(inputs, corpus / "manifest.json", plan["inputs"][str((corpus / "manifest.json").resolve())])
    members = pl.read_parquet(inputs.bind(corpus / "members.parquet", v4["outputs"]["members.parquet"]),
                              columns=["mol_id", "formula"]).rename({"mol_id": "qid"})
    blocking = pl.read_parquet(inputs.bind(corpus / "blocked-keys.parquet", v4["outputs"]["blocked-keys.parquet"]))
    blocked = frozenset(key.encode("ascii") for key in blocking["metric_key"])
    owners = (keys.filter(fold=fold).select("qid", truth="metric_key").sort("qid")
              .join(members, on="qid", how="left", validate="1:1", maintain_order="left"))
    qids = pl.read_parquet(inputs.bind(encoder / "queries.parquet", model["outputs"]["queries.parquet"]))
    if (not qids.equals(owners.select("qid")) or owners["formula"].null_count()
            or len(qids) != plan["queries"] or len(qids) != plan["formula_lanes"]):
        raise ValueError("teacher owners differ from the complete signed V4 fold")
    lanes, slopes, position = [], [], 0
    for number, part in enumerate(model["parts"]):
        stop = part["query_stop"]
        if (part["number"] != number or part["folder"] != f"parts/{number:06d}"
                or part["plan"] != model["plan"] or part["query_start"] != position
                or part["lane_start"] != position or part["lane_stop"] != stop or not position < stop <= len(qids)):
            raise ValueError("teacher parts do not partition the measured fold")
        frame, arrays = load_part(encoder, part, qids[position:stop], False, inputs, formula_limit=1)
        if not frame.select("qid", "formula").equals(owners[position:stop].select("qid", "formula")):
            raise ValueError("teacher tape differs from the exact measured formula")
        lanes.append(frame.drop("index"))
        slopes.append(arrays[0])
        position = stop
    if position != len(qids):
        raise ValueError("teacher parts omit members of the measured fold")
    return model, owners, pl.concat(lanes).with_row_index("index"), Slopes(slopes), blocked


def catalogue_plan(store, lanes):
    groups = defaultdict(list)
    gaps = 0
    for (formula,), entries in lanes.group_by("formula", maintain_order=True):
        try:
            group = store.group(formula)
        except KeyError:
            gaps += len(entries)
            continue
        groups[group].extend(entries.iter_rows(named=True))
    return sorted(groups.items()), gaps


def bucket_rows(catalogue, extra, sources, beta, bucket, slopes, truth, blocked, workers, timing):
    before = perf_counter()
    offered = [
        Frontier(query, rows, score, {truth[query["qid"]]})
        for query, rows, _, score in score_frontiers(catalogue, extra, sources, beta, bucket, slopes)
        if len(rows)
    ]
    timing["score_s"] += perf_counter() - before

    def read_keys(rows):
        before = perf_counter()
        out = catalogue.store.metric_keys(rows, workers=workers)
        timing["key_s"] += perf_counter() - before
        timing["key_drawings"] += len(rows)
        return out

    before = perf_counter()
    nominees = resolve(offered, blocked, read_keys)
    timing["resolve_s"] += perf_counter() - before
    return pl.DataFrame(nominees, schema=SCHEMA, orient="row")


def nominate(encoder: Path, source: Path, routes: Path, out: Path, fold: int,
             parts: list[int] | None = None) -> dict:
    if not os.environ.get("MLQ_JOB_ID"):
        raise ValueError("V7 catalogue scoring needs CPU admission")
    encoder, source, routes, out = map(check_unsealed, (encoder, source, routes, out))
    out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with locked(out / ".lock"), usage.Scope() as accounting:
        inputs = Inputs()
        model, owners, lanes, slopes, blocked = open_encoder(encoder, routes, fold, inputs)
        catalogue = FormulaCatalogue(inputs)
        beta = source_coefficients(_read(inputs, source), model, catalogue, inputs)
        inputs.bind(check_unsealed(CATALOGUE_ROOT / INVERSE_MANIFEST), CATALOGUE_SHA)
        sources, extra = SourceFeatures(inputs), ExtraCatalogue(catalogue.store)
        extra.columns = cache(extra.columns)
        workers = min(4, grant())
        truth = {qid: key.encode("ascii") for qid, key in owners.select("qid", "truth").iter_rows()}
        plan, gaps = catalogue_plan(catalogue.store, lanes)
        settings = {
            "format": FORMAT,
            "fold": fold,
            "owners": len(owners),
            "formula_absent_from_catalogue": gaps,
            "drawing_pairs": sum((group.stop - group.start) * len(queries) for group, queries in plan),
            "blocked_keys": len(blocked),
            "policy": {"head": TRAIN_HEAD, "sample": TRAIN_TAIL, "physical_tail_depth": TRAIN_DEPTH,
                       "tail": "uniform V7 identity-winner ranks after the exact head, with exact-key rejection"},
            "inputs": inputs.digests,
            "builder": receipt.file_digest(Path(__file__)),
        }
        saved = out / "plan.json"
        if saved.exists():
            if _read(Inputs(), saved) != settings:
                raise ValueError("resume changed the sealed formula, owner, scoring or sampling law")
        else:
            receipt.write(saved, settings)
        plan_digest = receipt.file_digest(saved)
        part_root = out / "parts"
        part_root.mkdir(exist_ok=True)
        batches = list(batched(formula_buckets(plan, PAIR_BUDGET), BUCKETS_PER_PART))
        if parts and (len(parts) != len(set(parts)) or min(parts) < 0 or max(parts) >= len(batches)):
            raise ValueError(f"part selection must have distinct indices between 0 and {len(batches) - 1}")
        paths, reports = [], []
        for number, buckets in enumerate(batches):
            if parts and number not in parts:
                continue
            name = f"{number:06d}"
            part, part_path = part_root / name, part_root / name / "negatives.parquet"
            if part.exists():
                report = _read(Inputs(), part / "manifest.json")
                if (report["plan"] != plan_digest or report["part"] != number
                        or report["output"] != receipt.file_digest(part_path)):
                    raise ValueError("resume part differs from its sealed catalogue plan")
            else:
                before = perf_counter()
                timing = {"score_s": 0.0, "resolve_s": 0.0, "key_s": 0.0, "key_drawings": 0}
                frame = pl.concat([
                    bucket_rows(catalogue, extra, sources, beta, bucket, slopes, truth, blocked, workers, timing)
                    for bucket in buckets
                ]).sort("qid", "source_rank")
                with TemporaryDirectory(dir=part_root, prefix=f".{name}-") as draft:
                    stage = Path(draft)
                    frame.write_parquet(stage / "negatives.parquet")
                    report = {"part": number, "plan": plan_digest, "rows": len(frame),
                              "owners_with_offers": frame["qid"].n_unique(), "wall_s": perf_counter() - before,
                              "drawing_pairs": sum((group.stop - group.start) * len(queries)
                                                   for bucket in buckets for group, queries in bucket),
                              "timing": timing,
                              "output": receipt.file_digest(stage / "negatives.parquet")}
                    receipt.write(stage / "manifest.json", report)
                    stage.rename(part)
                print(json.dumps({k: report[k] for k in (
                    "part", "rows", "owners_with_offers", "wall_s", "drawing_pairs", "timing",
                )}), flush=True)
            paths.append(part_path)
            reports.append(report)
        report = settings | {
            "parts": reports,
            "planned_parts": len(batches),
            "rows": sum(part["rows"] for part in reports),
            "owners_with_offers": sum(part["owners_with_offers"] for part in reports),
            "wall_s": perf_counter() - started,
            "usage": accounting.report(),
            "complete": not parts,
        }
        if parts:
            return report
        with TemporaryDirectory(dir=out, prefix=".pack-") as draft:
            staged = Path(draft) / "negatives.parquet"
            schema = pl.DataFrame(schema=SCHEMA).to_arrow().schema
            with pq.ParquetWriter(staged, schema, compression="zstd") as writer:
                for path in paths:
                    writer.write_table(pl.read_parquet(path).to_arrow())
            digest = receipt.file_digest(staged)
            staged.replace(out / staged.name)
        report["outputs"] = {"negatives.parquet": digest}
        report["wall_s"] = perf_counter() - started
        report["usage"] = accounting.report()
        receipt.write(out / "manifest.json", report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("encoder", "source", "routes", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--fold", required=True, type=int, choices=range(4))
    parser.add_argument("--part", dest="parts", type=int, action="append",
                        help="score a selected real part and save it for the full run; repeatable")
    report = nominate(**vars(parser.parse_args()))
    print(json.dumps({k: report[k] for k in (
        "fold", "rows", "owners_with_offers", "formula_absent_from_catalogue", "wall_s", "usage",
        "planned_parts", "complete",
    )}), flush=True)


if __name__ == "__main__":
    main()
