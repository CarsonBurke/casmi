"""Measure bounded, label-free live beam calls under the frozen W1 ABSENT gate."""

from __future__ import annotations

import argparse
import multiprocessing as mp
from itertools import batched
from pathlib import Path
from time import process_time_ns

import polars as pl

from casmi import receipt, usage
from casmi.absent.evolve import Parent, prepare_parents
from casmi.absent.live_beam import BeamPolicy, BeamRequest, BeamResult, nominate_batch
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.compile_cache import grant
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_neighbor_beam import _init, _observations, _sources
from scripts.editsearch.c3_neighbor_w1 import w1_live_inputs
from scripts.editsearch.c3_w1_inject import open_stage

FORMAT = "c3-w1-live-absent-profile-v1"
BUDGET_PCT = (5, 10, 15, 20, 25, 30, 40)
TOTAL = 2750
PROFILE = BeamPolicy(threshold=0.0, complete_open=False)
NOMINEE = {"qid": pl.Int64, "rank": pl.UInt8, "mkey": pl.String, "smiles": pl.String, "move": pl.String, "proxy": pl.Float64}


def requests(gates: pl.DataFrame, max_budget: int = 40) -> pl.DataFrame:
    """Offline budget order over only the label-free pre-injection routing predictions."""
    if gates["qid"].n_unique() != TOTAL or len(gates) != TOTAL or gates["qid"].null_count():
        raise ValueError("gate replay needs the complete signed W1 denominator")
    gates = gates.with_columns(pl.col("p_absent").fill_nan(None))
    if not gates["p_absent"].drop_nulls().is_between(0., 1.).all():
        raise ValueError("invalid native ABSENT probabilities")
    return (gates.filter(pl.col("p_absent").is_not_null()).sort("p_absent", "qid", descending=[True, False])
            .head(TOTAL * max_budget // 100).with_row_index("gate_rank", offset=1))


def _stats(task, result: BeamResult, cpu: float):
    _, query, seeds, incumbents = task
    qid, _, _, _, embargo = query
    raw, novel, keep = result.raw, result.nominees, result.keep
    draws = [{"qid": qid, "rank": rank, "mkey": x.key, "smiles": x.smiles, "move": x.move, "proxy": float(x.proxy)}
             for rank, x in enumerate(raw, 1)]
    new = {x.key for x in novel}
    stats = {"qid": qid, "cpu_s": cpu, "founders": len(seeds), "kept_incumbent": keep,
             "raw": len(raw), "new": len(new), "evicted": len(incumbents) - keep, "eligible": not embargo}
    return stats, draws, [d for d in draws if d["mkey"] in new]


def call_batch(tasks):
    tick = process_time_ns()
    active = [(i, BeamRequest(score, formula or "", _observations(data, spectra[:9]), seeds, incumbents))
              for i, (data, (_, score, formula, spectra, embargo), seeds, incumbents) in enumerate(tasks) if not embargo]
    reads = nominate_batch([request for _, request in active], policy=PROFILE)
    states = dict(zip((i for i, _ in active), reads, strict=True))
    cpu = (process_time_ns() - tick) * 1e-9 / len(tasks)
    return [_stats(task, states.get(i, BeamResult(False, len(task[-1]))), cpu) for i, task in enumerate(tasks)]


def call(task):
    return call_batch((task,))[0]


def profile(data: Path, gates: Path, stage: Path, out: Path, batch_size: int, max_budget: int, *,
            served_only: bool = False) -> None:
    if not 1 <= batch_size <= 64 or max_budget not in BUDGET_PCT:
        raise ValueError("unsupported live beam batch or budget")
    meta, paths = open_stage(stage)
    gate_meta = read_json(gates / "gate.json")
    gate_file = require_digest(gates / "queries.parquet", gate_meta["outputs"]["queries.parquet"])
    issued = pl.read_parquet(gate_file, columns=["qid", "p_absent"]).cast({"qid": pl.Int64})
    selected = requests(issued, max_budget)
    queries, seeds, source = w1_live_inputs(data, selected["qid"], served_only=served_only)
    evidence = read_json(Path(meta["config"]["paths"]["evidence"]))
    if (gate_meta["inputs"]["native_evidence"] != source["native"]["native_evidence"]
            or evidence["outputs"]["bags.parquet"] != gate_meta["inputs"]["native_bags"]):
        raise ValueError("ABSENT scores and live queries use distinct native bags")
    if source["guard"]["w1_queries"] != read_json(Path(meta["config"]["paths"]["eval"]))["inputs"]["source_queries"]:
        raise ValueError("live profile uses a different W1 query authority")
    base = pl.read_parquet(paths["control"], columns=["qid", "key", "rank"]).cast({"qid": pl.Int64})
    selected_base = base.join(selected.select("qid"), on="qid", how="semi")
    incumbents = dict(selected_base.sort("qid", "rank").group_by("qid").agg("key").iter_rows())
    if set(incumbents) != set(selected["qid"].to_list()):
        raise ValueError("a triggered W1 bag lacks a signed incumbent shortlist")
    lookup = selected.join(queries, on="qid", validate="1:1")
    grouped = _sources(seeds).partition_by("qid", as_dict=True)
    with usage.Scope() as scope:
        workers = min(4, grant())
        parents = prepare_parents(seeds["smiles"].unique().to_list(), workers)

        def tasks():
            for query in lookup.select("qid", "p_absent", "formula", "spectra", "exclude_from_strict_w1").iter_rows():
                qid = query[0]
                source_rows = grouped.get((qid,))
                seeds = [Parent(s, k, 1. / rank, parents[s]) for s, k, rank in
                         source_rows.select("smiles", "mkey", "rank").iter_rows()] if source_rows is not None else []
                yield data, query, seeds, incumbents[qid]

        stats, prior, novel = [], [], []
        with mp.get_context("forkserver").Pool(workers, initializer=_init) as pool:
            seen = 0
            for answer in pool.imap_unordered(call_batch, batched(tasks(), batch_size), chunksize=1):
                for numbers, raw, new in answer:
                    stats.append(numbers)
                    prior.extend(raw)
                    novel.extend(new)
                seen += len(answer)
                if seen == len(selected) or seen // 128 > (seen - len(answer)) // 128:
                    print(f"profiled {seen}/{len(selected)} label-blind requests", flush=True)
    info = lookup.select("qid", "gate_rank", "p_absent", "formula", "spectra").join(
        pl.DataFrame(stats), on="qid", validate="1:1").sort("gate_rank")
    summary = []
    budgets = tuple(pct for pct in BUDGET_PCT if pct <= max_budget)
    for pct in budgets:
        used = info.filter(pl.col("gate_rank") <= TOTAL * pct // 100)
        summary.append({"budget_pct": pct, "requests": len(used), "eligible": int(used["eligible"].sum()),
                        "injected_queries": used.filter(pl.col("new") > 0).height, "new": int(used["new"].sum()),
                        "evicted": int(used["evicted"].sum()), "cpu_s": used["cpu_s"].sum(),
                        "p95_call_s": used["cpu_s"].quantile(.95)})
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        info.write_parquet(dest / "cost.parquet")
        pl.DataFrame(prior, schema=NOMINEE).sort("qid", "rank").write_parquet(dest / "raw.parquet")
        pl.DataFrame(novel, schema=NOMINEE).sort("qid", "rank").write_parquet(dest / "novel.parquet")
        signed = receipt.receipt({"gate": gates / "gate.json", "stage": stage / "injection.json"},
                                 {"format": FORMAT, "budgets": budgets, "source": source, "summary": summary,
                                  "founders": "served-only" if served_only else "historical-spec2fp-spectral",
                                  "batch_size": batch_size, "request_cost": "shared batch CPU divided by request count",
                                  "scope": scope.report(), "cached_drawings": len(parents)})
        signed["outputs"] = {f.name: receipt.file_digest(f) for f in dest.iterdir()}
        receipt.write(dest / "profile.json", signed)
    print(summary, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "gates", "stage", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-budget", type=int, default=40)
    ap.add_argument("--served-only", action="store_true")
    a = ap.parse_args()
    profile(a.data.resolve(), a.gates.resolve(), a.stage.resolve(), a.out.resolve(), a.batch_size, a.max_budget,
            served_only=a.served_only)


if __name__ == "__main__":
    main()
