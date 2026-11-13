"""Does RAG reference coverage (casmi.forward.rag_relations) fix W1's actual Stage-2 errors?

For each report-set query (casmi.forward.rag_eval set "report", same qids as the eval), the metric keys W1's Stage 2
(data/eval_v2g/ranked_v3frag_g_s2.parquet; a key at its best candidate's score) ranks above the truth (up to 5, the
highest first: the errors) and the 2 just below it (control), with the truth, are measured by the relations
diagnostic's own measurement (`rag_eval._relations_chunk`: serving neighbours, which exclude references listed as
candidates of the same query). Reports, per pool x class, how often each coverage measure orders the truth above an
error rival (ties .5) and above a control rival.

    python scripts/e180fix/rag_errors.py CONFIG [--workers N|auto] [--pool process|thread] [--limit ROWS]

Memory. Everything the workers read is numpy: the stores and the reference pool are memory-mapped files (page cache,
shared by every process), and the neighbour table is cut to the measured rows (a few thousand of the report set's
733,633) before the listed-reference exclusion, whose temporaries were sized by the whole table. The rows to measure
are flat arrays (store rows, CSR spectrum ids) that the forked workers inherit, and a task is a range of indices into
them, so no Python object graph is pickled or shared copy-on-write. The polars frames of the selection are dropped
before forking. With `auto`, the first chunk runs in one worker; its private dirty memory then sizes the pool to half
of what the machine has available (and at most half its CPUs). Each worker's peak and the parent's are logged.
Processes, not threads, by default: the measurement is Python loops over small arrays and a numba kernel compiled
without `nogil`, so threads would hold the GIL; `--pool thread` measures that.
"""
import argparse
import gc
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from casmi.config import parse_config
from casmi.forward import rag_eval
from casmi.forward.rag import RagSettings, ReferenceContext
from casmi.forward.rag_eval import SETS, _relations_chunk, exclude_listed, open_store
from casmi.forward.rag_relations import Coverage
from casmi.forward.reference import Neighbours
from casmi.forward.train import TrainConfig
from casmi.spectra import SpectrumStore
from casmi.usage import Scope, Workers, process

M = Path(__file__).resolve().parents[2]
OUT = M / "data/tmp/e180fix_20261109/rag_errors.parquet"
CHUNK = 50
# The rows to measure, inherited by the forked workers: row i is candidate ROW[i] at store row STORE[i], measured as
# spectra SPEC_IDS[SPEC_OFF[i]:SPEC_OFF[i + 1]].
WORK: dict[str, np.ndarray] = {}


def status_mb(field: str, pid: str = "self") -> float:
    """A /proc/PID/status field (VmRSS, VmHWM) in MB."""
    return int(Path(f"/proc/{pid}/status").read_text().split(f"{field}:")[1].split()[0]) / 1024


def rollup_mb(field: str) -> float:
    """A /proc/self/smaps_rollup field in MB; Private_Dirty is what a forked worker adds to the machine (pages it
    wrote: copied on write or newly allocated), Private_Clean are file pages only it has touched (reclaimable)."""
    line = next(x for x in Path("/proc/self/smaps_rollup").read_text().splitlines() if x.startswith(f"{field}:"))
    return int(line.split()[1]) / 1024


def available_mb() -> float:
    line = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
    return int(line.split()[1]) / 1024


def measure(span: tuple[int, int]) -> tuple[list[dict], dict[str, float]]:
    """Worker: the relations records of rows span[0]:span[1], and this worker's memory after them (`usage`: its
    CPU seconds and peak RSS so far, `casmi.usage.process`)."""
    off, ids = WORK["spec_off"], WORK["spec_ids"]
    work = [(int(WORK["row"][i]), int(WORK["store"][i]), ids[off[i]:off[i + 1]].tolist()) for i in range(*span)]
    recs = _relations_chunk(work)
    mem = {"private_dirty": rollup_mb("Private_Dirty"), "private_clean": rollup_mb("Private_Clean"),
           "hwm": status_mb("VmHWM"), "pid": os.getpid(), "usage": process()}
    return recs, mem


def select(limit: int | None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The rows to measure (truth, errors, controls of each query with an error) and the report candidates."""
    query_path, cand_path, _, _ = SETS["report"]  # only the columns used (the set's SMILES/formula strings are not)
    queries = pl.read_parquet(query_path, columns=["qid", "metric_key", "pool", "cls", "spectra"])
    cand = pl.read_parquet(cand_path, columns=["qid", "ik14", "metric_key", "store_row"]).with_row_index("row")
    w1 = pl.scan_parquet(M / "data/eval_v2g/ranked_v3frag_g_s2.parquet").select(
        pl.col("qid").cast(pl.UInt32), "ik14", "is_true", "rank_score")
    truth = queries.select("qid", pl.col("metric_key").alias("truth_key"))
    # Streamed scans keep only the truth score per query, the rows W1 puts above it, and W1's scores of the report
    # candidates, never the 41M-row table.
    ts = (w1.filter(pl.col("is_true")).group_by("qid").agg(pl.col("rank_score").max().alias("w1_truth"))
          .collect(engine="streaming"))
    above = (w1.join(ts.lazy(), on="qid").filter((pl.col("rank_score") > pl.col("w1_truth")) & ~pl.col("is_true"))
             .select("qid", "ik14", "rank_score").collect(engine="streaming"))
    listed = (w1.join(cand.lazy().select("qid", "ik14", "metric_key"), on=["qid", "ik14"])
              .select("qid", "ik14", "metric_key", "rank_score").collect(engine="streaming"))
    keyed = (pl.concat([listed.select("qid", pl.col("metric_key").alias("key"), "rank_score"),
                        above.join(listed.select("qid", "ik14"), on=["qid", "ik14"], how="anti")
                        .select("qid", (pl.lit("ik:") + pl.col("ik14")).alias("key"), "rank_score")])
             .group_by("qid", "key").agg(pl.col("rank_score").max().alias("w1"))
             .join(truth, on="qid").join(ts, on="qid")
             .with_columns(is_truth=pl.col("key") == pl.col("truth_key"), above=pl.col("w1") > pl.col("w1_truth")))
    print("queries with truth scored:", ts.height, "| keys above truth:", keyed["above"].sum(),
          "| of them measurable (in report candidates):",
          keyed.filter(pl.col("above") & ~pl.col("key").str.starts_with("ik:")).height, flush=True)
    errs = (keyed.filter(pl.col("above")).sort("w1", descending=True).group_by("qid", maintain_order=True).head(5)
            .with_columns(kind=pl.lit("error")))
    ctrl = (keyed.filter(~pl.col("above") & ~pl.col("is_truth")).sort("w1", descending=True)
            .group_by("qid", maintain_order=True).head(2).with_columns(kind=pl.lit("control")))
    tru = keyed.filter(pl.col("is_truth")).with_columns(kind=pl.lit("truth"))
    sel = pl.concat([errs, ctrl, tru]).filter(~pl.col("key").str.starts_with("ik:") & pl.col("qid").is_in(
        errs["qid"].unique().implode()))
    rows = (sel.join(cand.group_by("qid", "metric_key", maintain_order=True).first().rename({"metric_key": "key"}),
                     on=["qid", "key"])
            .join(queries.select("qid", "pool", "cls", "spectra"), on="qid").sort("row"))
    if limit is not None:
        rows = rows.head(limit)
    return rows, cand.select("qid", "store_row", "metric_key")


def relations_state(config: Path, store_rows: np.ndarray, candidates: pl.DataFrame) -> None:
    """`rag_eval._relations_init`'s state, with the serving neighbours of `store_rows` only: exclusion is per row
    (the references listed by queries listing that row), so cutting the table first leaves each row's neighbours
    as they were."""
    cfg = parse_config(TrainConfig(), ["--config", str(config)])
    _, _, store_spec, neighbours_path = SETS["report"]
    full = Neighbours.load(neighbours_path)
    assert full.rows is not None
    keep = np.isin(full.rows, store_rows)
    print(f"neighbour rows kept: {int(keep.sum())} of {len(full.rows)} ({len(np.unique(store_rows))} measured store rows;"
          " a row without one has no reference, as in the full table)", flush=True)
    cut = Neighbours(full.mol[keep], full.sim[keep], full.rows[keep])
    del full
    spectra = SpectrumStore()
    rag_eval._REL.update(store=open_store(store_spec), spectra=spectra,
                         ctx=ReferenceContext(RagSettings(), exclude_listed(cut, candidates)),
                         coverage=Coverage(spectra, cfg.max_peaks, cfg.intensity_power))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--workers", default="auto", help="worker processes, or auto (sized from measured memory)")
    ap.add_argument("--pool", choices=("process", "thread"), default="process")
    ap.add_argument("--limit", type=int, default=None, help="measure the first ROWS rows only (memory calibration)")
    args = ap.parse_args()
    if args.workers != "auto" and int(args.workers) < 1:
        ap.error("--workers must be positive or auto")

    rows, candidates = select(args.limit)
    spectra = rows["spectra"]
    WORK.update(row=rows["row"].to_numpy().astype(np.int64), store=rows["store_row"].to_numpy().astype(np.int64),
                spec_off=np.concatenate([[0], np.cumsum(spectra.list.len().to_numpy())]).astype(np.int64),
                spec_ids=spectra.explode(empty_as_null=False).to_numpy().astype(np.int64))
    rows = rows.drop("spectra")
    print("measuring", rows.height, "rows over", rows["qid"].n_unique(), "error queries", flush=True)
    relations_state(args.config, WORK["store"], candidates)
    del candidates, spectra
    gc.collect()
    print(f"parent before fork: RSS {status_mb('VmRSS'):.0f} MB, private dirty {rollup_mb('Private_Dirty'):.0f} MB, "
          f"peak so far {status_mb('VmHWM'):.0f} MB; available {available_mb():.0f} MB", flush=True)

    spans = [(i, min(i + CHUNK, rows.height)) for i in range(0, rows.height, CHUNK)]
    fork = mp.get_context("fork")
    parts = []
    start = time.monotonic()
    scope = Scope()  # the job's cgroup: every worker, reaped or not
    if args.workers == "auto" and args.pool == "thread":
        workers = max(1, len(os.sched_getaffinity(0)) // 2)  # threads share one copy: memory does not scale
    elif args.workers == "auto":
        with ProcessPoolExecutor(1, mp_context=fork) as ex:
            parts.append(ex.submit(measure, spans[0]).result())
        per_worker = max(parts[0][1]["private_dirty"], 1.0)
        cpus = max(1, len(os.sched_getaffinity(0)) // 2)
        # Half of what is available, against 1.5x the calibrated worker (its caches still grow after one chunk).
        workers = int(max(1, min(cpus, len(spans) - 1, available_mb() * 0.5 // (1.5 * per_worker))))
        print(f"calibration: one worker's private dirty memory {per_worker:.0f} MB after {CHUNK} rows; "
              f"{available_mb():.0f} MB available, {cpus} CPUs: {workers} workers", flush=True)
        spans = spans[1:]
    else:
        workers = int(args.workers)
    if spans:
        pool = (ThreadPoolExecutor(workers) if args.pool == "thread"
                else ProcessPoolExecutor(workers, mp_context=fork))
        with pool as ex:
            parts += list(ex.map(measure, spans))
    seconds = time.monotonic() - start
    recs = [r for part, _ in parts for r in part]
    mems = [m for _, m in parts]
    per_pid = {}
    for m in mems:
        per_pid[m["pid"]] = {k: max(per_pid.get(m["pid"], {}).get(k, 0.0), m[k]) for k in ("private_dirty", "hwm")}
    print(f"{rows.height} rows in {seconds:.0f} s ({rows.height / seconds:.1f} rows/s) on {workers} {args.pool} workers",
          flush=True)
    print(f"worker processes: {len(per_pid)}; per process, max private dirty {max(v['private_dirty'] for v in per_pid.values()):.0f}"
          f" MB, max VmHWM {max(v['hwm'] for v in per_pid.values()):.0f} MB (VmHWM counts shared pages)", flush=True)
    scope.stop()
    usage = {"main": process(), "scope": scope.report()}
    if args.pool == "process":  # a thread's reading is the whole process's: `main` already
        pool_usage = Workers()
        for m in mems:
            pool_usage.add(m["usage"])
        usage["workers"] = pool_usage.report()
    print(f"usage: {json.dumps(usage)}", flush=True)

    t = rows.join(pl.DataFrame(recs, infer_schema_length=None), on="row").with_columns(
        cov_reach=pl.col("cov_same") + pl.col("cov_shifted"))
    if args.limit is None:
        t.write_parquet(OUT)
    covs = ["cov_same", "cov_shifted", "cov_matched", "cov_reach"]
    tr = t.filter(pl.col("kind") == "truth").select("qid", *[pl.col(c).alias(f"{c}_t") for c in covs])
    pairs = t.filter(pl.col("kind") != "truth").join(tr, on="qid").with_columns(
        [(pl.when(pl.col(f"{c}_t") > pl.col(c)).then(1.0).when(pl.col(f"{c}_t") == pl.col(c)).then(0.5)
          .otherwise(0.0)).fill_null(0.5).alias(c) for c in covs])
    pl.Config.set_tbl_rows(40).set_tbl_cols(20).set_tbl_width_chars(250).set_float_precision(3)
    print("pair accuracy of coverage (truth above rival; ties and unmeasured .5):")
    print(pairs.group_by("pool", "cls", "kind").agg(pl.len().alias("pairs"), pl.col("qid").n_unique().alias("queries"),
                                                     *[pl.col(c).mean() for c in covs]).sort("pool", "cls", "kind"))
    print("relation of the truth vs its error rivals:")
    print(t.filter(pl.col("kind") != "control").group_by("pool", "kind", "relation").len()
          .sort("pool", "kind", "relation"))


if __name__ == "__main__":
    main()
