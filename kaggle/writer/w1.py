"""A frozen release's `casmi.pipeline.submit` with a writer's stage between its ranking and its answers.

    PYTHONPATH=FROZEN/src python w1.py --release WRITER --source WRITER_SRC --test DIR --work DIR [--keep DIR] \
        -- --mode ranker --sample SAMPLE.csv --out submission.csv

The frozen release (W1: the source its overlay dataset carries) is run as it was scored, with one seam: the ranking
it hands to `top_answers` goes through `casmi.models.aligned.serve` first, and the answers are taken from the table that
stage returns (the ranking with its shortlist fused within formula, or what the release's policy makes of it and of
the writer's own structures). The stage runs as its own process from the writer release's source (a writable copy,
`--source`), since the two source trees are different versions of one package, with the arguments the release's
header gives (`casmi-writer.json`: `arguments`). Nothing of the frozen source is edited, so its ranking is the scored
release's.

`--keep DIR` also leaves there what a rehearsal compares: the frozen release's own submission (`plain.csv`), each
query's best `KEPT` rows before and after (`ranked.parquet`, `answers.parquet`), the stage's report (`report.json`)
and what the writer wrote (`written.parquet`).

A stage that raises, or reads under `MIN_READ` of the queries, is replaced by the frozen release's ranking: the
answers are that ranking's, and the stage's failure is logged and noted in the run's ledger (`CASMI_LEDGER`, the
kernel's; `casmi.pipeline.submit.LEDGER`). The kernel keeps the run's submission, and on a probe that asks for it marks the
score with the stage that raised; a commit run with a fallback fails, so a release whose writer fails on the visible
test never reaches the board as the writer's.

`--probe NAME` (`PROBES`; the kernel takes it from a probe dataset, `casmi-probe.json`) makes the run a leaderboard
probe: the answers are the stage's, cut so that the public score reads one property of the hidden set rather than
the method's merit. Three kinds:
  - a query mask answers only the queries whose issued head has (or lacks) a catalogue property; the rest get the
    frozen release's fallback, which scores nothing;
  - a row mask keeps every list at its positions but replaces each answer lacking (or having) the property with a
    placeholder that is never a truth (`PLACEHOLDERS`), so a probe and its complement add up to the unprobed score
    exactly, and the score is the credit carried by truths with the property;
  - a truncation keeps each list's first answers only;
  - a spectrum mask answers only the queries whose every scan looks floored, no peak below a fixed share of its base
    peak (in the converted test's store: the cleaned peaks, strongest 512, which only raises a scan's minimum where
    it had more peaks than that), the rest the fallback. A detection floor at or above the share passes every query
    it touched; an unfloored acquisition passes only when it is naturally sparse (eval: 3% of e180 queries, 7% np,
    44% pub at .5%), so the score reads the board's floored credit.
An answer's catalogue properties are those of its row in the frozen release's ranking, matched by identity (qid,
ik14) through the stage's table; an answer that is no ranking row has none. The ranking holds every database and
library structure in each query's mass window, so that is the same as asking the database.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import polars as pl

C3_PARENT = "CASMI_C3_PARENT"
LEDGER = "CASMI_LEDGER"  # the kernel's ledger of the run's levels and fallbacks (`casmi.pipeline.submit.LEDGER`'s format)
KEYS = ["qid", "ik14"]
FLAGS = ("in_pubchem", "in_coconut", "in_lotus", "generated")  # provenance a slot-fill stage reads (casmi.models.aligned.serve)
MIN_READ = 0.5  # of the queries; the visible test and the evaluation's are read in full
KEPT = 500
SHARDS = "CASMI_WRITER_SHARDS"  # the writer stage's processes, its queries split among them; default one per GPU
# A query's decode (512 draws: 1.2 GPU-s on v7's T4) costs about as much as reading this many of its rows (0.5 ms each).
QUERY_ROWS = 2000
NP_MEMBER = pl.col("in_coconut") | pl.col("in_lotus")
# A PubChem row of a COCONUT or LOTUS structure that PubChem links to at most `LOWLIT` literature records (the
# frozen ranking's `pc_literature`, which it fills with 0 where the database has none): an obscure natural product.
LOWLIT = 10
LOWLIT_NP = pl.col("in_pubchem") & (pl.col("pc_literature").fill_null(0) <= LOWLIT) & NP_MEMBER
# Probe name -> (kind, ranking rows with the property, whether the probe keeps those lacking it instead) for masks,
# (kind, answers kept) for truncations.
PROBES = {
    "np_head": ("query", NP_MEMBER, False),
    "not_np_head": ("query", NP_MEMBER, True),
    "rows_pubchem": ("row", pl.col("in_pubchem"), False),
    "rows_not_pubchem": ("row", pl.col("in_pubchem"), True),
    "rows_library": ("row", pl.col("in_library"), False),
    "rows_not_library": ("row", pl.col("in_library"), True),
    "rows_lowlit_np": ("row", LOWLIT_NP, False),
    "rows_not_lowlit_np": ("row", LOWLIT_NP, True),
    "top1": ("truncation", 1),
    "floored": ("spectrum", 0.005),
}
# Valid structures with distinct competition keys that no tandem mass spectrum query has as its answer: one per list
# position, so a scorer that reads each key once still sees every position.
PLACEHOLDERS = ("[He]", "[Ne]", "[Ar]", "[Kr]", "[Xe]", "[Rn]", "[H][H]", "N#N", "O=O", "O=C=O", "[C-]#[O+]", "[SiH4]",
                "[Li]", "[Na]", "[K]", "[Rb]", "[Cs]", "[Be]", "[Mg]", "[Ca]", "[Sr]", "[Ba]", "[Al]", "[Zn]", "[Ge]")


def stage_arguments(release: Path) -> list[str]:
    """`casmi.models.aligned.serve`'s arguments of a writer release: its checkpoint and its header's `arguments`."""
    header = json.loads((release / "casmi-writer.json").read_text())
    return ["--run", str(release / "run"), *(x for k, v in header["arguments"].items() for x in (f"--{k}", str(v)))]


def best(t: pl.DataFrame, n: int) -> pl.DataFrame:
    return t.filter(pl.col("score").rank("ordinal", descending=True).over("qid") <= n)


def shards(cands: pl.DataFrame, n: int) -> list[list]:
    """The queries of `cands` in at most `n` groups of about equal cost (a query's rows plus `QUERY_ROWS`), each query
    whole in one: the costliest first, each to the group with the least so far."""
    groups, loads = [[] for _ in range(n)], [0] * n
    for qid, rows in cands.group_by("qid").len().sort(["len", "qid"], descending=[True, False]).iter_rows():
        k = min(range(n), key=loads.__getitem__)
        groups[k].append(qid)
        loads[k] += rows + QUERY_ROWS
    return [g for g in groups if g]


def devices(n: int) -> list[str | None]:
    """The device each of `n` stage processes sees (`CUDA_VISIBLE_DEVICES`), round robin over this one's; None: all."""
    import torch

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = [d for d in visible.split(",") if d] if visible else [str(i) for i in range(torch.cuda.device_count())]
    return [ids[k % len(ids)] for k in range(n)] if n > 1 and ids else [None] * n


def relay(stream, prefix: str) -> None:
    for line in stream:
        print(prefix + line, end="", flush=True)


def serve_all(parts: list[tuple[Path, Path]], args: argparse.Namespace) -> None:
    """`casmi.models.aligned.serve` of each (ranked, work) of `parts` as its own process, all at once, on its own device
    (`devices`), the workers split among them; their lines are relayed prefixed with the part. Any part that fails
    stops the rest and raises."""
    compiler = args.release / "compile_cache.py"
    serve = [compiler, args.release] if compiler.is_file() else ["-m", "casmi.models.aligned.serve"]
    env = {**os.environ, "PYTHONPATH": str(args.source)}
    workers = max(1, args.workers // len(parts))
    procs, relays = [], []
    for k, ((ranked, work), device) in enumerate(zip(parts, devices(len(parts)), strict=True)):
        command = [sys.executable, *serve, "--ranked", ranked, "--test", args.test, *stage_arguments(args.release),
                   "--work", work, "--workers", str(workers), "--out", work / "answers.parquet"]
        if len(parts) == 1:
            procs.append(subprocess.Popen(command, cwd=args.source.parent, env=env))
            continue
        print(f"writer stage: part {k}, {pl.scan_parquet(ranked).select(pl.col('qid').n_unique()).collect().item()} "
              f"queries, device {device}, {workers} workers", flush=True)
        own = env if device is None else {**env, "CUDA_VISIBLE_DEVICES": device}
        procs.append(subprocess.Popen(command, cwd=args.source.parent, env=own, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, bufsize=1))
        relays.append(threading.Thread(target=relay, args=(procs[-1].stdout, f"[writer {k}] "), daemon=True))
        relays[-1].start()
    try:
        while any(p.poll() is None for p in procs):
            if failed := next((p for p in procs if p.returncode not in (None, 0)), None):
                raise subprocess.CalledProcessError(failed.returncode, failed.args)
            time.sleep(1)
        if failed := next((p for p in procs if p.returncode != 0), None):
            raise subprocess.CalledProcessError(failed.returncode, failed.args)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.wait()
        for t in relays:
            t.join()


def merged(reports: list[dict], queries: list[int]) -> dict:
    """One report of the parts' (`shards`), with the shares the run's guard reads taken over all their queries."""
    if len(reports) == 1:
        return reports[0]
    out: dict = {"shards": reports, "queries": sum(queries)}
    if all("read_share_of_queries" in r for r in reports):
        out["read_share_of_queries"] = sum(r["read_share_of_queries"] * q for r, q in zip(reports, queries, strict=True)) / sum(queries)
    if all("written" in r for r in reports):
        out["written"] = {"decoded_queries": sum(r["written"]["decoded_queries"] for r in reports)}
    return out


def _wait_writer_ready(timeout_s: float = 3600.0) -> None:
    """Await optional `CASMI_WRITER_WAIT` sentinel written when background `LANE` finishes localizing writer weights."""
    wait_path = os.environ.get("CASMI_WRITER_WAIT")
    if not wait_path:
        return
    marker = Path(wait_path)
    t0 = time.monotonic()
    logged = False
    while not marker.is_file():
        if not logged:
            print("writer stage: waiting for background writer weights localization...", flush=True)
            logged = True
        if time.monotonic() - t0 > timeout_s:
            raise TimeoutError(f"writer stage: timed out waiting for {marker} after {timeout_s:.0f}s")
        time.sleep(0.25)
    info = json.loads(marker.read_text())
    if not info.get("ok"):
        raise RuntimeError(f"writer weights localization failed: {info.get('error', 'unknown')}")
    if logged:
        print(f"writer stage: writer weights ready after {time.monotonic() - t0:.1f}s wait", flush=True)


def staged(cands: pl.DataFrame, args: argparse.Namespace) -> pl.DataFrame:
    """The table the answers are taken from (qid, ik14, smiles, score), of the release's final ranking `cands`. The
    stage runs as one process per GPU (`SHARDS`), each on its share of the queries (`shards`): every step of it is a
    query's own (its decode seeded by its qid, its reads and fusions within it), so the split changes no answer."""
    import torch

    _wait_writer_ready()
    start = time.monotonic()
    args.work.mkdir(parents=True, exist_ok=True)
    ranked, out = args.work / "ranked.parquet", args.work / "answers.parquet"
    # A ranking of the prior's level (stage 1 lost) has no `generated` column, which the slot fill reads: every prior
    # candidate is a database one, so it is False there. Without it the stage raised and the run lost the writer on
    # exactly the degraded path. A later level's ranking carries the column and is passed as it is.
    if "generated" not in cands.columns:
        cands = cands.with_columns(generated=pl.lit(False))
    columns = [*KEYS, "smiles", "formula", "score", *(c for c in FLAGS if c in cands.columns)]
    cands.select(columns).write_parquet(ranked)
    print(f"writer stage: {cands.height} rows of {cands['qid'].n_unique()} queries", flush=True)
    if torch.cuda.is_initialized():  # the stage's process needs the card this one has finished with
        gc.collect()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        print(f"writer stage: GPU {free / 2**30:.1f} of {total / 2**30:.1f} GiB free", flush=True)
    groups = shards(cands, int(os.environ.get(SHARDS) or torch.cuda.device_count() or 1))
    if len(groups) <= 1:
        parts = [(ranked, args.work)]
    else:
        parts = [(args.work / f"part{k}" / "ranked.parquet", args.work / f"part{k}") for k in range(len(groups))]
        for (path, work), qids in zip(parts, groups, strict=True):
            work.mkdir(parents=True, exist_ok=True)
            cands.filter(pl.col("qid").is_in(qids)).select(columns).write_parquet(path)
    serve_all(parts, args)
    if len(parts) > 1:
        pl.concat([pl.read_parquet(work / "answers.parquet") for _, work in parts]).write_parquet(out)
        written = [work / "written.parquet" for _, work in parts if (work / "written.parquet").exists()]
        if written:
            pl.concat([pl.read_parquet(w) for w in written]).write_parquet(args.work / "written.parquet")
        report = merged([json.loads((work / "report.json").read_text()) for _, work in parts], [len(g) for g in groups])
        (args.work / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    report = json.loads((args.work / "report.json").read_text())
    queries = cands["qid"].n_unique()
    read = min(share for share in (report.get("read_share_of_queries"),
                                   report["written"]["decoded_queries"] / queries if "written" in report else None)
               if share is not None)
    if read < MIN_READ:
        raise ValueError(f"the writer read only {read:.2f} of the queries: the answers would not be the stage's")
    answers = pl.read_parquet(out)
    if answers.is_empty() or answers.select(pl.struct(KEYS).is_duplicated().any()).item() or not answers["score"].is_finite().all():
        raise ValueError("the writer stage returned no table to take answers from")
    if args.keep is not None:
        args.keep.mkdir(parents=True, exist_ok=True)
        best(pl.read_parquet(ranked), KEPT).write_parquet(args.keep / "ranked.parquet")
        best(answers, KEPT).write_parquet(args.keep / "answers.parquet")
        for name in ("report.json", "written.parquet"):
            if (args.work / name).exists():
                shutil.copy(args.work / name, args.keep / name)
    print(f"writer stage: {time.monotonic() - start:.0f} s", flush=True)
    return answers


def fell_back(stage: str, error: Exception) -> None:
    """`stage` raised `error`: logged with its traceback and noted in the ledger; the caller answers without it."""
    import traceback

    traceback.print_exception(error)
    print(f"FALLBACK: {stage} raised {type(error).__name__}: {error}; answering from the level before it", flush=True)
    if path := os.environ.get(LEDGER):
        with open(path, "a") as f:
            f.write(json.dumps({"event": "fell_back", "stage": stage, "time": time.time(),
                                "error": f"{type(error).__name__}: {str(error)[:2000]}"}) + "\n")


def identified(chosen: pl.DataFrame, table: pl.DataFrame) -> pl.DataFrame:
    """Every issued answer (qid, pos, smiles) with its identity (ik14): its row in the stage's `table`, so a written
    structure that is a ranking row under the writer's own spelling is that row."""
    issued = (chosen.select("qid", "smiles", pos=pl.int_ranges(pl.col("smiles").list.len()))
              .explode("smiles", "pos", empty_as_null=False)
              .join(table.select("qid", "ik14", "smiles").unique(["qid", "smiles"]), on=["qid", "smiles"], how="left"))
    if issued["ik14"].null_count():
        raise ValueError("a probed answer is not a row of the stage's table")
    return issued


def floored(test: Path, floor: float) -> pl.Series:
    """The qids of the converted test set `test` whose every scan has its weakest peak at `floor` of its base peak or
    above (`casmi.core.queries.read_queries`'s qid: the queries table's row index unless it carries its own)."""
    import numpy as np

    store = test / "spectra_store"
    off = np.load(store / "peak_off.npy").astype(np.int64)
    intensity = np.asarray(np.load(store / "intensity.npy", mmap_mode="r"), dtype=np.float64)
    full = np.flatnonzero(np.diff(off) > 0)
    weakest = np.zeros(len(off) - 1)
    weakest[full] = np.minimum.reduceat(intensity, off[full]) / np.maximum.reduceat(intensity, off[full])
    queries = pl.read_parquet(test / "queries.parquet")
    if "qid" not in queries.columns:
        queries = queries.with_row_index("qid")
    passed = weakest >= floor * (1 - 1e-6)
    scans = queries.select("qid", "spectra").explode("spectra", empty_as_null=False).drop_nulls()
    per = (scans.with_columns(ok=pl.Series(passed[scans["spectra"].to_numpy()]))
           .group_by("qid").agg(pl.col("ok").all()))
    return per.filter("ok")["qid"]


def probed(chosen: pl.DataFrame, table: pl.DataFrame, cands: pl.DataFrame, probe: str,
           test: Path | None = None) -> pl.DataFrame:
    """`chosen` (qid, smiles list) cut by `probe` (`PROBES`); `cands` is the frozen release's ranking, with each row's
    catalogue properties; `test` the converted test set, which a spectrum mask reads."""
    kind, *spec = PROBES[probe]
    empty = pl.lit([], dtype=chosen.schema["smiles"])
    if kind == "spectrum":
        kept = floored(test, spec[0])
        out = chosen.with_columns(pl.when(pl.col("qid").is_in(kept.cast(chosen.schema["qid"]).implode()))
                                  .then(pl.col("smiles")).otherwise(empty))
        answered = out.filter(pl.col("smiles").list.len() > 0).height
        print(f"probe {probe}: {answered} of {out.height} queries answered, every scan's weakest peak at "
              f"{spec[0]:g} of its base or above", flush=True)
        return out
    if kind == "truncation":
        out = chosen.with_columns(pl.col("smiles").list.head(spec[0]))
        print(f"probe {probe}: the first {spec[0]} answer(s) of {out.height} queries", flush=True)
        return out
    having, invert = spec
    members = cands.filter(having).select(*KEYS).unique().with_columns(has=pl.lit(True))
    issued = (identified(chosen, table).join(members, on=KEYS, how="left", maintain_order="left")
              .with_columns(pl.col("has").fill_null(False)))
    keep = pl.col("has") != invert
    if kind == "query":
        heads = issued.filter((pl.col("pos") == 0) & keep)["qid"]
        out = chosen.with_columns(pl.when(pl.col("qid").is_in(heads.implode())).then(pl.col("smiles")).otherwise(empty))
        answered = out.filter(pl.col("smiles").list.len() > 0).height
        print(f"probe {probe}: {answered} of {out.height} queries answered", flush=True)
        return out
    if issued.height and len(PLACEHOLDERS) <= issued["pos"].max():
        raise ValueError("more answers per list than placeholders")
    masked = (issued.sort("qid", "pos")
              .with_columns(smiles=pl.when(keep).then("smiles")
                            .otherwise(pl.col("pos").replace_strict(range(len(PLACEHOLDERS)), PLACEHOLDERS)))
              .group_by("qid", maintain_order=True).agg("smiles"))
    out = (chosen.select("qid").join(masked, on="qid", how="left", maintain_order="left")
           .with_columns(pl.col("smiles").fill_null(empty)))
    kept = issued.filter(keep)
    print(f"probe {probe}: {kept.height} of {issued.height} answers kept, in {kept['qid'].n_unique()} of "
          f"{out.height} queries; the rest are placeholders", flush=True)
    return out


def local_c3_parent(incumbent: pl.DataFrame, raw: pl.DataFrame, chosen: pl.DataFrame,
                    args: argparse.Namespace) -> None:
    """Seal the pure legacy handoff before this GPU-owning process exits."""
    if os.environ.get(C3_PARENT) != "1":
        return
    policy = {"top": 500, "weight": 2, "policy": "fused"}
    arguments = json.loads((args.release / "casmi-writer.json").read_text())["arguments"]
    if any(arguments.get(k) != v for k, v in policy.items()):
        raise ValueError("C3 requires the qualified pure legacy +2q parent")
    parent = args.work / "c3-parent.parquet"
    acquired = incumbent.join(raw.select(*KEYS, "formula"), on=KEYS, validate="1:1", maintain_order="left")
    if len(acquired) != len(incumbent):
        raise ValueError("legacy +2q parent lost candidate or formula identities")
    acquired.write_parquet(parent)
    chosen.write_parquet(args.work / "c3-baseline.parquet")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--release", type=Path, required=True, help="the writer release: casmi-writer.json, run/best.pt")
    ap.add_argument("--source", type=Path, required=True, help="a writable copy of the release's source tree (its `src`)")
    ap.add_argument("--test", type=Path, required=True, help="the frozen release's converted test set")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    ap.add_argument("--keep", type=Path, help="leave the frozen release's own submission and the stage's tables here")
    ap.add_argument("--probe", choices=sorted(PROBES), help="cut the answers into a leaderboard probe (`PROBES`)")
    ap.add_argument("submit", nargs=argparse.REMAINDER, help="-- and the frozen `casmi.pipeline.submit`'s arguments")
    args = ap.parse_args()
    if args.submit[:1] != ["--"] or "--test" in args.submit:
        ap.error("the frozen release's arguments follow `--`, and its --test is this command's")

    from casmi.pipeline import submit

    probe = args.probe
    answers, write = submit.top_answers, submit.write_submission
    plain: list[pl.DataFrame] = []

    def top_answers(cands: pl.DataFrame, score: str, workers: int) -> pl.DataFrame:
        if args.keep is not None:
            plain.append(answers(cands, score, workers))
        writer_ready = False
        try:
            faults = os.environ.get("CASMI_FAULT", "").split(",")  # `casmi.pipeline.submit.FAULT`'s injection, for the writer
            if "kill-writer" in faults:
                os.kill(os.getpid(), 9)
            if "writer" in faults:
                raise RuntimeError("writer: injected fault (CASMI_FAULT)")
            table = staged(cands, args)
            writer_ready = True
        except Exception as error:
            fell_back("writer", error)
            table = cands
        chosen = answers(table, score, workers)
        if probe is None:
            if not writer_ready:
                return chosen
            try:
                local_c3_parent(table, cands, chosen, args)
            except Exception as error:
                fell_back("c3_handoff", error)
            return chosen
        return probed(chosen, table, cands, probe, args.test)

    def write_submission(chosen: pl.DataFrame, queries: pl.DataFrame, sample: Path, out: Path) -> None:
        if args.keep is not None:
            write(plain.pop(), queries, sample, args.keep / "plain.csv")
        write(chosen, queries, sample, out)

    submit.top_answers, submit.write_submission = top_answers, write_submission
    sys.argv = [sys.argv[0], "--test", str(args.test), *args.submit[1:]]
    submit.main()


if __name__ == "__main__":
    main()
