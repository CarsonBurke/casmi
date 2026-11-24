"""omni's serve path before and after the held server (`casmi.omni.serve.OmniServer`), on a built table split into
calls as gen's beam and the kaggle kernel make them, and the held server's channels against the table's own read.

After: one `OmniServer` scores every call in turn under a shape family fitted from cold (a fresh file in --work), each
call's seconds by stage (pack, count, layout, graphs, read) and what it compiled. Before: `--before` calls each in its
own process through the CLI of the tree at --before-src (main's: a fit, compile and capture per call). Parity: the
held server's channels joined to the table's recorded read of the same network and precision (scores/<name>_channels
.parquet) on (qid, ik14): the score's absolute difference and, per query, the truth's rank under each.

    python scripts/omni/serve_bench.py --src data/tmp/verifier_20261122/np500/table --read kin2 \
        --ckpt runs/omni/ladder/omni-kin2/ema_2822.pt --calls 4 --work data/tmp/omnirow_20261123/servebench \
        [--before 2 --before-src /path/to/main/src]

--ab A,B,...: the graph-record table's paired before/after in the held server instead. It takes the calls given
(e.g. 0,1). It scores them in ABBA order: map then table on the first, table then map on the next, alternating, so
that the page cache a leg leaves warms the other order on the next call. Each call's channels must be the same
under both; bench.json gets each leg's stage seconds and table bytes. With --pool DIR..., the legs are the window
(A) and each built table's packed store read in place (B, `serve.Pool`), ABBA as above, and then the window again
on each call: the pools' channels are judged by the window's own run-to-run spread, beside them.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl


def calls_of(t: pl.DataFrame, n: int) -> list[pl.DataFrame]:
    """The table's queries in `n` contiguous groups of about equal rows (a query's rows in one call)."""
    per = t.group_by("qid", maintain_order=True).len()
    cut = np.minimum((np.cumsum(per["len"].to_numpy()) - 1) * n // t.height, n - 1)
    group = pl.DataFrame({"qid": per["qid"], "call": cut})
    t = t.join(group, on="qid", how="left", maintain_order="left")
    return [t.filter(pl.col("call") == c).drop("call") for c in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="a built table (evaluate.pack's), rows.parquet beside it")
    ap.add_argument("--read", required=True, help="the table's recorded read to compare with (scores/<read>)")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--calls", type=int, default=4)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)  # compile_cache.SERVE_WORKERS
    ap.add_argument("--before", type=int, default=0, help="calls to time through the CLI at --before-src")
    ap.add_argument("--before-src", type=Path)
    ap.add_argument("--ab", help="calls to score with the table off and on, ABBA order (e.g. 0,1)")
    ap.add_argument("--control", action="store_true", help="--ab's legs both with the table: the read's own spread")
    ap.add_argument("--pool", type=Path, nargs="+", help="--ab's legs the window against each of these built tables "
                    "as the call's pool (`serve.Pool`: --src, or a copy naming its rows' cache rows), then the window "
                    "again: the read's own spread beside the pools'")
    ap.add_argument("--shapes", type=Path, help="a fitted family to start from (copied into --work)")
    a = ap.parse_args()
    if a.pool and (not a.ab or a.control):
        ap.error("--pool is a leg of --ab, and --control has no pool leg")

    import torch

    from casmi.omni.serve import OmniServer

    build = json.loads((a.src / "build.json").read_text())
    store = Path(build["store"])
    recorded = json.loads((a.src / "scores" / f"{a.read}.json").read_text())
    amp = getattr(torch, recorded["precision"])
    smiles = pl.read_parquet(a.src.parent / "rows.parquet", columns=["qid", "ik14", "smiles"])
    keys = pl.read_parquet(a.src / "table.parquet", columns=["qid", "ik14"])
    t = keys.join(smiles.with_columns(pl.col("qid").cast(keys.schema["qid"])), on=["qid", "ik14"], how="left",
                  maintain_order="left")
    assert t["smiles"].null_count() == 0, "rows.parquet lacks a table row's SMILES"
    q = pl.read_parquet(a.src / "queries.parquet", columns=["qid", "spectra"])
    calls = calls_of(t, a.calls)
    a.work.mkdir(parents=True, exist_ok=True)
    out = {"rows": t.height, "calls": [c.height for c in calls], "precision": recorded["precision"],
           "recorded_seconds": recorded["seconds"], "recorded_compile": recorded["network"].get("compile")}

    shapes = a.work / "family.json"
    shapes.unlink(missing_ok=True)
    if a.shapes is not None:
        shapes.write_bytes(a.shapes.read_bytes())
    t0 = time.monotonic()
    server = OmniServer(a.ckpt, store, amp, shapes, a.workers)
    out["server_init_s"] = time.monotonic() - t0
    if a.ab:
        legs = []
        # A warm-up call (a few queries of the first, table on) compiles and captures the count and read graphs and
        # fits whatever the family lacks, so no leg below pays for them.
        first = calls[int(a.ab.split(",")[0])]
        warm = first.filter(pl.col("qid").is_in(first["qid"].unique(maintain_order=True)[:4].implode()))
        c0 = time.monotonic()
        server.score(warm, q, a.work / "warmup")
        legs.append({"warmup": warm.height} | server.last | {"total_s": time.monotonic() - c0})
        print(json.dumps(legs[-1], default=float), flush=True)
        for k, i in enumerate(int(x) for x in a.ab.split(",")):
            pools = {f"pool{n}": str(d) for n, d in enumerate(a.pool or ())}
            if pools:  # window against each pool, ABBA, then the window again: the read's own spread beside them
                order = (("window", *pools) if k % 2 == 0 else (*pools, "window")) + ("window2",)
            else:
                order = ("map", "table") if k % 2 == 0 else ("table", "map")
            got = {}
            for leg in order:
                table = True if a.control else leg != "map"
                server.table = table
                c0 = time.monotonic()
                got[leg] = server.score(calls[i], q, a.work / f"ab{i}{leg}", pools.get(leg))
                legs.append({"call": i, "leg": leg, "pool": pools.get(leg), "table": table} | server.last
                            | {"total_s": time.monotonic() - c0})
                print(json.dumps(legs[-1], default=float), flush=True)
                if leg in pools and server.last["records"] != "pool":
                    raise AssertionError(f"call {i}'s pool leg fell back: {server.last['pool_refused']}")
            pairs = (*(("window", n) for n in pools), ("window", "window2")) if pools else (("map", "table"),)
            for x, y in pairs:
                equal = got[x].equals(got[y])  # nulls equal nulls (channels hold no NaN: `ev.channels`)
                num = [c for c, d in got[x].schema.items() if d.is_numeric()]
                gap = lambda c, g=got, x=x, y=y: (g[x][c].cast(pl.Float64) - g[y][c].cast(pl.Float64)).abs()  # noqa: E731
                diff = {c: (float(gap(c).max() or 0.0), int(gap(c).is_nan().sum()),
                            int((got[x][c].is_null() != got[y][c].is_null()).sum())) for c in num}
                legs.append({"call": i, "pair": [x, y], "channels_equal": equal, "max_abs_diff_nan_nullmismatch": diff})
                print(json.dumps(legs[-1]), flush=True)
        out["ab"] = legs
        out["peak_vram_gib"] = torch.cuda.max_memory_reserved() / 2**30
        (a.work / "bench.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
        print(json.dumps(out, default=float), flush=True)
        return
    got, per = [], []
    for i, c in enumerate(calls):
        c0 = time.monotonic()
        got.append(server.score(c, q, a.work / f"call{i}"))
        per.append(server.last | {"total_s": time.monotonic() - c0})
        print(json.dumps({"call": i, **per[-1]}, default=float), flush=True)
    out["after"] = per
    out["after_total_s"] = time.monotonic() - t0
    out["peak_vram_gib"] = torch.cuda.max_memory_reserved() / 2**30

    want = pl.read_parquet(a.src / "scores" / f"{a.read}_channels.parquet").select("qid", "ik14", want="score")
    truth = pl.read_parquet(a.src.parent / "rows.parquet", columns=["qid", "ik14", "is_true"])
    j = (pl.concat(got).select("qid", "ik14", got="score").join(want, on=["qid", "ik14"], how="inner", validate="1:1")
         .join(truth.with_columns(pl.col("qid").cast(keys.schema["qid"])), on=["qid", "ik14"], how="left"))
    both = j.drop_nulls(["got", "want"])
    d = (both["got"] - both["want"]).abs()
    rank = lambda col: (pl.col(col).rank("max", descending=True).over("qid"))  # noqa: E731
    ranks = both.with_columns(r_got=rank("got"), r_want=rank("want")).filter(pl.col("is_true"))
    out["parity"] = {"rows": j.height, "scored_both": both.height,
                     "null_mismatch": int((j["got"].is_null() != j["want"].is_null()).sum()),
                     "abs_diff": {"max": float(d.max()), "p99": float(d.quantile(0.99)), "mean": float(d.mean())},
                     "rel_diff_max": float((d / both["want"].abs().clip(1e-6)).max()),
                     "truth_rank_equal": float((ranks["r_got"] == ranks["r_want"]).mean()), "truths": ranks.height}
    print(json.dumps({"parity": out["parity"]}), flush=True)
    del server
    torch.cuda.empty_cache()

    before = []
    for i in range(a.before):
        c = calls[i]
        d0 = a.work / f"before{i}"
        d0.mkdir(parents=True, exist_ok=True)
        c.write_parquet(d0 / "t.parquet")
        q.write_parquet(d0 / "q.parquet")
        env = os.environ | {"PYTHONPATH": str(a.before_src)}
        b0 = time.monotonic()
        res = subprocess.run([sys.executable, "-m", "casmi.omni.serve", "--table", str(d0 / "t.parquet"), "--queries",
                              str(d0 / "q.parquet"), "--spectra", str(store), "--ckpt", str(a.ckpt), "--work",
                              str(d0 / "work"), "--out", str(d0 / "c.parquet"), "--precision",
                              {"float16": "fp16", "float32": "fp32", "bfloat16": "bf16"}[recorded["precision"]],
                              "--workers", str(a.workers)], env=env, capture_output=True, text=True, check=True)
        before.append(json.loads(res.stdout.strip().splitlines()[-1]) | {"process_s": time.monotonic() - b0})
        print(json.dumps({"before": i, **before[-1]}, default=float), flush=True)
    out["before"] = before
    (a.work / "bench.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, default=float), flush=True)


if __name__ == "__main__":
    main()
