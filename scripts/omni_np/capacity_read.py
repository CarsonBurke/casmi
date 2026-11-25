"""Compare same-dose native and widened likelihood precursors on fixed Omni panels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from scripts.omni_np import evaluate as read
from scripts.omni_np.kin2_audit import FIRST, SEALED
from scripts.omni_np.v5_diagnose import strict_w1_copies
from scripts.setrank import current_w1

BASE = SEALED / "v4-mle/ema_16477.pt"
WIDE = SEALED / "wide-mle/ema_16477.pt"
BASE_NAME, WIDE_NAME = "omni-v4-mle", "omni-v4-wide"


def w1(data):
    queries, roster, paths, _ = current_w1.current_rows(data)
    copies, exposure = strict_w1_copies(data)
    archive = data / "tmp/w1_autopsy_20261125/forward-complement-sealed"
    proof, cells = archive / "read.json", archive / "per-query.parquet"
    if receipt.file_digest(cells) != json.loads(proof.read_text())["outputs"][cells.name]:
        raise ValueError("the signed forward-complement cell labels changed")
    skf = (pl.read_parquet(cells, columns=["qid", "cls", "guarded", "truth_same_key"])
           .select("qid", skf=pl.col("guarded") & (pl.col("cls") == "C2") & ~pl.col("truth_same_key")))
    inputs = [*paths.values(), exposure, proof, cells]
    results = []
    for source in current_w1.SOURCES:
        pack = data / "e2s/omni" / source
        rows = roster.filter(pl.col("source") == source).select(*read.ID, "mkey")
        for tag, name, ckpt in (("native", BASE_NAME, BASE), ("wide", WIDE_NAME, WIDE)):
            score, meta = read.score_path(pack, name, ckpt)
            inputs.extend((score, meta))
            rows = read.join_score(rows, score, tag)
        results.append(rows)
    flags = (queries.with_columns(qualified=~pl.col("qid").is_in(sorted(copies)))
             .join(skf, on="qid", how="left", validate="1:1"))
    rows = (pl.concat(results).join(flags.select("qid", "metric_key"), on="qid", validate="m:1")
            .with_columns(is_true=pl.col("mkey") == pl.col("metric_key")).drop("metric_key"))
    if (len(queries), len(rows), flags["qualified"].sum()) != (2750, 1_370_803, 2726):
        raise ValueError("the frozen W1 comparison changed populations")
    scores = ("native", "wide")
    groups = {"full": pl.lit(True), "copy_qualified": pl.col("qualified")}
    groups |= {f"{pool}/{cell}": pl.col("qualified") & (pl.col("pool") == pool) & (pl.col("cls") == cell)
               for pool, cell in flags.select("pool", "cls").unique().sort(["pool", "cls"]).iter_rows()}
    groups |= {f"{pool}/C2/skF": pl.col("qualified") & (pl.col("pool") == pool) & pl.col("skf").fill_null(False)
               for pool in ("e180", "np", "pub")}
    rr = read.query_rr(flags, rows, scores)
    return read.summaries(rr, groups, scores, (("wide", "native"),)), inputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", choices=("nph1", "w1z"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    panels = FIRST / "eval"
    data = Path("data")
    comp = argparse.Namespace(data=data, pool="z_np", score_name=WIDE_NAME, checkpoint=WIDE,
                              compare_name=BASE_NAME, compare_checkpoint=BASE, pack=[])
    inputs = [BASE, WIDE]
    with usage.Scope() as scope:
        if args.set == "nph1":
            comp.pack = [panels / "np500-db/right", panels / "np500-db/perm"]
            np500, files = read.np500_read(comp)
            inputs.extend(files)
            comp.pack = [panels / "h1"]
            h1, files = read.h1_read(comp)
            inputs.extend(files)
            result = {"np500": np500, "h1": h1}
        else:
            w1_report, files = w1(data)
            inputs.extend(files)
            comp.pack = [panels / "z-np"]
            z, files = read.clean_z_read(comp, (("native", BASE_NAME, BASE),), (("omni_np", "native"),))
            inputs.extend(files)
            result = {"w1": w1_report, "z_np": z}
        digests = {str(p): receipt.file_digest(p) for p in dict.fromkeys(inputs)}
    receipt.write(args.out, {"set": args.set, "inputs": digests, "usage": scope.report(), **result})


if __name__ == "__main__":
    main()
