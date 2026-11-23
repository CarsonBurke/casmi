"""The serve-time render read: kaggle's domain-token read (token_read.py, 22716) over the rendered arms of
render_rescore.py beside 22716's unrendered own, qtof and unknown. Each arm's inv_mean alone ranks each query's
shortlist; best-of-spellings RR@25 and full RR by pool and stratum, paired against own and against qtof, with
family-cluster bootstrap 90% intervals (token_read.boot).

    render_read.py RENDER_DIR   (PYTHONPATH=<kaggle worktree src>:<kaggle worktree>; writes read.json, per_query.parquet)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

KAGGLE = Path("/home/marvin/Documents/repositories/casmi/.worktrees/kaggle")
sys.path.insert(0, str(KAGGLE / "scripts/kaggle"))
import token_read  # noqa: E402  (puts the ranker lab on the path)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from casmi.bench.__main__ import query_rr  # noqa: E402

lab = token_read.lab
TOKEN = Path("/home/marvin/Documents/repositories/casmi/data/tmp/kaggle_20261122/token")
PLAIN = ("own", "qtof", "unknown")
RENDERED = ("render_own", "render_qtof", "render_unknown")
ARMS = PLAIN + RENDERED
BASES = ("own", "qtof")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("render", type=Path)
    args = ap.parse_args()
    plain = pl.read_parquet(TOKEN / "scores.parquet", columns=["qid", "ik14", *(f"inv_mean_{a}" for a in PLAIN)])
    rendered = pl.read_parquet(args.render / "scores.parquet", columns=["qid", "ik14", *(f"inv_mean_{a}" for a in RENDERED)])
    if not plain.select("qid", "ik14").equals(rendered.select("qid", "ik14")):
        raise SystemExit("the rendered rows are not 22716's, in order")
    scores = pl.concat([plain, rendered.drop("qid", "ik14")], how="horizontal")
    rows = pl.read_parquet(lab.R.assemble(lab.NET), columns=["qid", "ik14"])
    if not rows.select(pl.col("qid").cast(pl.UInt32), "ik14").equals(scores.select("qid", "ik14")):
        raise SystemExit("the rescore's rows are not the lab shortlist's, in order")
    b, listed, idx, _, _, q = lab.read_base("all")
    bench = {a: lab.R.to_bench(b, scores[f"inv_mean_{a}"].to_numpy().astype(np.float64), listed, idx) for a in ARMS}
    per = pl.concat([query_rr(b, bench, "all"), q], how="horizontal")
    per = per.with_columns(pl.when(pl.col(a) >= 1 / 25).then(pl.col(a)).otherwise(0.0).alias(f"{a}@25") for a in ARMS)
    per.write_parquet(args.render / "per_query.parquet")
    report = {"queries": per.height, "token_scores": str(TOKEN / "scores.parquet")}
    for metric in ("@25", ""):
        rr = report.setdefault(f"rr{metric}", {})
        for key in ("pool", "unit"):
            for (g,), part in per.group_by(key, maintain_order=True):
                rr[g] = {a: float(part[f"{a}{metric}"].mean()) for a in ARMS} | {"n": part.height}
                fam = part["family"].to_numpy()
                for base in BASES:
                    delta = report.setdefault(f"delta_vs_{base}{metric}", {}).setdefault(g, {})
                    for a in ARMS:
                        if a != base:
                            x = (part[f"{a}{metric}"] - part[f"{base}{metric}"]).to_numpy()
                            delta[a] = {"mean": float(x.mean()), "ci90": token_read.boot(x, fam)}
    (args.render / "read.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("queries", "rr@25")}, indent=1))


if __name__ == "__main__":
    main()
