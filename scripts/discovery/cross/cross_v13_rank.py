"""Frozen serving fold means and top-500 admission, before any answer attachment."""

import argparse
import json

import numpy as np
import polars as pl

from casmi import forest, rank, usage

from ..v13.v13_domain_data import MODELS, OVERLAY, check, publish, sha
from .cross_v13_source import ROOT

MANIFEST = "1dcf5959a59102f6b514540a23ebe8d8a376ca3894e312fd1d5a45145b67a11c"


def authenticated(kind, start, field):
    p = ROOT / f"{kind}-{start:03d}.parquet"
    document = json.loads(p.with_suffix(".json").read_text())
    return pl.read_parquet(check(p, document[field])), document


def read(kind, start):
    p, msg = authenticated(kind, start, "pool")
    evidence = p.select(rank.KEYS)
    for side in ("library", "inverse"):
        f, r = authenticated(f"{side}-{kind}", start, "features")
        assert r["pool"] == msg["pool"] and f.select(rank.KEYS).equals(p.select(rank.KEYS))
        evidence = rank.aligned(evidence, f)
    return p, evidence


def slots(table):
    flags = ["in_pubchem", "in_coconut", "in_lotus"]
    result = table.filter(rank.shortlist(500, "score")).select(
        "qid",
        "ik14",
        "smiles",
        "formula",
        "score",
        *flags,
        "generated",
        "guided",
        "in_library",
        "query_mass",
        member=pl.any_horizontal(flags),
        written=pl.lit(False),
    )
    result = result.with_columns(slot=pl.col("score").rank("ordinal", descending=True).over("qid") - 1)
    return result.sort("qid", "slot")


def run(kind, starts, scope):
    models = MODELS / ("ranker_g" if kind == "grown" else "ranker")
    files = json.loads(check(OVERLAY / "casmi-release.json", MANIFEST).read_text())["files"]
    paths = sorted(models.glob("fold*.txt"))
    assert len(paths) == 5
    for p in paths + [rank.__file__, forest.__file__]:
        from pathlib import Path

        check(p, files[str(Path(p).resolve().relative_to(OVERLAY.resolve()))]["sha256"])
    for start in starts:
        pool, evidence = read("pool", start)
        if kind == "grown":
            _, add = read("new", start)
            pool, msg = authenticated("grown", start, "pool")
            evidence = pl.concat([evidence, add], how="vertical_relaxed").sort(rank.KEYS)
        assert pool.select(rank.KEYS).equals(evidence.select(rank.KEYS))
        score = rank.predict(models, rank.aligned(pool, evidence))
        assert np.isfinite(score).all()
        ranked = pool.with_columns(pl.Series("score", score))
        if kind == "grown":
            out = slots(ranked)
            q = pl.read_parquet(ROOT / "query.parquet", columns=["qid", "molecule_id"])
            out = out.join(q, on="qid", how="left", validate="m:1", maintain_order="left")
        else:
            out = ranked.select("qid", "ik14", "score")
        path = ROOT / f"rank-{kind}-{start:03d}.parquet"
        out.write_parquet(path)
        print(start, len(out), flush=True)
        parents = [
            f"{side}{k}-{start:03d}.json"
            for k in (["pool", "new"] if kind == "grown" else ["pool"])
            for side in ("", "library-", "inverse-")
        ]
        if kind == "grown":
            parents.append(f"grown-{start:03d}.json")
        publish(
            path.with_suffix(".json"),
            scope,
            code=sha(__file__),
            models=MANIFEST,
            rows=len(out),
            prices=sha(path),
            parents={j: sha(ROOT / j) for j in parents},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("pool", "grown"))
    parser.add_argument("starts", type=int, nargs="+")
    args = parser.parse_args()
    with usage.Scope() as scope:
        run(args.kind, args.starts, scope)
