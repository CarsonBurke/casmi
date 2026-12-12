"""Frozen W1 five-parent, 20-per-edit selection. Separate genuinely new drawings."""

import argparse
import json
from unittest.mock import patch

import polars as pl

from casmi import usage
from casmi.eval.pool import merge_guided
from casmi.generate import guided

from ..v13.v13_domain_data import check, publish, sha
from .cross_v13_pool import ROOT, STARTS, emit

KEYS = ["qid", "ik14"]


def grow(start, scope):
    p = ROOT / f"pool-{start:03d}.parquet"
    raw = json.loads(p.with_suffix(".json").read_text())
    pool = pl.read_parquet(check(p, raw["pool"]))
    r = ROOT / f"rank-pool-{start:03d}.parquet"
    receipt = json.loads(r.with_suffix(".json").read_text())
    assert receipt["parents"][p.with_suffix(".json").name] == sha(p.with_suffix(".json"))
    rank = pl.read_parquet(check(r, receipt["prices"]))
    assert rank.select(KEYS).equals(pool.select(KEYS))
    refs = guided.reference_smiles(pool.lazy(), rank.lazy(), 5, "score")
    masses = pool.group_by("qid").agg(pl.col("query_mass").first()).sort("qid")
    products = guided.guided(masses, refs, 20, 10, 4)
    grown = merge_guided(pool.with_columns(is_true=pl.lit(False)), products, None, 4).drop("is_true")
    new = grown.join(pool.select(KEYS), on=KEYS, how="anti").sort(KEYS)
    assert len(new) + len(pool) == len(grown)
    dest = ROOT / f"grown-{start:03d}.parquet"
    grown.write_parquet(dest)
    publish(
        dest.with_suffix(".json"),
        scope,
        code=sha(__file__),
        pool=sha(dest),
        rank=sha(r.with_suffix(".json")),
        rows=len(grown),
        new=len(new),
        products=len(products),
    )
    emit(new, start, "new", scope, grown=sha(dest.with_suffix(".json")), guide=sha(__file__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("starts", nargs="+", type=int, choices=STARTS)
    args = parser.parse_args()
    with usage.Scope() as scope:
        catalogue = guided.catalogue_fingerprints(guided.ISOMERS)
        assert catalogue is not None
        with patch.object(guided, "catalogue_fingerprints", return_value=catalogue):
            for start in args.starts:
                grow(start, scope)
    print(scope.report(), usage.process())
