"""Stage 1 masked replay. Reuse direct measurements only for unchanged donor IDs."""

import argparse
import json
from time import perf_counter

import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.chem import morgan_cache
from casmi.compile_cache import grant

from ..v13.v13_domain_data import check, publish, sha
from . import cross_v13_library as literal
from .cross_v13_masked_search import CUTOFF, MASKED, SOURCE, STARTS
from .cross_v13_source import ASSETS, ROOT

KEYS = literal.KEYS
ID = ["qid", "lib_mol_id"]
LIB = {"lib_sim_max": pl.Float64, "lib_sim_mean": pl.Float64, "lib_frag_max": pl.Float64, "lib_n": pl.UInt32}


def references(pin):
    doc = json.loads(check(MASKED / "masked-references.json", pin).read_text())
    assert doc["source"] == SOURCE
    denied = pl.read_parquet(check(MASKED / "masked-references.parquet", doc["references"]))
    hits = pl.read_parquet(check(MASKED / "hits.parquet", doc["hits"]))
    assert hits["qid"].n_unique() == 730 and (hits["sim"] < CUTOFF).all() and (hits["sim"] > 0).all()
    assert hits.rename({"mol_id": "lib_mol_id"}).join(denied, on=ID).is_empty()
    mol = pl.read_parquet(
        ASSETS / "corpus/structures.parquet", columns=["mol_id", "smiles", "train_ik14s"]
    ).cast({"mol_id": pl.Int64})
    a = hits.join(mol, on="mol_id", validate="m:1", maintain_order="left")
    forbidden = denied.explode("train_ik14s", empty_as_null=False).rename({"train_ik14s": "ik14"})
    allowed = (
        a.select("qid", "train_ik14s")
        .explode("train_ik14s", empty_as_null=False)
        .rename({"train_ik14s": "ik14"})
    )
    assert len(a) == len(hits) and allowed.join(forbidden, on=KEYS).is_empty()
    return doc, denied, forbidden, a


def direct(p, kind, start, doc):
    present = p.filter(pl.col("in_library")).select(*KEYS, "lib_mol_id")
    if kind == "new":
        assert present.is_empty()
        return p.select(KEYS).with_columns(pl.lit(None, dtype).alias(col) for col, dtype in LIB.items())
    path = ROOT / f"library-pool-{start:03d}.parquet"
    key = path.with_suffix(".json")
    src = json.loads(check(key, doc["parents"][key.name]).read_text())
    c = pl.read_parquet(check(ROOT / f"pool-{start:03d}.parquet", src["pool"]), columns=[*KEYS, "lib_mol_id"])
    scores = pl.read_parquet(check(path, src["features"]), columns=[*KEYS, *LIB])
    assert c.select(KEYS).equals(scores.select(KEYS))
    old = scores.with_columns(c["lib_mol_id"]).filter(pl.col("lib_mol_id").is_not_null())
    out = p.select(*KEYS, "lib_mol_id").join(
        old, on=[*KEYS, "lib_mol_id"], how="left", validate="1:1", maintain_order="left"
    )
    assert out["lib_n"].is_not_null().equals(p["in_library"])
    assert not (out["lib_sim_max"] >= CUTOFF).any()
    return out.drop("lib_mol_id")


def validate(c, denied, forbidden):
    if not c["in_library"].equals(c["lib_mol_id"].is_not_null()):
        raise ValueError("inconsistent reference flag")
    measured = c.filter(pl.col("in_library"))
    if measured.join(denied, on=ID).height or measured.join(forbidden, on=KEYS).height:
        raise ValueError("forbidden library reference survived")


def run(kind, starts, pin, scope):
    code = sha(__file__)
    base = sha(literal.__file__)
    literal.verify_rankers()
    doc, denied, forbidden, analogs = references(pin)
    bounds = dict(zip(STARTS, [*STARTS[1:], 730], strict=True))
    cache = morgan_cache()
    for start in starts:
        t = perf_counter()
        path = MASKED / f"{kind}-{start:03d}.parquet"
        out = MASKED / f"library-{path.name}"
        if out.exists() or out.with_suffix(".json").exists():
            raise FileExistsError(out)
        receipt = json.loads(path.with_suffix(".json").read_text())
        assert receipt["references"] == pin and receipt["source"] == SOURCE
        p = pl.read_parquet(check(path, receipt["pool"]), columns=literal.COLUMNS)
        assert len(p) == receipt["rows"] and p["qid"].is_sorted() and not p.select(KEYS).is_duplicated().any()
        assert p["qid"].is_between(start, bounds[start] - 1).all()
        validate(p, denied, forbidden)
        lib = direct(p, kind, start, doc)
        a = analogs.filter(pl.col("qid").is_between(start, bounds[start] - 1))
        evidence = lib.hstack(literal.analog_columns(p, a, cache, grant()))
        assert evidence.select(KEYS).equals(p.select(KEYS))
        assert not evidence["ana_s1"].null_count() and (evidence["ana_s1"] < CUTOFF).all()
        assert code == sha(__file__) and base == sha(literal.__file__)
        evidence.write_parquet(out)
        stats = dict(
            rows=len(p),
            library_rows=int(p["in_library"].sum()),
            matching=evidence["lib_sim_max"].count(),
            analogs=evidence["ana_s1"].count(),
            elapsed=perf_counter() - t,
        )
        print(path, stats, flush=True)
        publish(
            out.with_suffix(".json"),
            scope,
            pool=receipt["pool"],
            references=pin,
            source=SOURCE,
            features=sha(out),
            code=code,
            base=base,
            **stats,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("pool", "new"))
    parser.add_argument("starts", nargs="+", type=int, choices=STARTS)
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1, user_api="blas"):
        run(args.kind, args.starts, args.pin, scope)
