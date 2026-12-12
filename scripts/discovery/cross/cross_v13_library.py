"""Frozen Stage 1 reference evidence in each signed pilot pool's exact row order."""

import argparse
import json
from time import perf_counter

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import analogs, usage
from casmi.chem import morgan_cache, pack_morgan
from casmi.compile_cache import grant
from casmi.eval import library
from casmi.spectra import SpectrumStore

from ..v13.v13_domain_data import MODELS, check, publish, sha
from .cross_v13_source import ASSETS, ROOT, TEST

KEYS = ["qid", "ik14"]
COLUMNS = [*KEYS, "lib_mol_id", "in_library", "smiles"]
PROFILE_PIN = "010ea0611fc0320bb3632d0494a0c4d6c73ac651a05a38b7039d5b0983633f3d"


def verify_rankers():
    expected = {"ana_max", "ana_wmean", "ana_t1", "ana_tmax5", "ana_s1"}
    assert set(analogs.FEATURES) == expected
    for folder in ("ranker", "ranker_g"):
        for fold in range(5):
            with (MODELS / folder / f"fold{fold}.txt").open() as src:
                cols = next(line for line in src if line.startswith("feature_names=")).split("=")[1].split()
            assert (expected | {"lib_sim_max", "lib_sim_mean", "lib_frag_max"}) <= set(cols)
            assert not any(name.startswith("anb_") for name in cols)


def analog_columns(c, a, cache, workers, chunk=24576):
    # Exact native kernel. Resolve the reference structures in the same CSR as the
    # candidates and bound temporary unpacking even for one exceptionally large owner.
    rows = cache.rows(pl.concat([c["smiles"], a["smiles"]]), workers)
    idx, _, off = cache.arrays()
    fp = pack_morgan(idx, off, rows[len(c) :])
    qid = c["qid"].to_numpy()
    aids = a["qid"].to_numpy()
    sim = a["sim"].to_numpy()
    out = np.empty((len(c), len(analogs.FEATURES)), np.float32)
    for i in range(0, len(c), chunk):
        take = slice(i, min(i + chunk, len(c)))
        out[take] = analogs._feature_chunk(qid[take], cache, rows[take], aids, fp, sim)
    return pl.DataFrame(out, schema=list(analogs.FEATURES)).fill_nan(None)


def build(c, q, hits, mol, qs, corpus, workers):
    if (
        not c["qid"].is_sorted()
        or c.select(KEYS).is_duplicated().any()
        or not c["qid"].is_in(q["qid"].implode()).all()
    ):
        raise ValueError("candidate identity or owner mismatch")
    if not c["lib_mol_id"].is_not_null().equals(c["in_library"]):
        raise ValueError("inconsistent reference indicator")
    picked = hits.join(q.select("qid"), on="qid", how="semi")
    a = picked.join(mol, on="mol_id", validate="m:1").sort(["qid", "sim"], descending=[False, True])
    if len(a) != len(picked) or not (a["sim"] > 0).all():
        raise ValueError("unknown or nonpositive analog")
    lib = library.library_features(
        c.filter(pl.col("in_library")).select(*KEYS, "lib_mol_id"), q, qs, corpus, np.ones(len(corpus), bool)
    )
    ana = analog_columns(c, a, morgan_cache(), workers)
    out = c.select(KEYS).join(lib, on=KEYS, how="left", maintain_order="left", validate="1:1").hstack(ana)
    assert out.select(KEYS).equals(c.select(KEYS))
    return out


def run(kind, starts, remaining, scope):
    from .cross_v13_pool import SOURCE, STARTS

    verify_rankers()
    source = json.loads(check(ROOT / "source.json", SOURCE).read_text())
    for name, pin in source["store"].items():
        check(TEST / "spectra_store" / name, pin)
    q = pl.read_parquet(check(ROOT / "query.parquet", source["queries"]), columns=["qid", "spectra"])
    qs = SpectrumStore(TEST / "spectra_store")
    corpus = SpectrumStore(ASSETS / "corpus/spectra_store")
    mol = pl.read_parquet(ASSETS / "corpus/structures.parquet", columns=["mol_id", "smiles"]).cast(
        {"mol_id": pl.Int64}
    )
    bounds = dict(zip(STARTS, [*STARTS[1:], len(q)], strict=True))
    code = sha(__file__)
    hits = {}
    for start in starts:
        t = perf_counter()
        tag, pin = ("remaining", remaining) if start else ("profile", PROFILE_PIN)
        if tag not in hits:
            receipt = json.loads(check(ROOT / f"{tag}.json", pin).read_text())
            assert receipt["parent"] == SOURCE
            hits[tag] = pl.read_parquet(check(ROOT / f"{tag}.parquet", receipt["hits"]))
        path = ROOT / f"{kind}-{start:03d}.parquet"
        out = ROOT / f"library-{path.name}"
        if out.exists() or out.with_suffix(".json").exists():
            raise FileExistsError(out)
        spec = json.loads(path.with_suffix(".json").read_text())
        assert spec["source"] == SOURCE and code == sha(__file__)
        c = pl.read_parquet(check(path, spec["pool"]), columns=COLUMNS)
        assert len(c) == spec["rows"]
        owners = q.filter(pl.col("qid").is_between(start, bounds[start] - 1))
        evidence = build(c, owners, hits[tag], mol, qs, corpus, grant())
        evidence.write_parquet(out)
        stats = dict(
            rows=len(c),
            library_rows=int(c["in_library"].sum()),
            matching=evidence["lib_sim_max"].count(),
            strong=evidence.filter(pl.col("lib_sim_max") >= 0.95)["qid"].n_unique(),
            analogs=evidence["ana_s1"].count(),
            elapsed=perf_counter() - t,
        )
        print(path, stats, flush=True)
        publish(
            out.with_suffix(".json"),
            scope,
            pool=spec["pool"],
            source=SOURCE,
            references=pin,
            features=sha(out),
            code=code,
            **stats,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("pool", "new"))
    parser.add_argument("starts", type=int, nargs="+")
    parser.add_argument("--remaining")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1, user_api="blas"):
        run(args.kind, args.starts, args.remaining, scope)
