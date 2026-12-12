"""Frozen Stage A features, caching the 82 invariant fields only once per candidate."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi import forest, rank, usage

from .v13_domain_data import INV, MODELS, OVERLAY, ROOT, check, publish, query, sha

MANIFEST = "1dcf5959a59102f6b514540a23ebe8d8a376ca3894e312fd1d5a45145b67a11c"
DATA = "6ed3137a37be3b7960f6730b08e7e92b4ce5e7843cbeca4f4981adf8539e688a"
ARMS = ("archive", "own", "qtof", "mid", "translation")


def models():
    files = json.loads(check(OVERLAY / "casmi-release.json", MANIFEST).read_text())["files"]
    paths = sorted((MODELS / "ranker").glob("fold*.txt"))
    assert len(paths) == 5
    for p in paths + [Path(rank.__file__), Path(forest.__file__)]:
        check(p, files[str(p.resolve().relative_to(OVERLAY.resolve()))]["sha256"])
    return [forest.load(p) for p in paths]


def replacement(t, arm):
    if arm == "archive":
        return t.select(INV)
    if arm in ("own", "qtof"):
        return t.select(pl.col(f"{k}_{arm}").alias(k) for k in INV)
    if arm == "mid":
        return t.select(((pl.col(k + "_own") + pl.col(k + "_qtof")) * 0.5).alias(k) for k in INV)
    assert arm == "translation"
    shift = pl.col("inv_mean_qtof") - pl.col("inv_mean_own")
    return t.select(
        (pl.col(k + "_own") if k.startswith("xe_") else pl.col(k + "_own") + shift).alias(k) for k in INV
    )


def encode(t, names, validate):
    arrays = []
    dep = None
    for arm in ARMS:
        x = t.with_columns(replacement(t, arm).get_columns())
        if arm == "archive":
            _, exprs = rank.feature_exprs(x.head(0))
            dep = [k for k in names if set(exprs[k].meta.root_names()).intersection(INV)]
            assert len(dep) == 36
            arr = rank.features(x)[0].select(names).to_numpy()
            source = arr
        else:
            df, exprs = rank.feature_exprs(x)
            arr = df.select([exprs[k].cast(pl.Float32) for k in dep]).to_numpy()
            if validate:
                expected = rank.features(x)[0].select(names).to_numpy()
                reconstructed = source.copy()
                reconstructed[:, [names.index(k) for k in dep]] = arr
                np.testing.assert_array_equal(reconstructed, expected)
        arrays.append(arr)
    return np.ascontiguousarray(np.column_stack(arrays)), [names.index(k) for k in dep]


def chunk(start, names, source):
    q = query().slice(start, 10 if start == 0 else 35)
    idx = pl.col("qid").is_between(q["qid"][0], q["qid"][-1])

    def table(key):
        df = pl.scan_parquet(ROOT / f"{key}.parquet").filter(idx)
        if key == "pool":
            df = df.drop(rank.POOL_UNREAD)
        return df.collect()

    s = table("pool")
    assert s["qid"].unique().equals(q["qid"])
    native = table("native")
    t = rank.aligned(rank.aligned(rank.aligned(s, native), table("analog")), table("library"))
    domain = ROOT / f"domain-{start:03d}.parquet"
    paired = pl.read_parquet(check(domain, source))
    assert paired.select(rank.KEYS).equals(t.select(rank.KEYS))
    t = rank.aligned(t, paired)
    del paired, native, s
    files = []
    qids = t["qid"].to_numpy()
    boundaries = np.flatnonzero(np.r_[True, qids[:-1] != qids[1:]])
    edges = np.r_[boundaries[np.unique(boundaries // 131072, return_index=True)[1]], len(t)]
    for i, j in zip(edges[:-1], edges[1:], strict=True):
        arr, dep = encode(t.slice(i, j - i), names, validate=start == 0)
        path = ROOT / f"fields-{start:03d}-{i}.npy"
        assert arr.dtype == np.float32
        np.save(path, arr)
        files.append(dict(file=path.name, rows=len(arr), sha=sha(path)))
    return dict(files=files, dep=dep, domain=source, offset=start, rows=len(t))


def process(mode):
    check(ROOT / "data.json", DATA)
    names = models()[0].names
    results = []
    for info in json.loads((ROOT / f"{mode}.json").read_text())["results"]:
        tic = time.monotonic()
        res = chunk(info["offset"], names, info["sha"])
        print(res["offset"], res["rows"], time.monotonic() - tic, flush=True)
        results.append(res)
    return dict(results=results, source=sha(__file__), manifest=MANIFEST, arms=ARMS, names=names)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["profile", "full"])
    mode = p.parse_args().mode
    with usage.Scope() as scope:
        report = process(mode)
    publish(ROOT / f"features-{mode}.json", scope, **report)
