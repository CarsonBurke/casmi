"""Replay Stage A inverse under measured and reassigned domains with one shared tower."""

import argparse
import json
import time

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.data.domains import DOMAIN_INDEX
from casmi.inverse import score as engine
from casmi.spectra import SpectrumStore

from .v13_domain_data import CKPT, INV, PINS, ROOT, check, publish, query, sha
from .v13_domain_map import DATA

MAP = "e85b31366c214ea5e7c282a85e7f098bd1ded06ed7ea89e1175c1b8e27d23064"


def aligned(pool, t):
    keys = ["qid", "ik14"]
    if t.select(keys).equals(pool.select(keys)):
        return t
    return pool.select(keys).join(t, on=keys, how="left", maintain_order="left", validate="1:1")


def score(mode):
    metadata = json.loads(check(ROOT / "map.json", MAP).read_text())
    data = json.loads(check(ROOT / "data.json", DATA).read_text())
    if mode == "full":
        engine.JointBlocks.table = True  # 24443, sorted cache reads, bitwise parity in all six legs
        assert json.loads((ROOT / "profile.json").read_text())["passed"]
    q = query()
    pool = pl.scan_parquet(ROOT / "pool.parquet")
    qids = pool.select("qid").collect()["qid"].to_numpy()
    addresses = np.load(check(ROOT / "addresses.npy", metadata["addresses"]), mmap_mode="r")
    fp, g = engine.fp_cache(), engine.graph_cache()
    assert metadata["generation"] == dict(fp=fp.generation(), molgraph=g.generation())
    fps, graphs = engine.FingerprintStore.cached(fp), engine.GraphStore.cached(g)
    device = torch.device("cuda")
    store = SpectrumStore()
    spec = q["spectra"].explode().to_numpy()
    print("domains", np.unique(store.domain_id[spec], return_counts=True), flush=True)
    assert np.all(store.domain_id[spec] == DOMAIN_INDEX["timstof"])
    model, cfg = engine.load_inverse(check(CKPT, PINS[CKPT]), device, "unknown", domain="")
    ranges = [(0, 10)] if mode == "profile" else [(i, min(len(q), i + 35)) for i in range(10, len(q), 35)]
    results = []
    for a, b in ranges:
        out = ROOT / f"domain-{a:03d}.parquet"
        qs = q.slice(a, b - a)
        i, j = map(int, (qids.searchsorted(qs["qid"][0]), qids.searchsorted(qs["qid"][-1], side="right")))
        table = pool.slice(i, j - i).select("qid", "ik14", "formula").collect()
        assert table["qid"].unique().equals(qs["qid"])
        pair_count = int(
            qs.with_columns(pl.col("spectra").list.len())
            .join(table.group_by("qid").len(), on="qid")
            .select((pl.col("len") * pl.col("spectra")).sum())
            .item()
        )
        print(a, b, len(table), pair_count, flush=True)
        tic = time.monotonic()
        values = engine.score_joint(
            model,
            cfg,
            table,
            qs,
            store,
            device,
            workers=4,
            domains=("", "qtof"),
            mapped=(*addresses[:, i:j], fps, graphs),
        )
        elapsed = time.monotonic() - tic
        assert values.select("qid", "ik14").equals(table.select("qid", "ik14"))
        assert np.isfinite(values.select(pl.exclude("qid", "ik14")).to_numpy()).all()
        native = aligned(
            table,
            pl.scan_parquet(ROOT / "native.parquet")
            .filter(pl.col("qid").is_between(qs["qid"][0], qs["qid"][-1]))
            .collect(),
        )
        err = {
            k: np.quantile(
                np.abs(native[k].to_numpy() - values[k + "_own"].to_numpy()), [0.5, 0.99, 1]
            ).tolist()
            for k in INV
        }
        values.write_parquet(out)
        info = dict(
            offset=a,
            rows=j - i,
            pairs=pair_count,
            sha=sha(out),
            errors=err,
            seconds=elapsed,
            peak=torch.cuda.max_memory_reserved() / 2**30,
        )
        print(info, flush=True)
        results.append(info)
    return dict(
        code=sha(__file__),
        engine=sha(engine.__file__),
        model=PINS[CKPT],
        mapping=MAP,
        data=data["files"]["pool"]["sha"],
        results=results,
        passed=all(
            t["errors"]["inv_mean"][0] <= 0.01 and t["errors"]["joint_mean"][1] <= 0.25 for t in results
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["profile", "full"])
    mode = p.parse_args().mode
    with usage.Scope() as scope:
        report = score(mode)
    publish(ROOT / f"{mode}.json", scope, **report)
