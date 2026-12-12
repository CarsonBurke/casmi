"""Production v3_frag reductions. Each initial and newly guided drawing priced once."""

import argparse
import json
import time

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.inverse import score as engine
from casmi.spectra import SpectrumStore

from ..v13.v13_domain_data import CKPT, INV, PINS, check, publish, sha
from .cross_v13_pool import SOURCE, STARTS, tables
from .cross_v13_source import ROOT, TEST


def process(kind, starts):
    q, _ = tables()
    meta = json.loads(check(ROOT / "source.json", SOURCE).read_text())
    for file, pin in meta["store"].items():
        check(TEST / "spectra_store" / file, pin)
    store = SpectrumStore(TEST / "spectra_store")
    engine.JointBlocks.table = True
    fp, graph = engine.fp_cache(), engine.graph_cache()
    fps, graphs = engine.FingerprintStore.cached(fp), engine.GraphStore.cached(graph)
    device = torch.device("cuda")
    model, cfg = engine.load_inverse(check(CKPT, PINS[CKPT]), device, "unknown", domain="")
    for start in starts:
        tic = time.monotonic()
        p = ROOT / f"{kind}-{start:03d}.parquet"
        signed = json.loads(p.with_suffix(".json").read_text())
        assert signed["source"] == SOURCE
        addr = np.load(check(p.with_suffix(".npy"), signed["addresses"]), mmap_mode="r")
        table = pl.read_parquet(check(p, signed["pool"]), columns=["qid", "ik14", "formula"])
        assert addr.shape == (2, len(table)) and (addr >= 0).all()
        qs = q.filter(pl.col("qid").is_in(table["qid"].unique().implode()))
        pairs = (
            table.group_by("qid")
            .len()
            .join(qs, on="qid")
            .select((pl.col("len") * pl.col("spectra").list.len()).sum())
            .item()
        )
        print(start, len(qs), len(table), pairs, flush=True)
        if len(table):
            out = engine.score_joint(
                model, cfg, table, qs, store, device, workers=4, mapped=(*addr, fps, graphs)
            )
        else:
            out = table.select("qid", "ik14", *(pl.lit(None, dtype=pl.Float32).alias(k) for k in INV))
        assert out.select("qid", "ik14").equals(table.select("qid", "ik14"))
        assert np.isfinite(out.select(INV).to_numpy()).all()
        dest = ROOT / f"inverse-{kind}-{start:03d}.parquet"
        out.write_parquet(dest)
        publish(
            dest.with_suffix(".json"),
            scope,
            engine=sha(engine.__file__),
            model=PINS[CKPT],
            code=sha(__file__),
            pool=signed["pool"],
            features=sha(dest),
            seconds=time.monotonic() - tic,
            peak=torch.cuda.max_memory_reserved() / 2**30,
            rows=len(table),
            pairs=pairs,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("pool", "new"))
    parser.add_argument("starts", nargs="+", type=int, choices=STARTS)
    args = parser.parse_args()
    with usage.Scope() as scope:
        process(args.kind, args.starts)
