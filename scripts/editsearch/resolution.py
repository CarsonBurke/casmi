"""Verifier resolution: does the clean inverse place a truth above its own 2-switch neighbours? (CPU only.)

A seed-anchored search that gets near the truth hands its verifier ~1e5 products, most of them a few switches from
each other and from the truth. Selection at K = 512 needs the truth in roughly the top 0.3% of them. This measures
the verifier's side directly, before any search: on the np-series sample of `npseries.py` (f844f216 never trained
on these truths or their >= .7 family), each truth is scored by f844f216 (two-tower dot with the mean of its spectra's
embeddings, the served A0 score) against a uniform sample of its 1-switch products and of 2-switch products (a random
switch of a random 1-switch product), every product a valid neutral molecule other than the truth (by metric key, `casmi.chem.TruthMatch`).
Its rank among them, as a share, is the resolution a search verifier would have at that distance.

Molecule records come from the shared fingerprint and graph caches (`casmi.inverse.embed`'s path for rows outside
the catalogue, misses appended there); spectra embeddings are `npseries.py`'s. Run with CUDA_VISIBLE_DEVICES=.

    resolution.py NPSERIES_DIR [--per 300]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from npseries import CKPT
from rdkit import RDLogger

from casmi import usage
from casmi.chem import TruthMatch
from casmi.generate.switch import (
    FP_WORDS,
    Graph,
    H,
    apply_switch,
    expand,
    from_smiles,
    skeleton_hash,
    to_smiles,
    units,
)
from casmi.inverse import embed
from casmi.inverse.data import FingerprintStore, fp_cache
from casmi.inverse.score import load_inverse
from casmi.molgraph import GraphStore, graph_cache
from casmi.structure import featurise


def _is_truth(p: Graph, smi: str, match: TruthMatch, ts: np.uint64) -> bool:
    """Whether a product is the truth: on the truth's skeleton and of its metric key."""
    return skeleton_hash(p.element, p.hs, p.bonds) == ts and match(smi)


def _sample(g: Graph, rows: np.ndarray, hashes: np.ndarray, per: int, match: TruthMatch, ts: np.uint64,
            rng: np.random.Generator, exclude: set[str]) -> dict[str, Graph]:
    """Up to `per` distinct valid products other than the truth: distinct by hash in Numba first, then RDKit
    (canonical SMILES) only on a shuffled walk through them until `per` are kept."""
    _, first = np.unique(hashes, return_index=True)
    kept: dict[str, Graph] = {}
    for i in rng.permutation(first):
        _, b, h = apply_switch(g.bonds, g.hs, *rows[i, 3:])
        p = Graph(g.element, h, b)
        smi = to_smiles(p)
        if smi is not None and smi not in exclude and smi not in kept and not _is_truth(p, smi, match, ts):
            kept[smi] = p
            if len(kept) == per:
                break
    return kept


def neighbours(task: tuple[int, str, int]) -> list[tuple[int, int, str]]:
    """(qid, distance, smiles) for up to `per` 1-switch and `per` 2-switch products of a truth: uniform over the
    distinct 1-switch products, and over the distinct 2-switch products of a uniform 1-switch product."""
    RDLogger.DisableLog("rdApp.*")
    qid, smiles, per = task
    rng = np.random.default_rng(int(qid))
    g = from_smiles(smiles)
    if g is None:
        return []
    match = TruthMatch(smiles)
    ts = skeleton_hash(g.element, g.hs, g.bonds)
    none = np.zeros((0, FP_WORDS), np.uint64)
    rows, hashes, _, _ = expand(g.element, g.hs, g.bonds, none)
    one = _sample(g, rows, hashes, per, match, ts, rng, set())
    two: set[str] = set()
    parents = list(one.values())
    seen = set(one)
    for _ in range(50 * per):  # rejection sampling: a random unit pair and re-pairing of a random parent
        if len(two) >= per or not parents:
            break
        p = parents[rng.integers(len(parents))]
        us = units(p.bonds, p.hs)
        i, j = rng.choice(len(us), 2, replace=False)
        a, b = us[i]
        c, d = us[j]
        if c in (a, b) or (d != H and d in (a, b)) or (b == H and d == H):
            continue
        flipped = (b, a, c, d) if b != H else (a, b, d, c)  # the other re-pairing, as `switches` orients it
        args = (a, b, c, d) if rng.integers(2) == 0 else flipped
        ok, bb, hh = apply_switch(p.bonds, p.hs, *args)
        if not ok:
            continue
        q = Graph(p.element, hh, bb)
        smi = to_smiles(q)
        if smi is not None and smi not in seen and not _is_truth(q, smi, match, ts):
            seen.add(smi)
            two.add(smi)
    return [(qid, 1, s) for s in one] + [(qid, 2, s) for s in sorted(two)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--per", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES="
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(args.workers)
    t0 = time.perf_counter()
    out = args.dir / "resolution"
    out.mkdir(exist_ok=True)
    truths = pl.read_parquet(args.dir / "truths.parquet").sort("qid")
    with usage.Scope() as scope:
        if not (out / "rows.parquet").exists():
            with mp.get_context("forkserver").Pool(args.workers) as pool:
                parts = pool.map(neighbours, [(q, s, args.per) for q, s in truths.select("qid", "smiles").iter_rows()], 1)
            rows = pl.DataFrame([r for p in parts for r in p], schema={"qid": pl.UInt32, "dist": pl.Int8,
                                                                     "smiles": pl.String}, orient="row")
            rows = pl.concat([truths.select("qid", dist=pl.lit(0, pl.Int8), smiles="smiles"), rows])
            rows.write_parquet(out / "rows.parquet")
        rows = pl.read_parquet(out / "rows.parquet")
        print(f"rows {rows.height} ({time.perf_counter() - t0:.0f} s)", flush=True)
        if not (out / "emb.npy").exists():
            uniq = rows["smiles"].unique(maintain_order=True)
            rows = featurise.ensure(uniq, ("fp", "molgraph"), workers=args.workers)
            fp_row, graph_row = rows["fp"], rows["molgraph"]
            fps = FingerprintStore.cached(fp_cache()).take(fp_row)
            graphs = GraphStore.cached(graph_cache()).take(graph_row)
            model, _ = load_inverse(CKPT, torch.device("cpu"))
            embedder = embed.Embedder(model, torch.device("cpu"))
            emb = np.empty((len(uniq), embedder.d), np.float16)
            for _, a, e in embedder.items(embed.store_chunks(fps, graphs), args.workers):
                emb[a: a + len(e.host)] = e.numpy()
            np.save(out / "emb.npy", emb)
            pl.DataFrame({"smiles": uniq}).with_row_index("emb").write_parquet(out / "emb_rows.parquet")
        print(f"embedded ({time.perf_counter() - t0:.0f} s)", flush=True)
    emb = np.load(out / "emb.npy").astype(np.float32)
    rows = rows.join(pl.read_parquet(out / "emb_rows.parquet"), on="smiles")
    bags = pl.read_parquet(args.dir / "truths.parquet").sort("qid")
    spectra = np.load(args.dir / "spectra.npy")
    off = embed.offsets(bags["scans"].list.len().to_numpy()) if "scans" in bags.columns else None
    if off is None:  # truths.parquet drops scans; npseries' bag order is qid order, as here
        from npseries import ROSTER
        q = pl.read_parquet(ROSTER / "queries.parquet", columns=["qid", "scans"])
        off = embed.offsets(bags.join(q, on="qid", maintain_order="left")["scans"].list.len().to_numpy())
    res = []
    for i, (qid,) in enumerate(bags.select("qid").iter_rows()):
        r = rows.filter(pl.col("qid") == qid)
        if r.height <= 1:
            continue
        s = emb[r["emb"].to_numpy()] @ spectra[off[i]: off[i + 1]].mean(0)
        d = r["dist"].to_numpy()
        t = s[d == 0][0]
        for dist in (1, 2):
            m = d == dist
            if m.any():
                res.append((qid, dist, int(m.sum()), int((s[m] >= t).sum()), float((s[m] >= t).mean())))
    df = pl.DataFrame(res, schema={"qid": pl.UInt32, "dist": pl.Int8, "n": pl.Int64, "above": pl.Int64,
                                   "share_above": pl.Float64}, orient="row").join(
        bags.select("qid", "np_db"), on="qid")
    df.write_parquet(out / "ranks.parquet")
    summ = df.group_by("dist", "np_db").agg(
        pl.len(), pl.col("n").median().alias("median_n"), (pl.col("above") == 0).mean().alias("truth_first"),
        pl.col("share_above").median().alias("median_share_above"),
        (pl.col("share_above") <= 0.01).mean().alias("top1pct"), (pl.col("share_above") <= 0.003).mean().alias("top0.3pct"),
    ).sort("dist", "np_db")
    print(summ)
    (out / "usage.json").write_text(json.dumps({"seconds": time.perf_counter() - t0, "scope": scope.report()}, indent=1))


if __name__ == "__main__":
    main()
