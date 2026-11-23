"""Search reach of a 2-switch beam from catalogue seeds under three guides (CPU only, no training).

`ceiling.py` / `npseries.py` measure how far the truth is from its seeds (n_diff); this measures whether a beam over
`casmi.generate.switch` edits gets there, and whether a deployable guide would then select it. A global beam of
width B starts from a query's same-formula seeds of one selector; each round expands every state by every valid
2-switch (Numba, no RDKit), drops products seen before (Kekulé-invariant `wl_hash`) and keeps the B best by the
guide, for `depth` rounds (never stopping early, so every arm generates its full budget):
  oracle   `fingerprint` Tanimoto to the truth: an upper bound on any guide (Tanimoto is not edit distance, so a
           monotone path need not exist; that is what it measures)
  refs     largest Tanimoto to reference structures that never read the truth: writer A's top 5 distinct draws on
           novel_z (`novel:az`; A trained under novel_z) or a seed selector's top 5 (`seeds:inv`, the inverse's
           catalogue picks on np-series). Deployable as is.
  noisy    the oracle's truth fingerprint corrupted to Tanimoto `--noise` with the truth (a sqrt(t) share of its bits
           kept, uniform false bits added): what a spectrum-to-fingerprint predictor of that quality would give as
           a guide that is pure Numba in the loop. Uniform errors are a simulation: a real predictor's errors are
           chemically correlated
  decoy    a fingerprint on the line from the selector's top seed (a wrong analogue) to the truth: the analogue's
           bits, with each bit where the two differ switched to the truth's with probability `--noise`. Errors are
           then the analogue's chemistry, as a predictor that recognises the series but not the edit would make them
           (p 0 is the analogue alone, p 1 the oracle)
  random   B uniform products (the floor)
A product on the truth's heavy-atom skeleton (`skeleton_hash`: every drawing of the truth shares it) is confirmed by metric key (`casmi.chem.TruthMatch`; RDKit, rare: only on a hash match), at every depth. The
truth's rank, by its best-scoring drawing, among all distinct products by the guide's score (ties with other products
counted against it; its other drawings are the truth, not rivals) gives reach@K for a search that emits its K best:
under `refs` that is a deployable reach with no learned component; under `oracle` it is 1 wherever the truth's own
drawing is reached, and only `generated` is read.

    beam.py DIR --selector az --guide refs --refs novel:az --width 32 --depth 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import RDLogger

from casmi import usage
from casmi.chem import TruthMatch
from casmi.generate.switch import (
    Graph,
    apply_switch,
    expand,
    fingerprint,
    from_smiles,
    skeleton_hash,
    skeleton_hashes,
    to_smiles,
    wl_hash,
)

NOVEL = Path(__file__).resolve().parents[2] / "data/tmp/writer_20261120/reach_novel/seeds.parquet"
REFS = 5
KS = (1, 25, 128, 512, 2048)


def graph_fp(smiles: str) -> np.ndarray | None:
    g = from_smiles(smiles)
    return None if g is None else fingerprint(g.element, g.hs, g.bonds)


def corrupt(fp: np.ndarray, t: float, rng: np.random.Generator) -> np.ndarray:
    """A fingerprint at Tanimoto ~t to `fp`: sqrt(t) of its on bits kept, uniform off bits added to make up t."""
    bits = np.unpackbits(fp.view(np.uint8))
    on, off = np.flatnonzero(bits), np.flatnonzero(bits == 0)
    keep = rng.choice(on, max(1, round(len(on) * t ** 0.5)), replace=False)
    extra = rng.choice(off, min(len(off), max(0, round(len(keep) / t - len(on)))), replace=False)
    out = np.zeros_like(bits)
    out[keep] = 1
    out[extra] = 1
    return np.packbits(out).view(np.uint64)


def search(task: tuple) -> dict:
    RDLogger.DisableLog("rdApp.*")
    qid, truth, seeds, refs, guide, width, depth, seed, noise = task
    rng = np.random.default_rng(seed + int(qid))
    out = {"qid": qid, "status": "ok", "seeds": 0, "generated": -1, "products": 0, "truth_score": float("nan"),
           "rank": -1, "best": float("nan"), "false_hash": 0}
    t = from_smiles(truth)
    if t is None:
        out["status"] = "charged"  # outside the neutral grammar
        return out
    match = TruthMatch(truth)  # the truth by metric key: stereo-free, tautomer-canonical
    ts = skeleton_hash(t.element, t.hs, t.bonds)
    if guide == "oracle":
        targets = fingerprint(t.element, t.hs, t.bonds)[None]
    elif guide == "decoy":
        a = from_smiles(seeds[0]) if seeds else None
        if a is None:
            out["status"] = "no_refs"
            return out
        tb = np.unpackbits(fingerprint(t.element, t.hs, t.bonds).view(np.uint8))
        ab = np.unpackbits(fingerprint(a.element, a.hs, a.bonds).view(np.uint8))
        flip = (tb != ab) & (rng.random(len(tb)) < noise)
        targets = np.packbits(np.where(flip, tb, ab)).view(np.uint64)[None]
    elif guide == "noisy":
        targets = corrupt(fingerprint(t.element, t.hs, t.bonds), noise, rng)[None]
    else:
        fps = [f for f in (graph_fp(s) for s in refs) if f is not None]
        targets = np.stack(fps) if fps else np.zeros((0, 32), np.uint64)
    if guide == "refs" and len(targets) == 0:
        out["status"] = "no_refs"
        return out
    beam = [g for g in (from_smiles(s) for s in seeds) if g is not None and len(g) == len(t)]
    out["seeds"] = len(beam)
    if not beam:
        out["status"] = "no_seeds"
        return out
    seen = np.unique(np.array([wl_hash(g.element, g.hs, g.bonds) for g in beam], np.uint64))
    if any(match(to_smiles(g)) for g in beam if skeleton_hash(g.element, g.hs, g.bonds) == ts):
        out["generated"] = 0  # a seed is the truth: the panel should have excluded it
    scores, truth_sims = [], []  # truth_sims: the guide's score of each product that is the truth (a drawing of it)
    for d in range(1, depth + 1):
        parts = []
        for s, g in enumerate(beam):
            rows, hashes, sims = expand(g.element, g.hs, g.bonds, targets if guide != "random" else targets[:0])
            parts.append((s, rows, hashes, sims))
        src = np.concatenate([np.full(len(p[1]), p[0]) for p in parts])
        rows = np.concatenate([p[1] for p in parts])
        hashes = np.concatenate([p[2] for p in parts])
        sims = np.concatenate([p[3] for p in parts])
        _, first = np.unique(hashes, return_index=True)  # one route per product
        first = first[~np.isin(hashes[first], seen, assume_unique=True)]  # and only products never seen before
        src, rows, hashes, sims = src[first], rows[first], hashes[first], sims[first]
        if len(rows) == 0:
            break
        seen = np.concatenate([seen, hashes])  # new products are distinct and unseen: the same set as union1d, without its hash-unique pass (14% of a query)
        scores.append(sims)
        skel = np.empty(len(rows), np.uint64)
        for s in np.unique(src):
            g, at = beam[s], np.flatnonzero(src == s)
            skel[at] = skeleton_hashes(g.element, g.hs, g.bonds, rows[at])
        for i in np.flatnonzero(skel == ts):  # every drawing of the truth, at every depth: each product once
            g = beam[src[i]]
            _, b, h = apply_switch(g.bonds, g.hs, *rows[i, 3:])
            if match(to_smiles(Graph(g.element, h, b))):
                truth_sims.append(float(sims[i]))
                if out["generated"] < 0:
                    out["generated"] = d
            else:
                out["false_hash"] += 1
        if guide == "random":
            pick = rng.choice(len(rows), min(width, len(rows)), replace=False)
        else:
            pick = np.argsort(-sims, kind="stable")[:width]
        nxt = []
        for i in pick:
            g = beam[src[i]]
            _, b, h = apply_switch(g.bonds, g.hs, *rows[i, 3:])
            nxt.append(Graph(g.element, h, b))
        beam = nxt
    allsc = np.concatenate(scores) if scores else np.zeros(0)
    out["products"] = len(allsc)
    out["best"] = float(allsc.max()) if len(allsc) else float("nan")
    if truth_sims:  # the truth's best drawing; its other drawings are the truth, not rivals (ties with others count)
        top = max(truth_sims)
        out["truth_score"] = top
        if out["generated"] > 0 and guide != "random":
            out["rank"] = int((allsc >= top).sum()) - sum(x >= top for x in truth_sims) + 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--selector", default="az")
    ap.add_argument("--guide", choices=["oracle", "noisy", "decoy", "refs", "random"], default="oracle")
    ap.add_argument("--refs", default="", help="novel:az or seeds:<selector>")
    ap.add_argument("--noise", type=float, default=0.6, help="noisy guide: Tanimoto of its fingerprint to the truth's")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=20, help="the selector's top seeds the beam starts from")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stratum", default="pool")
    ap.add_argument("--limit", type=int, default=0, help="first N truths (a timing run; writes nothing)")
    args = ap.parse_args()
    RDLogger.DisableLog("rdApp.*")
    t0 = time.perf_counter()
    truths = pl.read_parquet(args.dir / "truths.parquet")
    seeds = pl.read_parquet(args.dir / "seeds.parquet")
    start = seeds.filter((pl.col("selector") == args.selector) & (pl.col("rank") < args.seeds)).sort("qid", "rank")
    by_q = {q: g["seed"].to_list() for (q,), g in start.group_by("qid")}
    refs: dict = {}
    if args.refs.startswith("novel:"):
        r = pl.read_parquet(NOVEL).filter((pl.col("source") == args.refs.split(":")[1]) & (pl.col("rank") <= REFS))
        refs = {q: g.sort("rank")["smiles"].to_list() for (q,), g in r.group_by("qid")}
    elif args.refs.startswith("seeds:"):
        r = seeds.filter((pl.col("selector") == args.refs.split(":")[1]) & (pl.col("rank") < REFS))
        refs = {q: g.sort("rank")["seed"].to_list() for (q,), g in r.group_by("qid")}
    elif args.guide == "refs":
        raise SystemExit("--guide refs needs --refs")
    if args.limit:
        truths = truths.sort("qid").head(args.limit)
    tasks = [(q, s, by_q.get(q, []), refs.get(q, []), args.guide, args.width, args.depth, 0, args.noise)
             for q, s in truths.select("qid", "smiles").iter_rows()]
    with usage.Scope() as scope, mp.get_context("forkserver").Pool(args.workers) as pool:
        res = pool.map(search, tasks, 1)
    df = pl.DataFrame(res).with_columns(pl.col("qid").cast(pl.UInt32)).join(
        truths.select("qid", args.stratum), on="qid")
    tag = f"-{args.refs.replace(':', '-')}" if args.refs else (f"-{args.noise:g}" if args.guide in ("noisy", "decoy") else "")
    if args.limit:
        print(f"{args.limit} truths: {time.perf_counter() - t0:.1f} s, {scope.report()['cpu_s']:.1f} CPU-s")
        return
    name = f"beam_{args.selector}_{args.guide}{tag}_w{args.width}_d{args.depth}"
    df.write_parquet(args.dir / f"{name}.parquet")
    summary = {}
    for (st,), g in df.group_by(args.stratum, maintain_order=True):
        gen = g["generated"].to_numpy()
        rank = g["rank"].to_numpy()
        summary[str(st)] = {"n": g.height, "generated": round(float((gen > 0).mean()), 4),
                            "median_products": float(g["products"].median()),
                            "status": dict(g.group_by("status").len().iter_rows())}
        if args.guide != "oracle":
            summary[str(st)] |= {f"reach@{k}": round(float(((rank > 0) & (rank <= k)).mean()), 4) for k in KS}
    report = {"name": name, "seconds": time.perf_counter() - t0, "scope": scope.report(),
              "args": {k: str(v) for k, v in vars(args).items()}, "summary": summary}
    (args.dir / f"{name}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"name": name, "seconds": round(report["seconds"]), "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
