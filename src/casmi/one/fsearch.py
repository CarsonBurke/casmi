"""Search under a perfect verifier in the F-world (toy T-C R2): can beam search over isomerising edits reach a truth
the writer did not write, when the score is the world's own likelihood?

    python -m casmi.one.fsearch prepare --world W --out OUT [--queries 120] [--ions 300]     # CPU
    python -m casmi.one.fsearch run --out OUT --arm verifier|oracle|random [--shard I --shards N]  # verifier: GPU
    python -m casmi.one.fsearch rescore --out OUT [--src OUT0 --shard I] --run R --world W     # GPU
    python -m casmi.one.fsearch report --out OUT

Queries: a uniform draw (seed 0) of the clean-z queries whose truth arm A did not write (basin line 2's written set,
data/tmp/basin_20261119/l2/written.parquet), read against their world spectra of `--ions` ions (replicate 0 of
`casmi.one.fworld` W, every acquisition of the query).

Start: the `beam` best of A's written structures by the verifier (W's scores at `--ions`). Every arm starts from
these same structures, so the arms differ only in what guides the beam.

Moves: `casmi.generate.isomers.isomers` (every one-edit isomer: a substituent moved, a ring bond re-wired, a C=C
shifted, an oxo moved, the vocabulary's positional edits), so every product keeps the formula. Identity is the
standard InChIKey's first block (RDKit), within a query.

A round expands every beam member, drops products the query has visited, scores the rest, and keeps the `beam` best
of the query's visited set (the beam is the best-so-far, so a round never loses ground). Arms:
  verifier  score = the world's verifier (`fworld.world_model`, f0 with the constant noise gate) summed over the
            query's world spectra: the search the never-listed line needs, given an exact verifier;
  oracle    score = Morgan (r2, 2048) Tanimoto to the truth: the move set's reach at this budget when guidance is
            perfect;
  random    score = a uniform draw: the reach of the budget without guidance.
Every product's Tanimoto to the truth is recorded in every arm (how close the beam gets).

State: OUT/<arm>/visited_<shard>.parquet (qid, round, smiles, ik, score, sim), rewritten after each round, so the
same command resumes at the next round.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.one import fdata

ROOT = Path.cwd()
L2 = ROOT / "data/tmp/basin_20261119/l2"
CORPUS = ROOT / "data/corpus/structures.parquet"
WORKERS = 8


# ------------------------------------------------------------------------------------------------------ chemistry


def _fp(mol):
    from rdkit.Chem import rdFingerprintGenerator

    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(mol)


def identity(smiles: str) -> tuple[str | None, object | None]:
    """(standard InChIKey's first block, Morgan fingerprint) of a SMILES; (None, None) when RDKit refuses it."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    key = Chem.MolToInchiKey(mol)
    return (key[:14] if key else None), _fp(mol)


def _expand(task: tuple[int, list[str], str]) -> tuple[int, list[tuple[str, str, float, np.ndarray, np.ndarray, np.ndarray]], dict]:
    """One query's beam expanded: per distinct product (by key) its SMILES, key, Tanimoto to the truth and drawn graph
    arrays (`casmi.structure.graph.drawn_graph`)."""
    from rdkit import Chem, DataStructs, RDLogger

    from casmi import usage
    from casmi.generate.isomers import isomers
    from casmi.structure.graph import drawn_graph

    RDLogger.DisableLog("rdApp.*")
    qid, parents, truth = task
    tfp = _fp(Chem.MolFromSmiles(truth))
    seen: set[str] = set()
    out = []
    for p in parents:
        for s, _, _ in isomers(p):
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            key = Chem.MolToInchiKey(mol)[:14]
            if not key or key in seen:
                continue
            seen.add(key)
            atoms, bonds, feats = drawn_graph(mol)
            if not len(atoms):
                continue
            out.append((s, key, float(DataStructs.TanimotoSimilarity(tfp, _fp(mol))), atoms, bonds, feats))
    return qid, out, usage.process()


# ------------------------------------------------------------------------------------------------------- prepare


def prepare(world: Path, out: Path, queries: int, ions: int, beam: int, seed: int = 0) -> None:
    """OUT/queries.parquet (qid, truth SMILES and key, world spectrum ids, truth's verifier score) and
    OUT/near_scores.parquet (A's written structures with their verifier scores and keys) and OUT/start.parquet (the
    `beam` best of them by the verifier)."""
    from casmi import usage

    out.mkdir(parents=True, exist_ok=True)
    w = pl.read_parquet(L2 / "written.parquet")
    written = w.filter("is_true")["qid"].unique()
    scores = pl.read_parquet(world / "scores.parquet").filter(pl.col("ions") == ions)
    qids = scores.filter((pl.col("set") == "truth") & ~pl.col("qid").is_in(written.implode()))["qid"].unique().sort()
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(qids.to_numpy(), min(queries, qids.len()), replace=False))
    truth = (pl.DataFrame({"qid": pick}).with_columns(pl.col("qid").cast(pl.UInt32))
             .join(pl.read_parquet(CORPUS, columns=["mol_id", "smiles"]).with_columns(qid=pl.col("mol_id").cast(pl.UInt32)), on="qid")
             .join(scores.filter(pl.col("set") == "truth").select("qid", truth_score="score"), on="qid"))
    keys = [identity(s)[0] for s in truth["smiles"].to_list()]
    world_ids = (pl.read_parquet(world / "rows.parquet").filter(pl.col("ions") == ions)
                 .join(pl.read_parquet(world / "table.parquet").with_row_index("t").filter(pl.col("set") == "truth").select("t", "qid"), on="t")
                 .select("qid", "world_ids"))
    q = truth.select("qid", truth_smiles="smiles", truth_score="truth_score").with_columns(truth_ik=pl.Series(keys)).join(world_ids, on="qid")
    assert q.height == len(pick) and q["truth_ik"].null_count() == 0
    q.write_parquet(out / "queries.parquet")
    near = (scores.filter(pl.col("set") == "near").join(w.select("qid", "ik14", "smiles").unique(["qid", "ik14"]), on=["qid", "ik14"])
            .filter(pl.col("qid").is_in(q["qid"].implode())))
    near = near.with_columns(ik=pl.Series([identity(s)[0] for s in near["smiles"].to_list()], dtype=pl.String))
    near.select("qid", "smiles", "ik", "score").write_parquet(out / "near_scores.parquet")
    start = near.sort("score", descending=True).group_by("qid", maintain_order=True).head(beam)
    start.select("qid", "smiles", "ik", "score").write_parquet(out / "start.parquet")
    report = {"world": str(world), "ions": ions, "queries": q.height, "eligible": qids.len(), "beam": beam, "seed": seed,
              "start_rows": start.height, "main": usage.process()}
    (out / "prepare.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


# ---------------------------------------------------------------------------------------------------- verifier


class Products(torch.utils.data.IterableDataset):
    """Plain `fdata.Batch`es of a round's products (their drawn graphs as `fread.GraphRecords` columns) each with
    its query's world spectra; `item` per spectrum slot is the product's index (-1 none)."""

    def __init__(self, cols: dict, spectra: list[np.ndarray], spectra_dir: Path, jobs: list[tuple[int, np.ndarray]]):
        self.cols, self.spectra, self.dir, self.jobs = cols, spectra, spectra_dir, jobs

    def __iter__(self):
        from casmi.e2s.kpack import PackedSpectra
        from casmi.one.fread import GraphRecords

        info = torch.utils.data.get_worker_info()
        w, workers = (0, 1) if info is None else (info.id, info.num_workers)
        recs = GraphRecords(self.cols)
        sp = fdata.Spectra(PackedSpectra.load(self.dir))
        for k, items in self.jobs[w::workers]:
            sh = fdata.SHAPES[k]
            b, slots = fdata.Batch.empty(sh), []
            for i in items.tolist():
                rec = fdata.record(recs, i, sh.frags)
                if rec is None:
                    continue
                ss = [fdata.spectrum(sp, int(s)) for s in self.spectra[i]]
                if not b.add(i, rec, ss):
                    yield self._out(b, slots)
                    b, slots = fdata.Batch.empty(sh), []
                    assert b.add(i, rec, ss), f"product {i} overflows an empty {sh}"
                slots += [i] * len(ss)
            if b.rows:
                yield self._out(b, slots)

    @staticmethod
    def _out(b: fdata.Batch, slots: list[int]) -> dict:
        item = np.full(b.shape.spectra, -1, np.int64)
        item[:len(slots)] = slots
        return b.v | {"item": item, "bucket": np.array(fdata.SHAPES.index(b.shape))}


class Verifier:
    """The world's verifier over in-memory drawn graphs: one compiled read per atom bucket, kept across rounds."""

    def __init__(self, run: Path, eps: float, spectra_dir: Path):
        from casmi.one.ftrain import cap_compile_pool, read_fn
        from casmi.one.fworld import world_model

        cap_compile_pool()
        self.device = torch.device("cuda")
        torch.set_float32_matmul_precision("high")
        self.model, self.saved = world_model(run, self.device, eps)
        self.compiled = [torch.compile(read_fn, dynamic=False) for _ in fdata.SHAPES]
        self.dir = spectra_dir
        self.gpu_s = 0.0

    @torch.no_grad()
    def __call__(self, graphs: list[tuple[np.ndarray, np.ndarray, np.ndarray]], spectra: list[np.ndarray]) -> np.ndarray:
        """Per product (drawn graph arrays) the sum of its log-likelihoods over its spectra; -inf where unreadable."""
        from casmi.one.fread import graph_supported
        from casmi.one.ftrain import to_device
        from casmi.structure.graph import _columns

        cols, lens = _columns(graphs)
        cols["atom_off"] = np.r_[0, np.cumsum(lens["atom_off"])]
        cols["bond_off"] = np.r_[0, np.cumsum(lens["bond_off"])]
        n = len(graphs)
        ok = graph_supported(cols, np.arange(n))
        atoms = np.diff(cols["atom_off"])
        bucket = np.searchsorted(np.array([s.atoms for s in fdata.SHAPES]), atoms, side="left")
        jobs = []
        for k, sh in enumerate(fdata.SHAPES):
            sel = np.flatnonzero(ok & (bucket == k))
            jobs += [(k, sel[i:i + sh.rows]) for i in range(0, len(sel), sh.rows)]
        ll = torch.zeros(n + 1, device=self.device, dtype=torch.float64)
        got = torch.zeros(n + 1, device=self.device, dtype=torch.long)
        loader = torch.utils.data.DataLoader(Products(cols, spectra, self.dir, jobs), batch_size=None, num_workers=4,
                                             pin_memory=True, prefetch_factor=4, multiprocessing_context="forkserver")
        for batch in loader:
            k = int(batch.pop("bucket"))
            item = batch.pop("item").to(self.device)
            t0 = time.monotonic()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = self.compiled[k](self.model, to_device(batch, self.device))
            at = torch.where(item >= 0, item, n)
            ll.index_add_(0, at, o["ll"].double())
            got.index_add_(0, at, torch.ones_like(at))
            torch.cuda.synchronize()
            self.gpu_s += time.monotonic() - t0
        want = torch.as_tensor([len(s) for s in spectra] + [0], device=self.device)
        full = (got == want) & torch.as_tensor(np.r_[ok, False], device=self.device)
        return torch.where(full, ll, -torch.inf)[:-1].cpu().numpy()


# ------------------------------------------------------------------------------------------------------------ run


def run(out: Path, arm: str, beam: int, depth: int, shard: int, shards: int, run_dir: Path, eps: float, world: Path) -> None:
    from multiprocessing import get_context

    from casmi import usage

    start_t = time.monotonic()
    q = pl.read_parquet(out / "queries.parquet")
    q = q.filter(pl.int_range(pl.len()) % shards == shard)
    start = pl.read_parquet(out / "start.parquet").filter(pl.col("qid").is_in(q["qid"].implode()))
    d = out / arm
    d.mkdir(exist_ok=True)
    state = d / f"visited_{shard}.parquet"
    truth = dict(zip(q["qid"].to_list(), q["truth_smiles"].to_list(), strict=True))
    wids = dict(zip(q["qid"].to_list(), [np.asarray(x, np.int64) for x in q["world_ids"].to_list()], strict=True))
    if state.exists():
        visited = pl.read_parquet(state)
    else:
        from rdkit import Chem, DataStructs

        sims = []
        for qid, s in zip(start["qid"].to_list(), start["smiles"].to_list(), strict=True):
            sims.append(DataStructs.TanimotoSimilarity(_fp(Chem.MolFromSmiles(truth[qid])), _fp(Chem.MolFromSmiles(s))))
        visited = start.with_columns(round=pl.lit(0, pl.Int32), sim=pl.Series(sims))
        if arm != "verifier":
            visited = visited.with_columns(score=_arm_score(arm, visited["sim"].to_numpy(), np.random.default_rng(shard)))
        visited = visited.select("qid", "round", "smiles", "ik", "score", "sim")
        visited.write_parquet(state)
    done = int(visited["round"].max())
    verifier = Verifier(run_dir, eps, world / "spectra") if arm == "verifier" and done < depth else None
    rng = np.random.default_rng(1000 * shard + done)
    log = []
    workers: dict[int, dict] = {}  # each pool worker's last `usage.process()` reading
    with usage.Scope() as scope, get_context("forkserver").Pool(WORKERS) as pool:
        for r in range(done + 1, depth + 1):
            t0 = time.monotonic()
            beams = visited.sort("score", descending=True).group_by("qid", maintain_order=True).head(beam)
            tasks = [(qid, g["smiles"].to_list(), truth[qid]) for (qid,), g in beams.group_by("qid", maintain_order=True)]
            seen = {(a, b) for a, b in zip(visited["qid"].to_list(), visited["ik"].to_list(), strict=True)}
            new, graphs, spectra = [], [], []
            for qid, prods, cpu in pool.imap_unordered(_expand, tasks):
                workers[cpu["pid"]] = cpu
                for s, key, sim, a, b, f in prods:
                    if (qid, key) in seen:
                        continue
                    seen.add((qid, key))
                    new.append((qid, s, key, sim))
                    graphs.append((a, b, f))
                    spectra.append(wids[qid])
            t1 = time.monotonic()
            sims = np.array([x[3] for x in new])
            score = verifier(graphs, spectra) if arm == "verifier" else _arm_score(arm, sims, rng)
            add = pl.DataFrame({"qid": pl.Series([x[0] for x in new], dtype=pl.UInt32), "round": pl.Series([r] * len(new), dtype=pl.Int32),
                                "smiles": [x[1] for x in new], "ik": [x[2] for x in new], "score": score, "sim": sims})
            visited = pl.concat([visited, add.select(visited.columns)])
            visited.write_parquet(state)
            found = visited.join(q.select("qid", ik="truth_ik"), on=["qid", "ik"])["qid"].n_unique()
            log.append({"round": r, "new": len(new), "expand_s": t1 - t0, "score_s": time.monotonic() - t1, "found": found,
                        "gpu_s": verifier.gpu_s if verifier else 0.0})
            print(json.dumps(log[-1]), flush=True)
    report = {"arm": arm, "shard": shard, "shards": shards, "beam": beam, "depth": depth, "queries": q.height,
              "rounds": log, "seconds": time.monotonic() - start_t, "workers_cpu_s": sum(x["cpu_s"] for x in workers.values()),
              "workers_peak_rss_gb": max((x["peak_rss_gb"] for x in workers.values()), default=0.0),
              "run": str(run_dir) if arm == "verifier" else None, "main": usage.process(), "scope": scope.report()}
    (d / f"run_{shard}.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rounds"}, indent=1, default=float))


def _graphs(smiles: list[str]) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray] | None], dict]:
    """Drawn graph arrays of a chunk of SMILES (None where RDKit refuses one or it has no atoms)."""
    from rdkit import Chem, RDLogger

    from casmi import usage
    from casmi.structure.graph import drawn_graph

    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        g = drawn_graph(mol) if mol is not None else None
        out.append(g if g is not None and len(g[0]) else None)
    return out, usage.process()


def _score(pool, verifier: Verifier, qids: list[int], smiles: list[str], wids: dict[int, np.ndarray], workers: dict[int, dict],
           chunk: int = 2000, rows: int = 150_000) -> tuple[np.ndarray, int]:
    """Per (query, SMILES) its verifier score over the query's world spectra (-inf where unreadable), drawing graphs
    in `pool` one search round's worth at a time, as `run` holds and scores them; and the count RDKit refused."""
    score = np.full(len(smiles), -np.inf)
    unreadable = 0
    for lo in range(0, len(smiles), rows):
        graphs = []
        for part, cpu in pool.imap(_graphs, [smiles[i:i + chunk] for i in range(lo, min(lo + rows, len(smiles)), chunk)]):
            workers[cpu["pid"]] = cpu
            graphs += part
        at = [lo + i for i, g in enumerate(graphs) if g is not None]
        unreadable += len(graphs) - len(at)
        if at:
            score[at] = verifier([graphs[i - lo] for i in at], [wids[qids[i]] for i in at])
    return score, unreadable


def rescore(src: Path | None, dst: Path, shard: int, run_dir: Path, eps: float, world: Path) -> None:
    """Score through `Verifier`, the path products are scored by, so every compared score shares one path:
    - always DST's lists: the truth (queries.parquet `truth_score`) and A's written structures (near_scores.parquet
      `score`), which `prepare` took from the fread read; those are kept as `truth_score_read` / `score_read`;
    - with `src`, DST/verifier/visited_<shard>.parquet: SRC's verifier-arm visited set with every score replaced by
      this verifier's. Ranking a set the search did not select by this verifier's errors separates "a larger list"
      from "a list chosen by the guide"."""
    from multiprocessing import get_context

    from casmi import usage

    t0 = time.monotonic()
    q = pl.read_parquet(dst / "queries.parquet")
    near = pl.read_parquet(dst / "near_scores.parquet")
    wids = dict(zip(q["qid"].to_list(), [np.asarray(x, np.int64) for x in q["world_ids"].to_list()], strict=True))
    workers: dict[int, dict] = {}
    report: dict = {"src": str(src) if src else None, "shard": shard, "run": str(run_dir)}
    with usage.Scope() as scope, get_context("forkserver").Pool(WORKERS) as pool:
        verifier = Verifier(run_dir, eps, world / "spectra")
        if "truth_score_read" not in q.columns:
            ts, bad_t = _score(pool, verifier, q["qid"].to_list(), q["truth_smiles"].to_list(), wids, workers)
            ns, bad_n = _score(pool, verifier, near["qid"].to_list(), near["smiles"].to_list(), wids, workers)
            q = q.rename({"truth_score": "truth_score_read"}).with_columns(truth_score=pl.Series(ts))
            near = near.rename({"score": "score_read"}).with_columns(score=pl.Series(ns))
            q.write_parquet(dst / "queries.parquet")
            near.write_parquet(dst / "near_scores.parquet")
            report |= {"truths": q.height, "near": near.height, "unreadable_lists": bad_t + bad_n,
                       "truth_abs_diff_max": float((q["truth_score"] - q["truth_score_read"]).abs().max()),
                       "near_abs_diff_max": float((near["score"] - near["score_read"]).abs().max())}
        if src is not None:
            v = pl.read_parquet(src / "verifier" / f"visited_{shard}.parquet")
            score, bad = _score(pool, verifier, v["qid"].to_list(), v["smiles"].to_list(), wids, workers)
            (dst / "verifier").mkdir(parents=True, exist_ok=True)
            v.with_columns(score=pl.Series(score)).write_parquet(dst / "verifier" / f"visited_{shard}.parquet")
            report |= {"rows": v.height, "unreadable": bad}
    report |= {"seconds": time.monotonic() - t0, "gpu_s": verifier.gpu_s,
               "workers_cpu_s": sum(x["cpu_s"] for x in workers.values()), "main": usage.process(), "scope": scope.report()}
    (dst / f"rescore_{'lists' if src is None else shard}.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    print(json.dumps(report, indent=1, default=float))


def _arm_score(arm: str, sims: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return sims.astype(np.float64) if arm == "oracle" else rng.random(len(sims))


# --------------------------------------------------------------------------------------------------------- report


def report(out: Path) -> None:
    """Per arm: reach (truth visited) by round; for the verifier arm, the truth's RR@25 among everything visited plus
    A's whole written set, by the verifier, and why each miss is missed."""
    from casmi.metric import expected_rr

    q = pl.read_parquet(out / "queries.parquet")
    res = {}
    for d in sorted(p for p in out.iterdir() if p.is_dir()):
        parts = sorted(d.glob("visited_*.parquet"))
        if not parts:
            continue
        v = pl.concat([pl.read_parquet(p) for p in parts]).join(q.select("qid", "truth_ik", "truth_score"), on="qid")
        hit = v.filter(pl.col("ik") == pl.col("truth_ik")).group_by("qid").agg(first=pl.col("round").min())
        per = q.select("qid").join(hit, on="qid", how="left").join(
            v.group_by("qid").agg(best_sim=pl.col("sim").max(), visited=pl.len()), on="qid", how="left")
        arm = {"queries": per.height, "visited_median": float(per["visited"].median()),
               "reach_by_round": {int(r): float((per["first"] <= r).fill_null(False).mean())  # a miss counts as not reached
                                  for r in range(int(v["round"].max()) + 1)},
               "best_sim_median": float(per["best_sim"].median())}
        if d.name == "verifier":
            near = pl.read_parquet(out / "near_scores.parquet") if (out / "near_scores.parquet").exists() else None
            pool = v.select("qid", "ik", "score")
            if near is not None:  # the starts (round 0) are near rows: take their scores from the list, scored as it is
                pool = pl.concat([v.filter(pl.col("round") > 0).select("qid", "ik", "score"),
                                  near.select("qid", "ik", "score")]).unique(["qid", "ik"], keep="first")
            rivals = (pool.join(q.select("qid", "truth_ik", "truth_score"), on="qid").filter(pl.col("ik") != pl.col("truth_ik"))
                      .group_by("qid").agg(b=(pl.col("score") > pl.col("truth_score")).sum(),
                                           t=(pl.col("score") == pl.col("truth_score")).sum(), best_rival=pl.col("score").max()))
            # every query, including one with no rival in its pool (then the truth, if found, is alone)
            g = (per.join(q.select("qid", "truth_score"), on="qid").join(rivals, on="qid", how="left")
                 .with_columns(pl.col("b", "t").fill_null(0), found=pl.col("first").is_not_null()))
            g = g.with_columns(rr_if_found=pl.Series(expected_rr(g["b"].to_numpy(), g["t"].to_numpy())))
            g = g.with_columns(rr=pl.when("found").then("rr_if_found").otherwise(0.0),
                               rival_ge_truth=(pl.col("b") + pl.col("t")) > 0)
            found, missed = g.filter("found"), g.filter(~pl.col("found"))
            arm |= {"rr": float(g["rr"].mean()), "rr_if_every_truth_were_found": float(g["rr_if_found"].mean()),
                    "found_ranked_first": float((found["b"] + found["t"] == 0).mean()) if found.height else None,
                    # of the misses: a visited or written rival scores >= the truth, so finding it would not make it first
                    "misses_with_a_rival_ge_truth": float(missed["rival_ge_truth"].mean()) if missed.height else None}
            g.write_parquet(out / "verifier_per_query.parquet")
        res[d.name] = arm
    (out / "report.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("prepare", "run", "rescore", "report"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--src", type=Path, help="rescore: also rescore this search's verifier-arm visited set into OUT")
    ap.add_argument("--world", type=Path, default=ROOT / "data/tmp/toys_20261119/synth/w1")
    ap.add_argument("--run", type=Path, default=ROOT / "runs/one/forward/f0/step4737")
    ap.add_argument("--arm", choices=("verifier", "oracle", "random"))
    ap.add_argument("--queries", type=int, default=120)
    ap.add_argument("--ions", type=int, default=300)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args()
    if a.stage == "prepare":
        prepare(a.world, a.out, a.queries, a.ions, a.beam)
    elif a.stage == "run":
        run(a.out, a.arm, a.beam, a.depth, a.shard, a.shards, a.run, a.eps, a.world)
    elif a.stage == "rescore":
        rescore(a.src, a.out, a.shard, a.run, a.eps, a.world)
    else:
        report(a.out)


if __name__ == "__main__":
    main()
