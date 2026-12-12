from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.chem import ELEMENTS
from casmi.one.graphs import CLASS_CHARGE, CLASS_HS, MAX_ATOMS

KS = (1, 10, 25, 128, 512)
KEEP = 256
ADDUCT_CHARGE = {"[M]+": 1, "[M]-": -1}


def net_charge(adduct_names: list[str], adduct_ids: np.ndarray) -> np.ndarray:
    table = np.array([ADDUCT_CHARGE.get(n, 0) for n in adduct_names], np.int64)
    return table[np.asarray(adduct_ids, np.int64)]


def heavy_atoms(formula: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(len(ELEMENTS)), np.where(np.array(ELEMENTS) == "H", 0, formula)).astype(np.int64)


def structure(element: np.ndarray, node: np.ndarray, edge: np.ndarray, hydrogens: int, charge: int) -> str | None:
    from rdkit import Chem

    from casmi.e2s.graphs import MolTensors, to_mol

    hs, q = CLASS_HS[node], CLASS_CHARGE[node]
    if int(hs.sum()) != hydrogens or int(q.sum()) != charge:
        return None
    try:
        mol = to_mol(MolTensors(element.astype(np.int8), q.astype(np.int8), hs.astype(np.int8), edge.astype(np.uint8)))
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def rank_query(task: tuple) -> dict:
    from casmi.chem import metric_key
    from casmi.structure.skeleton import skeleton_digest

    qid, element, nodes, edges, logq, hydrogens, charge, truth, key = task
    seen: dict[bytes, str | None] = {}
    counts: dict[str, list[float]] = {}
    valid = 0
    for node, edge, lq in zip(nodes, edges, logq.tolist(), strict=True):
        raw = node.tobytes() + edge.tobytes()
        if raw not in seen:
            seen[raw] = structure(element, node, edge, hydrogens, charge)
        smiles = seen[raw]
        if smiles is not None:
            valid += 1
            counts.setdefault(smiles, []).append(lq)
    ordered = sorted(((len(v), float(np.logaddexp.reduce(v)), s) for s, v in counts.items()), reverse=True)
    skeleton = skeleton_digest(truth)
    rank = next((i + 1 for i, (_, _, s) in enumerate(ordered) if skeleton_digest(s) == skeleton and metric_key(s) == key), None)
    return {"qid": qid, "rank": rank, "samples": len(nodes), "valid": valid, "labelled": len(seen), "distinct": len(ordered),
            "smiles": [s for *_, s in ordered[:KEEP]], "count": [c for c, _, _ in ordered[:KEEP]], "usage": usage.process()}


def summarise(rows: pl.DataFrame) -> dict:
    out = {}
    for (pool,), part in sorted(rows.partition_by("pool", as_dict=True).items()):
        rank = part["rank"].fill_null(1 << 30).to_numpy()
        out[pool] = {"n": len(part), **{f"reach@{k}": float((rank <= k).mean()) for k in KS},
                     "rr@25": float(np.where(rank <= 25, 1.0 / rank, 0.0).mean()),
                     "distinct": float(part["distinct"].mean()), "valid_share": float(part["valid"].sum() / max(1, part["samples"].sum()))}
    return out


def run(args: argparse.Namespace) -> None:
    from casmi.aligned.holdout import queries
    from casmi.aligned.pack import STRUCTURES, WriterPack
    from casmi.aligned.wdata import evidence_rows
    from casmi.device import amp_dtype
    from casmi.one.data import evidence_config
    from casmi.one.diffusion import Denoiser, sample
    from casmi.one.train import load_model
    from casmi.one.trunk import EVIDENCE, Graph
    from casmi.spectra import SpectrumStore

    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    model, config, state = load_model(args.run / args.checkpoint)
    model: Denoiser = model.cuda().eval()
    pack = WriterPack(args.pack)
    q = queries(pack, args.holdout)
    if args.limit:
        q = q.sample(args.limit, seed=0)
    truths = pl.read_parquet(STRUCTURES, columns=["mol_id", "smiles", "key", "formula"]).join(
        q.select(pl.col("mol_id").cast(pl.UInt32)), on="mol_id", how="right", maintain_order="right")
    spectra = [np.asarray(x, np.int64)[: config.spectra] for x in q["spectra"].to_list()]
    formula = np.asarray(pack.m_formula)[q["mol"].to_numpy()].astype(np.int64)
    first_adduct = np.array([int(pack.s_adduct[s[0]]) for s in spectra])
    charge = net_charge(SpectrumStore().adducts.names, first_adduct)
    ec = evidence_config(config)
    dtype = amp_dtype(torch.device("cuda"))
    parts = args.out / "parts"
    parts.mkdir(exist_ok=True)
    held = sorted(parts.glob("*.parquet"))
    before = pl.concat([pl.read_parquet(f) for f in held]) if held else pl.DataFrame(schema={"qid": pl.Int64})
    todo = np.flatnonzero(~np.isin(q["qid"].to_numpy(), before["qid"].to_numpy()))
    deadline = start + 60 * args.minutes
    records, pending, workers = [], [], usage.Workers()
    gen = torch.Generator(device="cuda")
    gen.manual_seed(0)
    gpu_s = 0.0
    h_col = ELEMENTS.index("H")

    def collect(block: bool) -> None:
        for job in [j for j in pending if block or j.done()]:
            rec = job.result()
            workers.add(rec.pop("usage"))
            records.append(rec)
            pending.remove(job)

    with usage.Scope() as scope, ProcessPoolExecutor(args.workers, mp.get_context("forkserver")) as pool, torch.inference_mode():
        for n, i in enumerate(todo.tolist()):
            if time.monotonic() > deadline:
                break
            element = heavy_atoms(formula[i])
            atoms = len(element)
            if atoms == 0 or atoms > MAX_ATOMS:
                continue
            width = max(32, min(args.width, (args.pair_budget // max(1, atoms * atoms))))
            t = time.perf_counter()
            with torch.autocast("cuda", dtype=dtype):
                cond = None
                if not args.formula_only:
                    ev = evidence_rows(pack, ec, [spectra[i]])
                    ev = {k: torch.as_tensor(ev[k], device="cuda") for k in EVIDENCE}
                    cond = model.trunk.evidence(torch.as_tensor(formula[i:i + 1], device="cuda"), **ev)
                nodes, edges, logqs = [], [], []
                for lo in range(0, args.draws, width):
                    w = min(width, args.draws - lo)
                    shape = Graph(torch.as_tensor(element, device="cuda")[None].expand(w, -1).contiguous(),
                                  torch.zeros(w, atoms, dtype=torch.long, device="cuda"),
                                  torch.zeros(w, atoms, atoms, dtype=torch.long, device="cuda"),
                                  torch.as_tensor(formula[i], device="cuda")[None].expand(w, -1),
                                  torch.full((w,), int(charge[i]), dtype=torch.long, device="cuda"))
                    c = None if cond is None else type(cond)(cond.tokens.expand(w, -1, -1), cond.mask.expand(w, -1))
                    g, logq = sample(model, shape, c, args.steps, gen)
                    nodes.append(g.node.to(torch.uint8).cpu().numpy())
                    edges.append(g.edge.to(torch.uint8).cpu().numpy())
                    logqs.append(logq.float().cpu().numpy())
            torch.cuda.synchronize()
            gpu_s += time.perf_counter() - t
            pending.append(pool.submit(rank_query, (int(q["qid"][i]), element, np.concatenate(nodes), np.concatenate(edges),
                                                    np.concatenate(logqs), int(formula[i, h_col]), int(charge[i]),
                                                    truths["smiles"][i], truths["key"][i])))
            while len(pending) > 4 * args.workers:
                collect(block=False)
                time.sleep(0.002)
            if n % 50 == 0:
                print(f"sampled {n}/{len(todo)} queries, {time.monotonic() - start:.0f} s, gpu {gpu_s:.0f} s", flush=True)
        collect(block=True)
    if records:
        new = pl.DataFrame(records, schema_overrides={"rank": pl.Int64, "qid": pl.Int64})
        new.write_parquet(parts / f"{len(held):03d}.parquet")
        before = pl.concat([before, new], how="diagonal_relaxed") if len(before) else new
    left = int((~np.isin(q["qid"].to_numpy(), before["qid"].to_numpy())).sum())
    print(json.dumps({"sampled_now": len(records), "left": left, "gpu_s": gpu_s}), flush=True)
    if left and not args.limit:
        return
    rows = q.select("qid", "pool").join(before, on="qid", how="left")
    rows.write_parquet(args.out / "rows.parquet")
    report = {"run": str(args.run.resolve()), "checkpoint": args.checkpoint, "step": state["step"],
              "formula_only": args.formula_only, "draws": args.draws, "steps": args.steps, "queries": len(q),
              "cells": summarise(rows), "gpu_s_last": gpu_s, "gpu_s_per_query_last": gpu_s / max(1, len(records)),
              "workers": workers.report(), "main": usage.process(), "scope": scope.report(),
              "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30, "net_charge_rule": ADDUCT_CHARGE}
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def main() -> None:
    from casmi.aligned.holdout import NOVEL_Z
    from casmi.aligned.pack import OUT as PACK

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--holdout", type=Path, default=NOVEL_Z)
    ap.add_argument("--pack", type=Path, default=PACK)
    ap.add_argument("--formula-only", action="store_true")
    ap.add_argument("--draws", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--pair-budget", type=int, default=1 << 20, help="samples a chunk holds: at most this many atom pairs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=11.0)
    ap.add_argument("--limit", type=int, default=0, help="profile: this many queries, sampled")
    args = ap.parse_args()
    args.workers = min(args.workers, 8)
    run(args)


if __name__ == "__main__":
    main()
