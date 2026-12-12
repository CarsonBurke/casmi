from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from ceiling import SHIFTS, grammar
from rdkit import RDLogger

from casmi import usage
from casmi.chem import ELEMENT_INDEX, formula_vector, morgan_fingerprints, parse_formula, tanimoto
from casmi.e2s.coupling import couple_pairs
from casmi.e2s.isomers import COCONUT, LOTUS
from casmi.inverse import embed
from casmi.inverse.score import embed_spectra, load_inverse
from casmi.roster import Roster
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[2]
ROSTER = ROOT / "data/roster/v2"
BENCH = ROOT / "data/bench/np-series/v1/queries.parquet"
MAIN = (ROOT / "data").resolve().parent
CKPT = MAIN / "runs/inverse/guarded-w1-whole-source-v2/best.pt"
FAMILY = 0.7
K = 20
REFS = 5


def bags(n: int, seed: int) -> pl.DataFrame:
    roster = pl.read_parquet(ROSTER / "queries.parquet").filter(pl.col("pop") == "np")
    bench = pl.read_parquet(BENCH, columns=["mol_id", "np_db", "np_score", "domain"])
    q = roster.join(bench, on="mol_id", how="inner")
    if q.height != roster.height:
        raise ValueError("roster np bags and np-series queries disagree")
    rng = np.random.default_rng(seed)
    return q.filter(pl.col("qid").is_in(rng.choice(q["qid"].to_numpy(), n, replace=False))).sort("qid")


def embed_groups(b: pl.DataFrame, roster: Roster, out: Path, workers: int) -> None:
    dense = embed.Dense(roster.store)
    tg = b["tgroup"].to_numpy()
    ranges = embed.merge(dense.rep_cum[tg], dense.rep_cum[tg + 1])
    export = embed.Export(embed.EXPORT, roster.store.meta["database"]["sha256"])
    plan = embed.catalogue_plan(dense, export, ranges, workers)
    np.save(out / "ranges.npy", ranges)
    device = torch.device("cpu")
    model, cfg = load_inverse(CKPT, device)
    embedder = embed.Embedder(model, device)
    t = time.perf_counter()
    embed.embed_catalogue(embedder, dense, export, ranges, plan, out, workers, embed.checkpoint_digest(CKPT))
    print(f"catalogue {int((ranges[:, 1] - ranges[:, 0]).sum())} rows ({time.perf_counter() - t:.0f} s)", flush=True)
    scans = b["scans"].explode().to_numpy().astype(np.int64)
    np.save(out / "spectra.npy", embed_spectra(model, SpectrumStore(), scans, cfg["max_peaks"], device).cpu().numpy())


def group_fp(store, g: int) -> tuple[int, np.ndarray]:
    lo, n = int(store.group_off[g]), int(store.group_rep[g])
    return lo, np.asarray(store.fp[lo: lo + n])


def select(b: pl.DataFrame, roster: Roster, out: Path, workers: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    store = roster.store
    dense = embed.Dense(store)
    ranges = np.load(out / "ranges.npy")
    cat = np.load(out / "catalogue.npy", mmap_mode="r")
    spectra = np.load(out / "spectra.npy")
    n_scans = b["scans"].list.len().to_numpy()
    scan_off = embed.offsets(n_scans)
    truth_smiles = store.smiles(b["truth_row"].to_numpy())
    truth_fp = morgan_fingerprints(list(truth_smiles), workers)
    rng = np.random.default_rng(0)
    rows, per_bag = [], []
    for i, r in enumerate(b.iter_rows(named=True)):
        q, g = r["qid"], int(r["tgroup"])
        lo, fp = group_fp(store, g)
        sim = tanimoto(truth_fp[i][None], fp)[0]
        pool = np.flatnonzero((sim < FAMILY) & (lo + np.arange(len(fp)) != r["truth_row"]))
        e = cat[embed.out_rows(ranges, dense.rep_cum[g] + np.arange(len(fp)))].astype(np.float32)
        score = e @ spectra[scan_off[i]: scan_off[i + 1]].mean(0)
        t_local = int(r["truth_row"]) - lo
        per_bag.append((q, len(fp), len(pool), int((score > score[t_local]).sum()) + 1,
                        int((score[pool] > score[t_local]).sum()) + 1))
        if len(pool) == 0:
            continue
        inv = pool[np.argsort(-score[pool], kind="stable")[:K]]
        orc = pool[np.argsort(-sim[pool], kind="stable")[:K]]
        rnd = rng.choice(pool, min(K, len(pool)), replace=False)
        rows += [(q, "inv", "", k, lo + x, float(score[x])) for k, x in enumerate(inv)]
        rows += [(q, "oracle", "", k, lo + x, float(sim[x])) for k, x in enumerate(orc)]
        rows += [(q, "random", "", k, lo + x, float("nan")) for k, x in enumerate(rnd)]
        refs = {"inv": fp[inv[:REFS]], "oracle": truth_fp[i][None]}
        vec = formula_vector(parse_formula(r["formula"]))
        for sh, d in SHIFTS.items():
            v = vec.copy()
            for el, c in d.items():
                v[ELEMENT_INDEX[el]] += c
            if (v < 0).any():
                continue
            gs = int(store.groups_of(v)[0])
            if gs < 0:
                continue
            slo, sfp = group_fp(store, gs)
            ssim = tanimoto(truth_fp[i][None], sfp)[0]
            spool = np.flatnonzero(ssim < FAMILY)
            for name, ref in refs.items():
                best = tanimoto(ref, sfp[spool]).max(0)
                top = spool[np.argsort(-best, kind="stable")[:K]]
                rows += [(q, name + "_sh", sh, k, slo + x, float(s))
                         for k, (x, s) in enumerate(zip(top, np.sort(-best)[:K] * -1, strict=True))]
    seeds = pl.DataFrame(rows, schema={"qid": pl.UInt32, "selector": pl.String, "shift": pl.String, "rank": pl.Int32,
                                       "row": pl.Int64, "sel_score": pl.Float64}, orient="row")
    rows_u = np.unique(seeds["row"].to_numpy())
    meta = pl.DataFrame({"row": rows_u, "seed": store.smiles(rows_u),
                         "np_seed": (np.asarray(store.flags[rows_u]) & (COCONUT | LOTUS)) > 0})
    seeds = seeds.join(meta, on="row")
    sfp = morgan_fingerprints(seeds["seed"].to_list(), workers)
    tfp = truth_fp[seeds.join(b.select("qid").with_row_index("i"), on="qid", maintain_order="left")["i"].to_numpy()]
    inter = np.bitwise_count(sfp & tfp).sum(1)
    union = np.bitwise_count(sfp).sum(1) + np.bitwise_count(tfp).sum(1) - inter
    seeds = seeds.with_columns(tan_truth=pl.Series(inter / np.maximum(union, 1)))
    bag = pl.DataFrame(per_bag, schema={"qid": pl.UInt32, "group": pl.Int64, "pool": pl.Int64, "inv_rank": pl.Int64,
                                        "inv_rank_pool": pl.Int64}, orient="row")
    return seeds, bag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bags", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--budget", type=float, default=0.05, help="coupling seconds per pair")
    args = ap.parse_args()
    assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES="
    args.out.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(args.workers)
    t0 = time.perf_counter()
    with usage.Scope() as scope:
        roster = Roster.open(ROSTER)
        b = bags(args.bags, 0)
        if not (args.out / "spectra.npy").exists():
            embed_groups(b, roster, args.out, args.workers)
        print(f"embedded ({time.perf_counter() - t0:.0f} s)", flush=True)
        truth = b.with_columns(smiles=pl.Series(roster.store.smiles(b["truth_row"].to_numpy())))
        truth.drop("scans").write_parquet(args.out / "truths.parquet")
        if not (args.out / "seeds.parquet").exists():
            seeds, bag = select(b, roster, args.out, args.workers)
            seeds.write_parquet(args.out / "seeds.parquet")
            bag.write_parquet(args.out / "bags.parquet")
        seeds = pl.read_parquet(args.out / "seeds.parquet")
        print(f"seeds {seeds.height} ({time.perf_counter() - t0:.0f} s)", flush=True)
        g_path = args.out / "grammar.parquet"
        if not g_path.exists():
            grammar(truth.select("qid", "smiles", "key"), roster.store, args.workers, family=FAMILY).write_parquet(g_path)
        print(f"grammar done ({time.perf_counter() - t0:.0f} s)", flush=True)
        c_path = args.out / "coupled.parquet"
        if not c_path.exists():
            pairs = (seeds.join(truth.select("qid", pl.col("smiles").alias("truth")), on="qid")
                     .select("qid", "truth", "seed", across=pl.col("shift") != "").unique(["truth", "seed"]).sort("qid"))
            parts = []
            for across in (False, True):
                p = pairs.filter(pl.col("across") == across)
                c = couple_pairs(list(zip(p["truth"], p["seed"], strict=True)), args.workers, args.budget, across=across)
                parts.append(pl.concat([p, c], how="horizontal_extend"))
                print(f"coupled across={across}: {p.height} pairs ({time.perf_counter() - t0:.0f} s)", flush=True)
            pl.concat(parts).write_parquet(c_path)
    report = {"seconds": time.perf_counter() - t0, "scope": scope.report(), "main": usage.process()}
    (args.out / "usage.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
