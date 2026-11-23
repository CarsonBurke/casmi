"""Reach ceiling of catalogue seed neighbourhoods on series-absent truths (novel_z v3 clean z), CPU only.

For each clean z truth (no catalogue structure of its metric key; series-absent by construction, see
`data/aligned/holdouts/novel_z.json`), seeds are drawn from the 91M catalogue (`data/e2s/isomers`, every row) by
several selectors, and each seed's graph distance to the truth is measured with `casmi.e2s.coupling` (n_diff:
differing bond entries plus hydrogen/charge entries under the best heavy-atom bijection found; an upper bound).
One formula- and valence-preserving 2-switch changes 4 bond entries (plus the hydrogen counts it moves), so
n_diff <= 4k is roughly "k switches".

Selectors (all spectrum-clean on novel_z except where noted; seeds never read the truth unless named oracle):
  oracle      same-formula top 20 by Morgan Tanimoto to the truth (an upper bound on seed picking)
  oracle_sh   per formula shift (+-O, +-CH2, +-H2) top 20 by Tanimoto to the truth
  az          same-formula top 20 by max Tanimoto to writer A's top 5 distinct draws (A trained under novel_z)
  az_sh       the same per shift
  lib         same-formula top 20 by max Tanimoto to the top 5 library analogues (held structures withheld)
  random      20 uniform same-formula representatives (a floor)

Also: the one-edit grammar reach (`casmi.generate.edits.EDITS` reversed on the truth, products looked up in the
catalogue by metric key, then confirmed forward): the ceiling of served `edits` (NP seeds) and `guided` (any seed)
generation; and writer A's 512-draw reach (archived).

    systemd-run --user --scope -q --slice=agents.slice -p CPUWeight=idle -p MemoryMax=8G nice -n 10 \
        .venv/bin/python scripts/editsearch/ceiling.py --out data/tmp/editsearch_20261121/ceiling --workers 6
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi import usage
from casmi.chem import ELEMENT_INDEX, formula_vector, morgan_fingerprints, parse_formula, tanimoto
from casmi.e2s.coupling import couple_pairs
from casmi.e2s.isomers import COCONUT, LOTUS, IsomerStore, metric_keys_of
from casmi.generate.edits import EDITS, apply_edit

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
NOVEL = DATA / "tmp/writer_20261120/reach_novel"
K = 20
REFS = 5
SHIFTS = {"+O": {"O": 1}, "-O": {"O": -1}, "+CH2": {"C": 1, "H": 2}, "-CH2": {"C": -1, "H": -2},
          "+H2": {"H": 2}, "-H2": {"H": -2}}
INVERSE = {"attach": "detach", "detach": "attach", "move": "move"}
REDOX_INVERSE = {"reduce_CC": "oxidise_CC", "oxidise_CC": "reduce_CC",
                 "alcohol_to_ketone": "ketone_to_alcohol", "ketone_to_alcohol": "alcohol_to_ketone"}


def inverse_edit(i: int) -> int:
    e = EDITS[i]
    kind, target = (e.kind, REDOX_INVERSE[e.target]) if e.kind == "redox" else (INVERSE[e.kind], e.target)
    return next(j for j, f in enumerate(EDITS) if f.kind == kind and f.target == target)


def truths() -> pl.DataFrame:
    t = pl.read_parquet(NOVEL / "truths.parquet").filter(pl.col("clean") & pl.col("pool").is_in(["z_np", "z_other"]))
    vec, form = [], []
    for s in t["smiles"]:
        f = CalcMolFormula(Chem.MolFromSmiles(s))
        form.append(f)
        vec.append(formula_vector(parse_formula(f)))
    return t.with_columns(formula=pl.Series(form), vec=pl.Series(vec, dtype=pl.List(pl.Int16)))


def top_rows(store: IsomerStore, vec: np.ndarray, refs: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The `k` representative rows of `vec`'s formula with the highest max Tanimoto to `refs`, and those values."""
    g = store.groups_of(vec)[0]
    if g < 0:
        return np.zeros(0, np.int64), np.zeros(0)
    lo = int(store.group_off[g])
    n = int(store.group_rep[g])
    best = np.zeros(n)
    for c in range(0, n, 65536):
        fp = np.asarray(store.fp[lo + c: lo + min(n, c + 65536)])
        best[c:c + len(fp)] = tanimoto(refs, fp).max(0)
    order = np.argsort(-best, kind="stable")[:k]
    return lo + order, best[order]


def random_rows(store: IsomerStore, vec: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    g = store.groups_of(vec)[0]
    if g < 0:
        return np.zeros(0, np.int64)
    lo, n = int(store.group_off[g]), int(store.group_rep[g])
    return lo + rng.choice(n, min(k, n), replace=False)


def select(t: pl.DataFrame, store: IsomerStore, workers: int) -> pl.DataFrame:
    seeds = pl.read_parquet(NOVEL / "seeds.parquet").filter(pl.col("rank") <= REFS)
    refs = {(q, s): g["smiles"].to_list() for (q, s), g in seeds.group_by("qid", "source")}
    all_ref = sorted({x for v in refs.values() for x in v} | set(t["smiles"].to_list()))
    fps = dict(zip(all_ref, morgan_fingerprints(all_ref, workers), strict=True))
    rng = np.random.default_rng(0)
    rows = []
    for r in t.iter_rows(named=True):
        q, vec = r["qid"], np.asarray(r["vec"], np.int16)
        truth_fp = fps[r["smiles"]][None]
        sources = {"oracle": truth_fp}
        for src in ("az", "lib"):
            if (q, src) in refs:
                sources[src] = np.stack([fps[s] for s in refs[(q, src)]])
        for name, ref in sources.items():
            got, sim = top_rows(store, vec, ref, K)
            rows += [(q, name, "", i, int(x), float(s)) for i, (x, s) in enumerate(zip(got, sim, strict=True))]
            if name == "lib":
                continue
            for sh, d in SHIFTS.items():
                v = vec.copy()
                for e, c in d.items():
                    v[ELEMENT_INDEX[e]] += c
                if (v < 0).any():
                    continue
                got, sim = top_rows(store, v, ref, K)
                rows += [(q, name + "_sh", sh, i, int(x), float(s)) for i, (x, s) in enumerate(zip(got, sim, strict=True))]
        for i, x in enumerate(random_rows(store, vec, K, rng)):
            rows += [(q, "random", "", i, int(x), float("nan"))]
    out = pl.DataFrame(rows, schema={"qid": pl.UInt32, "selector": pl.String, "shift": pl.String, "rank": pl.Int32,
                                     "row": pl.Int64, "sel_sim": pl.Float64}, orient="row")
    rows_u = np.unique(out["row"].to_numpy())
    smiles = pl.DataFrame({"row": rows_u, "seed": store.smiles(rows_u),
                           "np_seed": (np.asarray(store.flags[rows_u]) & (COCONUT | LOTUS)) > 0})
    out = out.join(smiles, on="row")
    seed_fp = morgan_fingerprints(out["seed"].to_list(), workers)
    tfp = np.stack([fps[s] for s in out.join(t.select("qid", "smiles"), on="qid", maintain_order="left")["smiles"]])
    inter = np.bitwise_count(seed_fp & tfp).sum(1)
    union = np.bitwise_count(seed_fp).sum(1) + np.bitwise_count(tfp).sum(1) - inter
    return out.with_columns(tan_truth=pl.Series(inter / np.maximum(union, 1)))


def _reverse_task(task: tuple[int, str]) -> list[tuple[int, int, str]]:
    RDLogger.DisableLog("rdApp.*")
    q, smiles = task
    out = []
    for i in range(len(EDITS)):
        for p in apply_edit(smiles, EDITS[inverse_edit(i)]):
            out.append((q, i, p))
    return out


def _forward_task(task: tuple[int, int, str, str]) -> tuple[int, int, str, list[str]]:
    RDLogger.DisableLog("rdApp.*")
    q, i, seed, truth = task
    return q, i, seed, sorted(apply_edit(seed, EDITS[i]))


def grammar(t: pl.DataFrame, store: IsomerStore, workers: int, family: float | None = None) -> pl.DataFrame:
    """Per truth: the catalogue seeds from which one `EDITS` edit makes it (exact under the metric key). With
    `family`, seeds at Morgan Tanimoto >= `family` to the truth are dropped before the forward check (a panel that
    deletes the truth's family from the catalogue)."""
    with mp.get_context("forkserver").Pool(workers) as pool:
        rev = [r for part in pool.imap_unordered(_reverse_task, list(zip(t["qid"], t["smiles"], strict=True)), 4)
               for r in part]
    rev = pl.DataFrame(rev, schema={"qid": pl.UInt32, "edit": pl.Int32, "seed": pl.String}, orient="row").unique()
    uniq = rev["seed"].unique().to_list()
    hit_i, hit_row = store.matches(uniq, workers)
    hits = pl.DataFrame({"seed": [uniq[i] for i in hit_i], "row": hit_row.astype(np.int64)},
                        schema={"seed": pl.String, "row": pl.Int64}).unique("seed")
    cand = rev.join(hits, on="seed")
    if family is not None and not cand.is_empty():
        tfp = morgan_fingerprints(t["smiles"].to_list(), workers)
        ti = cand.join(t.select("qid").with_row_index("i"), on="qid", maintain_order="left")["i"].to_numpy()
        sfp = np.asarray(store.fp[cand["row"].to_numpy()])
        inter = np.bitwise_count(sfp & tfp[ti]).sum(1)
        union = np.bitwise_count(sfp).sum(1) + np.bitwise_count(tfp[ti]).sum(1) - inter
        cand = cand.filter(pl.Series(inter / np.maximum(union, 1) < family))
    if cand.is_empty():
        return cand.with_columns(np_seed=pl.lit(False), edit_name=pl.lit(""))
    tasks = [(q, i, s, "") for q, i, s in cand.select("qid", "edit", "seed").iter_rows()]
    with mp.get_context("forkserver").Pool(workers) as pool:
        fwd = pool.map(_forward_task, tasks, 8)
    prods = pl.DataFrame([(q, i, s, p) for q, i, s, ps in fwd for p in ps],
                         schema={"qid": pl.UInt32, "edit": pl.Int32, "seed": pl.String, "product": pl.String}, orient="row")
    products = prods["product"].unique().to_list()  # one ordering for the keys and their names
    keys = metric_keys_of(products, workers)
    km = pl.DataFrame({"product": products, "pkey": [k.decode() for k in keys]})
    ok = (prods.join(km, on="product").join(t.select(pl.col("qid"), pl.col("key")), on="qid")
          .filter(pl.col("pkey") == pl.col("key")).select("qid", "edit", "seed").unique())
    ok = ok.join(cand.select("qid", "edit", "seed", "row"), on=["qid", "edit", "seed"])
    np_flag = (np.asarray(store.flags[ok["row"].to_numpy()]) & (COCONUT | LOTUS)) > 0
    return ok.with_columns(np_seed=pl.Series(np_flag), edit_name=pl.col("edit").map_elements(lambda i: EDITS[i].name,
                                                                                             return_dtype=pl.String))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--budget", type=float, default=0.05, help="coupling seconds per pair")
    ap.add_argument("--limit", type=int, default=0, help="first N truths only (a fixture run for the test)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")
    t0 = time.perf_counter()
    workers = usage.Workers()
    with usage.Scope() as scope:
        store = IsomerStore.open(unmasked=True)
        t = truths()
        if args.limit:
            t = t.sort("qid").head(args.limit)
        t.write_parquet(args.out / "truths.parquet")
        print(f"truths {t.height} ({time.perf_counter() - t0:.0f} s)", flush=True)
        sel_path = args.out / "seeds.parquet"
        if not sel_path.exists():
            select(t, store, args.workers).write_parquet(sel_path)
        sel = pl.read_parquet(sel_path)
        print(f"seed rows {sel.height} ({time.perf_counter() - t0:.0f} s)", flush=True)
        g_path = args.out / "grammar.parquet"
        if not g_path.exists():
            grammar(t, store, args.workers).write_parquet(g_path)
        print(f"grammar done ({time.perf_counter() - t0:.0f} s)", flush=True)
        c_path = args.out / "coupled.parquet"
        if not c_path.exists():
            pairs = (sel.join(t.select("qid", pl.col("smiles").alias("truth")), on="qid")
                     .select("qid", "truth", "seed", across=pl.col("shift") != "").unique(["truth", "seed"])
                     .sort("qid"))
            parts = []
            for across in (False, True):
                p = pairs.filter(pl.col("across") == across)
                c = couple_pairs(list(zip(p["truth"], p["seed"], strict=True)), args.workers, args.budget,
                                 across=across)
                parts.append(pl.concat([p, c], how="horizontal_extend"))
                print(f"coupled across={across}: {p.height} pairs ({time.perf_counter() - t0:.0f} s)", flush=True)
            pl.concat(parts).write_parquet(c_path)
    report = {"seconds": time.perf_counter() - t0, "scope": scope.report(), "main": usage.process(),
              "workers": workers.report()}
    (args.out / "usage.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
