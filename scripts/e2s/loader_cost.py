"""Where the forward model's collation time goes on slice-scale lists, and how much of it repeats across a query.

    python scripts/e2s/loader_cost.py --out data/tmp/e2s_20261109/fragcost

Reuses `scripts/e2s/fragcost.py`'s rows (same seed, queries and cap; its private store `OUT/store`). One process:
  profile      `casmi.forward.score.PackedItems` batches collated under cProfile (top functions by own time) and
               rows/s, row-spectrum pairs/s of collation alone.
  parts        per (candidate, spectrum): `Collator.match` (item table, peak matching) timed; per candidate the
               shortest paths; the rest is batch assembly.
  redundancy   per query: the candidates' formula tables summed against the distinct formulas of the query (all
               candidates share the precursor formula, so their subformulas overlap), and the (formula, spectrum)
               matches done against the distinct ones; the same for fragments (none shared: they are per graph).
Writes `loader_cost.json`.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from casmi.forward.data import I_H, I_O, MoleculeSource, item_costs, shortest_paths
from casmi.forward.score import PackedItems, load_model
from casmi.forward.train import collate_fitting, fit_batch_shape, make_collator
from casmi.molstore import MolStore
from casmi.spectra import SpectrumStore


def rows_of(table: Path, queries: Path, n: int, cands: int, seed: int) -> tuple[pl.DataFrame, dict]:
    """fragcost's selection, in its order (its store's row i is row i here)."""
    q = pl.read_parquet(queries).select(pl.col("qid").cast(pl.UInt32), "spectra")
    t = pl.read_parquet(table, columns=["qid", "smiles", "is_true"])
    qids = np.random.default_rng(seed).choice(t["qid"].unique().sort().to_numpy(), n, replace=False)
    rows = (t.filter(pl.col("qid").is_in(qids.tolist())).with_row_index("at")
            .sort(["qid", "is_true", "at"], descending=[False, True, False]).group_by("qid", maintain_order=True).head(cands))
    return rows, dict(zip(q["qid"].to_list(), q["spectra"].to_list(), strict=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", type=Path, default=Path("data/tmp/e2s_20261109/s0/gap/val_table.parquet"))
    ap.add_argument("--queries", type=Path, default=Path("data/tmp/e2s_20261109/s0/gap/val_queries.parquet"))
    ap.add_argument("--ckpt", type=Path, default=Path("runs/forward/v2/best.pt"))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--cands", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batches", type=int, default=0, help="profile the first N batches (0: all)")
    ap.add_argument("--loader-workers", default="1,4,6")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows, by_q = rows_of(args.table, args.queries, args.n, args.cands, args.seed)
    store = MolStore(args.out / "store")
    assert len(store) == rows.height, "not fragcost's store"
    spectra = SpectrumStore()
    _, cfg = load_model(args.ckpt, torch.device("cpu"))
    ok = store.status != 2
    qid = rows["qid"].to_list()
    items = [(i, [int(s) for s in by_q[q]]) for i, q in enumerate(qid) if ok[i]]
    R = cfg.spectra_per_mol
    units = [(i, m, sp[j:j + R]) for i, (m, sp) in enumerate(items) for j in range(0, len(sp), R)]
    n_peaks = np.diff(spectra.peak_off)
    costs = item_costs(store, n_peaks, [(m, s) for _, m, s in units], cfg.max_peaks)
    shape = fit_batch_shape(costs, cfg, cfg.pair_budget)
    collator = make_collator(spectra, shape, cfg)
    ds = PackedItems(store, collator, units, costs)
    result = {"rows": len(items), "units": len(units), "batches_total": len(ds.batches)}

    # Profile: the first `batches` batches, one process.
    batches = ds.batches[: args.batches or None]
    collate_fitting(collator, [(MoleculeSource(store, m), s) for _, m, s in batches[0][:2]])  # compile numba first
    prof = cProfile.Profile()
    t0 = time.perf_counter()
    prof.enable()
    pairs = rows_done = parts = 0
    for b in batches:
        parts += len(collate_fitting(collator, [(MoleculeSource(store, m), s) for _, m, s in b]))
        pairs += sum(len(s) for _, _, s in b)
        rows_done += len({i for i, _, _ in b})
    prof.disable()
    dt = time.perf_counter() - t0
    result["collate"] = {"seconds": dt, "batches": len(batches), "gpu_batches": parts, "pairs": pairs,
                         "row_spectrum_pairs_per_s": pairs / dt, "rows_per_s": pairs / dt / (sum(len(sp) for _, sp in items) / len(items)),
                         "units_per_s": sum(map(len, batches)) / dt}
    s = io.StringIO()
    pstats.Stats(prof, stream=s).sort_stats("tottime").print_stats(15)
    result["profile_top"] = s.getvalue().splitlines()[:45]

    layout_bytes = collator.shape.layout()[1]
    t = time.perf_counter()
    for _ in range(5):
        buf = np.zeros(layout_bytes, np.uint8)
        v = collator.shape.views(buf)
        v["pair_code"][:] = 1
    result["buffer"] = {"bytes": int(layout_bytes), "per_field_mb": {k: round(a.nbytes / 2**20, 2) for k, a in v.items()},
                        "zero_and_fill_pair_code_s": (time.perf_counter() - t) / 5}

    # DataLoader (as fragcost's loader-only pass): all batches, workers each, no pinning.
    result["loader"] = []
    for w in map(int, args.loader_workers.split(",")):
        dl = DataLoader(PackedItems(store, collator, units, costs), batch_size=None, num_workers=w, prefetch_factor=4)
        t = time.perf_counter()
        for _ in dl:
            pass
        lt = time.perf_counter() - t
        all_pairs = sum(len(sp) for _, _, sp in units)
        result["loader"].append({"workers": w, "seconds": lt, "pairs_per_s": all_pairs / lt, "rows_per_s": len(items) / lt})

    # Dedup: per query, match each spectrum once against the distinct formulas of all its candidates, timed against
    # the per-candidate matches the collator does for the same (query, candidate, spectrum) triples.
    t_cand = t_dedup = 0.0
    for q in sorted(set(qid)):
        ms = [m for m, _ in items if qid[m] == q]
        specs = [int(x) for x in by_q[q]]
        tabs = [store.formula_table(m) for m in ms]
        t = time.perf_counter()
        for fv, fm in tabs:
            fm = np.asarray(fm, np.float64)
            order = np.argsort(fm, kind="stable")
            h, o = fv[:, I_H].astype(np.int64), fv[:, I_O].astype(np.int64)
            for sp in specs:
                collator.match(sp, fm, h, o, order)
        t_cand += time.perf_counter() - t
        t = time.perf_counter()
        fv_all = np.concatenate([fv for fv, _ in tabs])
        fm_all = np.concatenate([np.asarray(fm, np.float64) for _, fm in tabs])
        uniq, first, inverse = np.unique(fv_all, axis=0, return_index=True, return_inverse=True)
        fm = fm_all[first]
        order = np.argsort(fm, kind="stable")
        h, o = uniq[:, I_H].astype(np.int64), uniq[:, I_O].astype(np.int64)
        for sp in specs:
            collator.match(sp, fm, h, o, order)
        t_dedup += time.perf_counter() - t
    result["dedup_match"] = {"per_candidate_s": t_cand, "per_query_distinct_s": t_dedup, "speedup": t_cand / t_dedup,
                             "rows_per_s_match_only": {"per_candidate": len(items) / t_cand, "distinct": len(items) / t_dedup}}

    # Parts: match per (molecule, spectrum), shortest paths per molecule, on the same batches' units.
    t_match = t_spd = 0.0
    n_match = n_spd = 0
    for b in batches:
        for _, m, specs in b:
            fv, fm = store.formula_table(m)
            fm = np.asarray(fm, np.float64)
            order = np.argsort(fm, kind="stable")
            h, o = fv[:, I_H].astype(np.int64), fv[:, I_O].astype(np.int64)
            t = time.perf_counter()
            for sp in specs:
                collator.match(sp, fm, h, o, order)
            t_match += time.perf_counter() - t
            n_match += len(specs)
            n = int(store.atom_off[m + 1] - store.atom_off[m])
            bonds, _ = store.bond_arrays(m)
            out = np.empty((n, n), np.int64)
            t = time.perf_counter()
            shortest_paths(n, bonds.astype(np.int64), out)
            t_spd += time.perf_counter() - t
            n_spd += 1
    result["parts"] = {"match_s": t_match, "match_calls": n_match, "match_us_per_call": 1e6 * t_match / max(n_match, 1),
                       "spd_s": t_spd, "spd_calls": n_spd, "spd_us_per_mol": 1e6 * t_spd / max(n_spd, 1),
                       "share_of_collate": {"match": t_match / dt, "spd": t_spd / dt}}

    # Redundancy: per query, formula tables and matches summed over candidates against the query's distinct ones.
    red = []
    for q in sorted(set(qid)):
        mols = [i for i, (m, _) in enumerate(items) if qid[m] == q]
        n_spec = len(by_q[q])
        tables = [store.formula_table(items[i][0])[0] for i in mols]
        total = sum(len(t) for t in tables)
        distinct = len(np.unique(np.concatenate(tables), axis=0)) if tables else 0
        frags = sum(int(store.frag_off[items[i][0] + 1] - store.frag_off[items[i][0]]) for i in mols)
        red.append({"qid": q, "cands": len(mols), "spectra": n_spec, "formulas_summed": total, "formulas_distinct": distinct,
                    "fragments_summed": frags})
    r = pl.DataFrame(red)
    result["redundancy"] = {
        "queries": r.height, "cands_median": float(r["cands"].median()), "spectra_median": float(r["spectra"].median()),
        "formula_reuse_median": float((r["formulas_summed"] / r["formulas_distinct"]).median()),
        "formula_reuse_pooled": float(r["formulas_summed"].sum() / r["formulas_distinct"].sum()),
        "match_calls_summed": int((r["formulas_summed"] * r["spectra"]).sum()),
        "match_calls_distinct": int((r["formulas_distinct"] * r["spectra"]).sum()),
        "fragments_per_formula": float(r["fragments_summed"].sum() / r["formulas_summed"].sum())}
    (args.out / "loader_cost.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "profile_top"}, indent=1))
    print("\n".join(result["profile_top"]))


if __name__ == "__main__":
    main()
