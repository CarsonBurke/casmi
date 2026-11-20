"""Can fragment formulas alone separate the C2 truth from the rivals W1 ranks above it?

    PYTHONPATH=src python scripts/c2rank/explain.py HEADROOM_DIR

For every C2 query with a listed truth not ranked first by W1: the truth, every rival above it, and up to 20
rivals of its formula group below it (uniform). Each query peak (all spectra, all CEs) is annotated against the
truth's formula (`inverse.annotate`, its adduct's ion deltas). A peak is explained by a candidate when one of its
k <= 3 bond-cleavage fragments (molstore_k3 records, the shared cache; computed for misses) has the peak's heavy
formula and H within +-3 (or the peak is the precursor). Coverage = explained sqrt-intensity / annotated
sqrt-intensity. Output: per (query, candidate) coverage; summary of truth-vs-rival coverage contests by band and
provenance.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.inverse.annotate import A_MATCHED, I_H, N_ANN, N_ELEMENTS, annotate, formula_counts, ion_deltas
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import SpectrumStore

ROOT = Path("/home/marvin/Documents/repositories/casmi")
DH = 3


def peak_tokens(store: SpectrumStore, spec_ids: list[int], formula: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(heavy-count rows (P, E) with H in column I_H, sqrt weights (P,)) of the annotated peaks of these spectra."""
    rows, ws = [], []
    for s in spec_ids:
        mz, it = store.peaks(s)
        if len(mz) == 0:
            continue
        a = int(store.adduct_id[s])
        deltas = ion_deltas(int(store.adducts.charge[a]), float(store.adducts.carrier_mass[a]))
        out = np.zeros((len(mz), N_ANN), np.int64)
        annotate(formula, np.asarray(mz, np.float64), deltas, out)
        m = out[:, A_MATCHED] == 1
        w = np.sqrt(np.asarray(it, np.float64) / max(float(np.max(it)), 1e-12))
        rows.append(out[m, :N_ELEMENTS])
        ws.append(w[m])
    if not rows:
        return np.zeros((0, N_ELEMENTS), np.int64), np.zeros(0)
    return np.concatenate(rows), np.concatenate(ws)


TIERS = ((3, 3), (2, 2), (1, 1), (1, 0))  # (max cuts, max |H shift|)


def coverage(ms: MolStore, row: int, tok: np.ndarray, w: np.ndarray, formula: np.ndarray) -> list[float]:
    """Explained share of the annotated sqrt-intensity at each (max cuts, max |H shift|) tier; the precursor
    explains itself at every tier."""
    f, _ = ms.formula_table(row)
    f = np.asarray(f, np.int64)
    _, _, cuts, _, ff = ms.fragments(row)
    # fewest cuts reaching each formula of the table
    mincut = np.full(len(f), 99, np.int64)
    np.minimum.at(mincut, np.asarray(ff, np.int64), np.asarray(cuts, np.int64))
    heavy = np.ones(N_ELEMENTS, bool)
    heavy[I_H] = False
    key_f: dict[bytes, list[tuple[int, int]]] = {}
    for v, k in zip(np.concatenate([f, formula[None]]), np.r_[mincut, 0], strict=True):
        key_f.setdefault(v[heavy].tobytes(), []).append((int(v[I_H]), int(k)))
    out = []
    for kmax, hmax in TIERS:
        hit = np.zeros(len(tok), bool)
        for i, t in enumerate(tok):
            for h, k in key_f.get(t[heavy].tobytes(), ()):
                if k <= kmax and abs(int(t[I_H]) - h) <= hmax:
                    hit[i] = True
                    break
        out.append(float((w * hit).sum() / max(w.sum(), 1e-12)))
    return out


def main() -> None:
    d = Path(sys.argv[1])
    rng = np.random.default_rng(0)
    with usage.Scope() as scope:
        s = pl.read_parquet(d / "serving.parquet", columns=["qid", "ik14", "is_true", "rank_score", "group", "smiles", "generated", "in_coconut", "in_lotus", "in_library"])
        h = pl.read_parquet(d / "headroom.parquet").filter(pl.col("cls") == "C2", pl.col("rr_W1") < 1, pl.col("n_group").is_not_null())
        above = pl.read_parquet(d / "above_c2.parquet", columns=["qid", "ik14", "tan", "band"])
        q = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid")
        s = s.join(h.select("qid", "pool"), on="qid").filter("group")
        t = s.filter("is_true").group_by("qid").agg(tv=pl.col("rank_score").max())
        s = s.join(t, on="qid").with_columns(role=pl.when("is_true").then(pl.lit("truth"))
                                             .when(pl.col("rank_score") > pl.col("tv")).then(pl.lit("above")).otherwise(pl.lit("below")))
        below = s.filter(pl.col("role") == "below").with_columns(r=pl.Series(rng.random(s.filter(pl.col("role") == "below").height)))
        below = below.sort("r").group_by("qid").head(20).drop("r")
        c = pl.concat([s.filter(pl.col("role") != "below"), below]).unique(["qid", "ik14"])
        cache = mol_cache()
        rows = cache.rows(c["smiles"], workers=8)
        c = c.with_columns(mrow=pl.Series(rows))
        ms = MolStore(cache)
        store = SpectrumStore()
        qq = q.join(h.select("qid"), on="qid")
        fcounts = formula_counts(qq["formula"].to_list())
        out = []
        for i, (qid, spectra) in enumerate(zip(qq["qid"].to_list(), qq["spectra"].to_list(), strict=True)):
            formula = fcounts[i].astype(np.int64)
            tok, w = peak_tokens(store, spectra, formula)
            cq = c.filter(pl.col("qid") == qid)
            for ik, r in zip(cq["ik14"].to_list(), cq["mrow"].to_list(), strict=True):
                out.append((qid, ik, *coverage(ms, int(r), tok, w, formula), float(w.sum())))
        cov = pl.DataFrame(out, schema=["qid", "ik14", "cov", "cov22", "cov11", "cov10", "w_ann"], orient="row")
        c = c.join(cov, on=["qid", "ik14"]).join(above, on=["qid", "ik14"], how="left")
        c.drop("smiles").write_parquet(d / "explain.parquet")
        for col in ("cov22", "cov11", "cov10"):
            tt = c.filter(pl.col("role") == "truth").group_by("qid").agg(tval=pl.col(col).max())
            rr = c.filter(pl.col("role") == "above").join(tt, on="qid").with_columns(
                win=(pl.col("tval") > pl.col(col) + 1e-9).cast(pl.Float64), tie=((pl.col("tval") - pl.col(col)).abs() <= 1e-9).cast(pl.Float64))
            print(col, rr.group_by("pool", "generated").agg(pl.len(), win=pl.col("win").mean(), tie=pl.col("tie").mean(),
                                                               rcov=pl.col(col).mean(), tcov=pl.col("tval").mean()).sort("pool", "generated"))
        tc = c.filter(pl.col("role") == "truth").group_by("qid").agg(tcov=pl.col("cov").max())
        r = c.filter(pl.col("role") != "truth").join(tc, on="qid").with_columns(
            win=(pl.col("tcov") > pl.col("cov") + 1e-9).cast(pl.Float64), tie=((pl.col("tcov") - pl.col("cov")).abs() <= 1e-9).cast(pl.Float64))
        pl.Config.set_tbl_rows(40)
        print("truth coverage:", c.filter(pl.col("role") == "truth").group_by("pool").agg(pl.len(), mean=pl.col("cov").mean(), median=pl.col("cov").median()))
        print(r.group_by("pool", "role").agg(pl.len(), win=pl.col("win").mean(), tie=pl.col("tie").mean(),
                                             rcov=pl.col("cov").mean(), tcov=pl.col("tcov").mean()).sort("pool", "role"))
        print(r.filter(pl.col("role") == "above").group_by("pool", "band", "generated").agg(
            pl.len(), win=pl.col("win").mean(), tie=pl.col("tie").mean(), rcov=pl.col("cov").mean(), tcov=pl.col("tcov").mean()).sort("pool", "band", "generated"))
        # per query: share of above-rivals the truth beats on coverage alone
        print(r.filter(pl.col("role") == "above").group_by("qid", "pool").agg(all_win=pl.col("win").min(), frac=pl.col("win").mean())
              .group_by("pool").agg(pl.len(), all_win=pl.col("all_win").mean(), frac=pl.col("frac").mean()))
    print(scope.report())


if __name__ == "__main__":
    main()
