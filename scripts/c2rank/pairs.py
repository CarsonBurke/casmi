"""What the spectrum can say about W1's C2 failures, on the pairs (truth, rival W1 ranks above it).

    PYTHONPATH=src python scripts/c2rank/pairs.py HEADROOM_DIR

Three reads over explain.py's candidate set (truth, every rival above it, 20 below):
1. Per-token support. Explained-token vectors (k <= 3 fragments, +-3 H; and <= 1 cut, exact H) of truth and rival:
   weight the truth explains and the rival does not (truth_only), and the reverse (rival_only). Net coverage can tie
   while the supports differ.
2. Absence. One-cut fragment ions of the candidate (heavy formula and H, +-1 H as protonated / deprotonated ion,
   neutral mass 50 Da to the precursor) that no annotated query peak matches, as a share of its one-cut ions.
3. Measured rivals. For rivals with a library spectrum, the best same-adduct cosine of a query spectrum to the
   rival's library spectra, against the best to the truth's other corpus spectra (replicates), same library and
   other libraries separately: an observability read on exactly these pairs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import usage
from casmi.inverse.annotate import A_MATCHED, I_H, N_ANN, N_ELEMENTS, annotate, formula_counts, ion_deltas
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import SpectrumStore

ROOT = Path("/home/marvin/Documents/repositories/casmi")
TOL = 0.01


@njit(cache=True)
def cosine(mz1, w1, mz2, w2, tol):
    """Greedy one-to-one peak matching within tol (largest products first); cosine of the matched weights."""
    pairs = []
    for i in range(len(mz1)):
        for j in range(len(mz2)):
            if abs(mz1[i] - mz2[j]) <= tol:
                pairs.append((w1[i] * w2[j], i, j))
    if len(pairs) == 0:
        return 0.0
    prods = np.array([p[0] for p in pairs])
    order = np.argsort(-prods)
    u1 = np.zeros(len(mz1), np.bool_)
    u2 = np.zeros(len(mz2), np.bool_)
    s = 0.0
    for k in order:
        _, i, j = pairs[k]
        if not u1[i] and not u2[j]:
            u1[i] = True
            u2[j] = True
            s += w1[i] * w2[j]
    return s / np.sqrt((w1 ** 2).sum() * (w2 ** 2).sum())


def peaks(store, i):
    mz, it = store.peaks(i)
    it = np.asarray(it, np.float64)
    return np.asarray(mz, np.float64), np.sqrt(it / max(it.max(), 1e-12)) if len(it) else it


_GROUP = None


def copy_group() -> np.ndarray:
    """Copy group per library-store row (`casmi.data.mirrors`; the corpus store's rows are its first rows)."""
    global _GROUP
    if _GROUP is None:
        from casmi.data.mirrors import Mirrors

        _GROUP = Mirrors.open().group
    return _GROUP


def best_cos(store_q, qs, store_r, rs, adduct_q, adduct_r):
    """Best same-adduct cosine of any query spectrum to any reference. A reference in the copy group of any of the
    query's spectra (`casmi.data.mirrors`) is dropped for all of them: the library store holds the corpus rows, and
    libraries mirror each other's records, so a copy is the query itself, not a second acquisition. Processed copies
    (one peak list a subset of another's) are not in the map and stay."""
    group = copy_group()
    own = set(group[np.asarray(list(qs), np.int64)].tolist()) if len(qs) else set()
    q = [(a, *peaks(store_q, a)) for a in qs]
    q = [(a, mq, wq) for a, mq, wq in q if len(mq)]
    best = np.nan
    for b in rs:
        if int(group[b]) in own:
            continue
        mr, wr = peaks(store_r, b)
        if len(mr) == 0:
            continue
        for a, mq, wq in q:
            if adduct_q[a] != adduct_r[b]:
                continue
            c = cosine(mq, wq, mr, wr, TOL)
            best = c if not np.isfinite(best) else max(best, c)
    return best


def tokens(store, spectra, formula):
    rows, ws, hs = [], [], []
    for s in spectra:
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


HEAVY = np.ones(N_ELEMENTS, bool)
HEAVY[I_H] = False


def support(ms, row, tok, formula, prec_mass):
    """(explained vector k<=3 +-3H, explained vector k<=1 exact H, absent share of one-cut ions)."""
    f, fmass = ms.formula_table(row)
    f = np.asarray(f, np.int64)
    _, _, cuts, _, ff = ms.fragments(row)
    ff = np.asarray(ff, np.int64)
    mincut = np.full(len(f), 99, np.int64)
    np.minimum.at(mincut, ff, np.asarray(cuts, np.int64))
    by = {}
    for v, k in zip(np.concatenate([f, formula[None]]), np.r_[mincut, 0], strict=True):
        by.setdefault(v[HEAVY].tobytes(), []).append((int(v[I_H]), int(k)))
    e3 = np.zeros(len(tok), bool)
    e1 = np.zeros(len(tok), bool)
    tk = {}
    for i, t in enumerate(tok):
        hb = t[HEAVY].tobytes()
        tk.setdefault(hb, set()).add(int(t[I_H]))
        for h, k in by.get(hb, ()):
            d = abs(int(t[I_H]) - h)
            if d <= 3:
                e3[i] = True
            if k <= 1 and d == 0:
                e1[i] = True
    one = (mincut == 1) & (np.asarray(fmass) >= 50) & (np.asarray(fmass) < prec_mass - 1)
    n1 = int(one.sum())
    absent = 0
    for v in f[one]:
        hs = tk.get(v[HEAVY].tobytes())
        if hs is None or min(abs(int(v[I_H]) - h) for h in hs) > 1:
            absent += 1
    return e3, e1, absent / n1 if n1 else np.nan


def main() -> None:
    d = Path(sys.argv[1])
    with usage.Scope() as scope:
        sys.path.insert(0, str(Path(__file__).parent))
        from rep import representative

        c = representative(pl.read_parquet(d / "explain.parquet"))
        sv = pl.read_parquet(d / "serving.parquet", columns=["qid", "ik14", "prow"])
        lib = (pl.scan_parquet(ROOT / "data/eval_v2g/pool.parquet").select("lib_mol_id").with_row_index("prow")
               .filter(pl.col("prow").is_in(sv.join(c.select("qid", "ik14"), on=["qid", "ik14"], how="semi")["prow"].implode()))
               .collect())
        c = c.join(sv, on=["qid", "ik14"], how="left").join(lib, on="prow", how="left")
        q = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid")
        q = q.join(c.select("qid").unique(), on="qid")
        ms = MolStore(mol_cache())
        cs = SpectrumStore(ROOT / "data/corpus/spectra_store")
        ls = SpectrumStore(ROOT / "data/library/spectra_store")
        cmeta = cs.meta.select("spec_id", "mol_id", "lib").with_row_index("i")
        lmeta = ls.meta.select("mol_id").with_row_index("i")
        lib_by_mol = dict(lmeta.group_by("mol_id").agg(pl.col("i")).iter_rows())
        corp_by_mol = {m: (ii, ll) for m, ii, ll in cmeta.group_by("mol_id").agg(pl.col("i"), pl.col("lib")).iter_rows()}
        fc = formula_counts(q["formula"].to_list())
        out = []
        for k, (qid, mol, spectra, mass) in enumerate(zip(q["qid"], q["mol_id"], q["spectra"], q["mass"], strict=True)):
            formula = fc[k].astype(np.int64)
            tok, w = tokens(cs, spectra, formula)
            cq = c.filter(pl.col("qid") == qid)
            tr = cq.filter(pl.col("role") == "truth")
            sup = {}
            for ik, r in zip(cq["ik14"], cq["mrow"], strict=True):
                sup[ik] = support(ms, int(r), tok, formula, float(mass))
            te3, te1, tab = sup[tr["ik14"][0]]
            # truth replicates: corpus spectra of the truth not in the query, by library relation
            qlibs = set(cmeta["lib"].gather(list(spectra)).to_list())
            ii, ll = corp_by_mol.get(mol, ([], []))
            rep_same = [i for i, l in zip(ii, ll, strict=True) if i not in set(spectra) and l in qlibs]
            rep_other = [i for i, l in zip(ii, ll, strict=True) if l not in qlibs]
            rs = rs_o = np.nan
            for row in cq.iter_rows(named=True):
                if row["role"] == "truth":
                    continue
                e3, e1, ab = sup[row["ik14"]]
                cos_r = np.nan
                if row["in_library"] and row["lib_mol_id"] is not None and row["lib_mol_id"] in lib_by_mol:
                    cos_r = best_cos(cs, spectra, ls, lib_by_mol[row["lib_mol_id"]], cs.adduct_id, ls.adduct_id)
                    if not np.isfinite(rs):
                        rs = best_cos(cs, spectra, cs, rep_same, cs.adduct_id, cs.adduct_id)
                        rs_o = best_cos(cs, spectra, cs, rep_other, cs.adduct_id, cs.adduct_id)
                tw = max(w.sum(), 1e-12)
                out.append(dict(qid=qid, ik14=row["ik14"], role=row["role"],
                                t_only3=float((w * (te3 & ~e3)).sum() / tw), r_only3=float((w * (e3 & ~te3)).sum() / tw),
                                t_only1=float((w * (te1 & ~e1)).sum() / tw), r_only1=float((w * (e1 & ~te1)).sum() / tw),
                                same3=bool((te3 == e3).all()), abs_t=tab, abs_r=ab, cos_rival=cos_r, cos_rep_same=rs,
                                cos_rep_other=rs_o))
        r = pl.DataFrame(out).join(c.select("qid", "ik14", "pool", "band", "generated"), on=["qid", "ik14"])
        r.write_parquet(d / "pairs.parquet")
        pl.Config.set_tbl_rows(40)
        pl.Config.set_tbl_width_chars(250)
        pl.Config.set_tbl_cols(20)
        from rep import per_query

        r = r.with_columns(pl.col(pl.Float64).fill_nan(None))
        ok = pl.col("abs_t").is_not_null() & pl.col("abs_r").is_not_null()
        print("1-2. support and absence, by role (equal query weight):")
        print(per_query(r, ["pool", "role"], [
            pl.col("same3").cast(pl.Float64).mean().alias("same_support"),
            (pl.col("t_only3") > pl.col("r_only3")).mean().alias("truth_more"), (pl.col("r_only3") > pl.col("t_only3")).mean().alias("rival_more"),
            pl.col("t_only3").mean(), pl.col("r_only3").mean(),
            (pl.col("abs_t") < pl.col("abs_r")).filter(ok).mean().alias("abs_truth_fewer"),
            (pl.col("abs_t") == pl.col("abs_r")).filter(ok).mean().alias("abs_tie"),
            (pl.col("abs_t") > pl.col("abs_r")).filter(ok).mean().alias("abs_rival_fewer")]))
        m = r.filter(pl.col("cos_rival").is_not_null()).with_columns(rep=pl.max_horizontal("cos_rep_same", "cos_rep_other"))
        print("3. rivals with a library spectrum (equal query weight; replicate = best of same/other library):")
        print(per_query(m, ["pool", "role"], [pl.len().alias("pairs"), pl.col("cos_rival").mean(), (pl.col("cos_rival") > 0.8).mean().alias("rival_cos_gt_.8"),
                                               pl.col("rep").is_not_null().mean().alias("has_rep"),
                                               (pl.col("rep") > pl.col("cos_rival")).filter(pl.col("rep").is_not_null()).mean().alias("rep_wins")]))
    print(scope.report())


if __name__ == "__main__":
    main()
