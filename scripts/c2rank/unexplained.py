"""Why the C2 truth explains less than the rivals W1 puts above it: the truth's unexplained annotated intensity by cause.

    PYTHONPATH=src python scripts/c2rank/unexplained.py HEADROOM_DIR

Queries and candidates: explain.py's (W1-failed C2 queries; the truth and every rival above it). Each annotated
query peak (best-error subformula of the truth formula, `inverse.annotate`; sqrt intensity) that a candidate's
k <= 3 bond-cleavage fragments do not reach at +-3 H is assigned to the first cause that reaches it:

  alt_formula   another subformula within the annotation tolerance is reached (k <= 3, +-3 H): the annotation's
                formula choice, not the chemistry, misses it
  h_shift_4_6   the peak's heavy formula is reached with 4-6 H moved (extended H transfer / rearrangement)
  loss_frag     a k <= 3 fragment (not the precursor) minus one listed neutral reaches it (+-3 H): multi-step loss
  loss_prec     the precursor minus two listed neutrals reaches it (+-3 H): sequential losses from M
  small_ion     heavy atoms <= 4 (low-mass ions, often unspecific)
  unreached     none of the above: skeletal rearrangement beyond 3 cuts or a wrong formula/adduct

Unannotated sqrt intensity (no subformula of the truth formula within tolerance) is reported beside it. Also per
candidate: distinct heavy formulas of its k <= 3 fragment table (how promiscuous it is).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.inverse.annotate import A_MATCHED, ELEMENT_MASSES as EM, I_H, M_H, N_ANN, N_ELEMENTS, annotate, formula_counts, ion_deltas
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import SpectrumStore

ROOT = Path("/home/marvin/Documents/repositories/casmi")
NEUTRALS = ["H2O", "CO", "CO2", "NH3", "CH2O", "CH4O", "C2H2O", "CHN", "C2H4", "CH4", "CH2O2", "SO3", "H3O4P",
            "C6H10O5", "C6H10O4", "C5H8O4", "C6H8O6", "C3H6", "C2H4O2", "H2S"]
CAUSES = ["explained", "alt_formula", "h_shift_4_6", "loss_frag", "loss_prec", "small_ion", "unreached"]
HEAVY = np.ones(N_ELEMENTS, bool)
HEAVY[I_H] = False
TOL_PPM, TOL_ABS = 20.0, 0.003


def all_annotations(formula, mz, deltas):
    """Per peak: the best-error subformula of `formula` and whether one matched (other subformulas within
    tolerance are tested by mass against the candidate's fragments, the `alt_formula` cause)."""
    out = np.zeros((len(mz), N_ANN), np.int64)
    annotate(formula, mz, deltas, out)
    return out


def main() -> None:
    d = Path(sys.argv[1])
    with usage.Scope() as scope:
        sys.path.insert(0, str(Path(__file__).parent))
        from rep import per_query, representative

        c = pl.read_parquet(d / "explain.parquet", columns=["qid", "ik14", "role", "pool", "mrow", "rank_score"])
        c = representative(c.filter(pl.col("role") != "below"))
        q = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid").join(c.select("qid").unique(), on="qid")
        ms = MolStore(mol_cache())
        st = SpectrumStore()
        neut = formula_counts(NEUTRALS).astype(np.int64)
        fc = formula_counts(q["formula"].to_list()).astype(np.int64)
        out, prom = [], []
        for k, (qid, spectra) in enumerate(zip(q["qid"], q["spectra"], strict=True)):
            formula = fc[k]
            peaks = []  # (heavy key, h, weight, mz, deltas, matched)
            una = 0.0
            for s in spectra:
                mz, it = st.peaks(s)
                if len(mz) == 0:
                    continue
                a = int(st.adduct_id[s])
                if a < 0:
                    continue
                dl = ion_deltas(int(st.adducts.charge[a]), float(st.adducts.carrier_mass[a]))
                mz = np.asarray(mz, np.float64)
                ann = all_annotations(formula, mz, dl)
                w = np.sqrt(np.asarray(it, np.float64) / max(float(np.max(it)), 1e-12))
                for i in range(len(mz)):
                    if ann[i, A_MATCHED]:
                        peaks.append((ann[i, :N_ELEMENTS].copy(), w[i], mz[i], dl))
                    else:
                        una += w[i]
            tot = sum(p[1] for p in peaks)
            cq = c.filter(pl.col("qid") == qid)
            for ik, role, pool, row in cq.select("ik14", "role", "pool", "mrow").iter_rows():
                f, _ = ms.formula_table(int(row))
                f = np.asarray(f, np.int64)
                _, _, cuts, _, ff = ms.fragments(int(row))
                mincut = np.full(len(f), 99, np.int64)
                np.minimum.at(mincut, np.asarray(ff, np.int64), np.asarray(cuts, np.int64))
                keep = mincut <= 3
                fr = np.concatenate([f[keep], formula[None]])
                is_prec = np.r_[np.zeros(keep.sum(), bool), True]
                hk = {}
                for v, p in zip(fr, is_prec, strict=True):
                    hk.setdefault(v[HEAVY].tobytes(), []).append(int(v[I_H]))
                # fragment minus one neutral; precursor minus two neutrals
                lf, lp = {}, {}
                for v in fr[~is_prec]:
                    for n in neut:
                        x = v - n
                        if (x >= 0).all():
                            lf.setdefault(x[HEAVY].tobytes(), []).append(int(x[I_H]))
                for i in range(len(neut)):
                    for j in range(i, len(neut)):
                        x = formula - neut[i] - neut[j]
                        if (x >= 0).all():
                            lp.setdefault(x[HEAVY].tobytes(), []).append(int(x[I_H]))
                # neutral masses of the reachable (+-3 H) fragment formulas, for the alternative-formula test
                fm = np.array([float((v * EM).sum()) for v in fr])
                fh = (fm[:, None] + np.arange(-3, 4)[None] * M_H).ravel()
                fh.sort()
                prom.append((qid, ik, role, pool, len(hk)))
                acc = dict.fromkeys(CAUSES, 0.0)
                for v, w, mz, dl in peaks:
                    hb, h = v[HEAVY].tobytes(), int(v[I_H])

                    def near(table, dh, key=hb, h=h):
                        return any(abs(h - x) <= dh for x in table.get(key, ()))

                    if near(hk, 3):
                        acc["explained"] += w
                        continue
                    tol = max(TOL_PPM * 1e-6 * mz, TOL_ABS)
                    alt = False
                    for dd in dl:
                        if np.isfinite(dd):
                            j = np.searchsorted(fh, mz - dd - tol)
                            alt |= j < len(fh) and fh[j] <= mz - dd + tol
                    if alt:
                        acc["alt_formula"] += w
                    elif near(hk, 6):
                        acc["h_shift_4_6"] += w
                    elif near(lf, 3):
                        acc["loss_frag"] += w
                    elif near(lp, 3):
                        acc["loss_prec"] += w
                    elif v[HEAVY].sum() <= 4:
                        acc["small_ion"] += w
                    else:
                        acc["unreached"] += w
                out.append(dict(qid=qid, ik14=ik, role=role, pool=pool, w_ann=tot, w_unann=una,
                                **{k_: acc[k_] / max(tot, 1e-12) for k_ in CAUSES}))
        r = pl.DataFrame(out)
        r.write_parquet(d / "unexplained.parquet")
        p = pl.DataFrame(prom, schema=["qid", "ik14", "role", "pool", "n_heavy_formulas"], orient="row")
        pl.Config.set_tbl_cols(20)
        pl.Config.set_tbl_width_chars(250)
        print("share of annotated sqrt intensity by cause (equal query weight; truth = the metric representative):")
        print(per_query(r, ["pool", "role"], [*[pl.col(k_).mean().round(3) for k_ in CAUSES],
                                              (pl.col("w_unann") / (pl.col("w_unann") + pl.col("w_ann"))).mean().alias("unann")]))
        tr = r.filter(pl.col("role") == "truth").select("qid", *[pl.col(k_).alias("t_" + k_) for k_ in CAUSES])
        ab = r.filter(pl.col("role") == "above").join(tr, on="qid")
        print("above-rival minus truth (pairs averaged within a query, then over queries):")
        print(per_query(ab, ["pool"], [*[(pl.col(k_) - pl.col("t_" + k_)).mean().alias("d_" + k_) for k_ in CAUSES],
                                       ((pl.col("explained") + pl.col("loss_frag")) - (pl.col("t_explained") + pl.col("t_loss_frag"))).mean().alias("d_with_loss")]))
        tp = p.filter(pl.col("role") == "truth").select("qid", t_n=pl.col("n_heavy_formulas"))
        print("promiscuity: distinct heavy formulas of the k<=3 table, rival vs truth (equal query weight):")
        print(per_query(p.filter(pl.col("role") == "above").join(tp, on="qid"), ["pool"], [
            pl.col("n_heavy_formulas").mean().alias("rival"), pl.col("t_n").mean().alias("truth"),
            (pl.col("n_heavy_formulas") > pl.col("t_n")).mean().alias("rival_more")]))
    print(scope.report())


if __name__ == "__main__":
    main()
