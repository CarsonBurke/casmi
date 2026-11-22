"""Fragment coverage scored against a size-matched null, per shortlist row (lead, from npchem's rearrangement study,
ABLATIONS 0ebc6cbc).

On the NP queries the truth's bond-cut fragments cover the explained peaks barely better than random subformulas, and
the isomers that beat it carry about 1.18x more fragment formulas. A coverage that rewards raw reach (fwd_explained,
and the k3-basis emissions behind omni) therefore pays fragment-rich isomers for their basis size. This scores, per
row:

  cov_k3      the explained weight its k <= 3 bond-cut fragment formulas reach (H -3..+3, under the record's carriers,
              max(20 ppm, 2 mDa)), over the explained weight: npchem's `rearr_basis.py` k3 coverage
  cov_null    the coverage expected of as many random admissible subformulas of the row's formula (RDBE >= -1, at least
              one heavy atom, as `casmi.inverse.annotate`), drawn without replacement: exact, not sampled. A peak that r
              of the N admissible subformulas reach is missed by n random ones with probability C(N - r, n) / C(N, n).
  cov_excess  cov_k3 - cov_null
  cov_formulas  n, the row's distinct k3 fragment formulas

Peaks: each of the query's spectra with a singly charged, single-molecule adduct, below precursor - 1.6, weighted by
sqrt intensity, explained where a subformula of the row's formula matches (`annotate`, 20 ppm). Per row the mean over
its query's spectra; null where no spectrum has an explained peak, or the structure does not fragment.

    python scripts/ranker/covnull.py [--workers 4] [--out data/tmp/ranker_20261121/covnull/covnull.parquet]
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import gammaln

CASMI = Path("/home/marvin/Documents/repositories/casmi")
DATA = CASMI / "data"
SHORTLIST = CASMI / ".worktrees/omni-full/data/tmp/omnifull_20261120/readout/cands_omni-kin2.parquet"
M_H = 1.00782503207
H_WINDOW = np.arange(-3, 4)
CAP = 1 << 20
COLUMNS = ("cov_k3", "cov_null", "cov_excess", "cov_formulas")


def tolerance(mz: np.ndarray) -> np.ndarray:
    return np.maximum(mz * 20e-6, 0.002)


def ion_masses(neutral: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    """Sorted ion m/z of neutral masses under the H window and the carriers."""
    ions = neutral[:, None, None] + H_WINDOW[None, :, None] * M_H + deltas[np.isfinite(deltas)][None, None, :]
    return np.sort(ions.ravel())


def reached(ions: np.ndarray, mz: np.ndarray) -> np.ndarray:
    """Whether any of the sorted `ions` sits within tolerance of each peak."""
    if not len(ions):
        return np.zeros(len(mz), bool)
    tol = tolerance(mz)
    return np.searchsorted(ions, mz + tol, side="right") > np.searchsorted(ions, mz - tol, side="left")


def reach_counts(neutral: np.ndarray, deltas: np.ndarray, mz: np.ndarray) -> np.ndarray:
    """Per peak, how many of the neutral masses reach it under some H shift and carrier. The shifts are 1 Da apart
    and the carriers further, so no mass reaches a peak twice."""
    m = np.sort(neutral)
    tol = tolerance(mz)
    shifts = (H_WINDOW[:, None] * M_H + deltas[np.isfinite(deltas)][None, :]).ravel()
    lo = mz[None, :] - tol[None, :] - shifts[:, None]
    hi = mz[None, :] + tol[None, :] - shifts[:, None]
    return np.minimum((np.searchsorted(m, hi, side="right") - np.searchsorted(m, lo, side="left")).sum(0), len(m))


def miss_probability(N: int, r: np.ndarray, n: int) -> np.ndarray:
    """C(N - r, n) / C(N, n): the chance that n of N items drawn without replacement miss all r marked ones."""
    r = np.asarray(r, np.float64)
    out = np.zeros_like(r)
    ok = N - r >= n
    rr = r[ok]
    out[ok] = np.exp(gammaln(N - rr + 1) - gammaln(N - rr - n + 1) - gammaln(N + 1) + gammaln(N - n + 1))
    return out


def admissible_subformulas(prec: np.ndarray) -> np.ndarray:
    """Every sub-composition of `prec` with at least one heavy atom and RDBE >= -1 (rows of ELEMENTS counts)."""
    from casmi.chem import ELEMENT_INDEX
    from casmi.inverse.annotate import RDBE_WEIGHT

    h = ELEMENT_INDEX["H"]
    heavy = [e for e in np.flatnonzero(prec) if e != h]
    grids = np.meshgrid(*[np.arange(prec[e] + 1) for e in heavy], np.arange(prec[h] + 1), indexing="ij")
    out = np.zeros((grids[0].size, len(prec)), np.int16)
    for e, g in zip([*heavy, h], grids, strict=True):
        out[:, e] = g.ravel()
    rdbe = 1.0 + out.astype(np.float64) @ RDBE_WEIGHT - 0.5 * out[:, h]
    return out[(out[:, heavy].sum(1) > 0) & (rdbe >= -1.0)]


def fragment_masses(smiles: str) -> np.ndarray | None:
    """The distinct neutral masses of a structure's k <= 3 bond-cut fragment formulas, or None."""
    from rdkit import Chem

    from casmi.chem import ELEMENT_MASSES
    from casmi.fragments import fragment, mol_graph

    mol = Chem.MolFromSmiles(smiles or "")
    g = mol_graph(mol) if mol is not None else None
    if g is None:
        return None
    f = fragment(g, 3, CAP)
    if f.overflowed:
        return None
    return np.unique(np.round(np.unique(f.formulas, axis=0).astype(np.float64) @ ELEMENT_MASSES, 6))


def query_task(task: dict) -> dict[str, np.ndarray]:
    """Every row of one query: its coverage, the null and the excess (rows in the task's order)."""
    from casmi.chem import ELEMENT_MASSES, ELEMENTS, parse_formula
    from casmi.inverse.annotate import A_MATCHED, N_ANN, annotate

    n_rows = len(task["smiles"])
    out = {c: np.full(n_rows, np.nan) for c in COLUMNS}
    formulas = np.asarray(task["formula"], dtype=object)
    for formula in np.unique(formulas):
        rows = np.flatnonzero(formulas == formula)
        parsed = parse_formula(formula) if formula else None
        if not parsed or any(e not in ELEMENTS for e in parsed):
            continue
        fv = np.array([parsed.get(e, 0) for e in ELEMENTS], np.int64)
        sub = admissible_subformulas(fv.astype(np.int16))
        sub_mass = sub.astype(np.float64) @ ELEMENT_MASSES
        spectra = []
        for s in task["spectra"]:
            ann = np.zeros((len(s["mz"]), N_ANN), np.int64)
            annotate(fv, s["mz"], s["deltas"], ann, 20.0)
            ok = ann[:, A_MATCHED] > 0
            if ok.any():
                mz = s["mz"][ok]
                spectra.append((mz, s["w"][ok], s["deltas"], reach_counts(sub_mass, s["deltas"], mz)))
        if not spectra:
            continue
        for i in rows:
            masses = fragment_masses(task["smiles"][i])
            if masses is None:
                continue
            n = min(len(masses), len(sub))
            cov = [float((w * reached(ion_masses(masses, d), mz)).sum() / w.sum()) for mz, w, d, _ in spectra]
            null = [float((w * (1 - miss_probability(len(sub), r, n))).sum() / w.sum()) for _, w, _, r in spectra]
            out["cov_k3"][i], out["cov_null"][i] = np.mean(cov), np.mean(null)
            out["cov_formulas"][i] = len(masses)
    out["cov_excess"] = out["cov_k3"] - out["cov_null"]
    return out


def tasks() -> tuple[pl.DataFrame, list[dict]]:
    from casmi.chem import adduct_carrier, formula_mass, parse_adduct
    from casmi.inverse.annotate import ion_deltas
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    rows = pl.read_parquet(SHORTLIST, columns=["qid", "ik14", "formula"]).with_row_index("row")
    pool = (pl.scan_parquet(DATA / "eval_v2g/pool.parquet").select("ik14", "smiles")
            .join(rows.select("ik14").unique().lazy(), on="ik14", how="semi").unique("ik14").collect())
    rows = rows.join(pool, on="ik14", how="left", maintain_order="left")
    queries = read_queries(DATA / "splits/queries.parquet")
    store = SpectrumStore()
    meta, off, mz_all, in_all = store.meta, store.peak_off, store.mz, store.intensity
    out = []
    for (qid,), li in rows.group_by("qid", maintain_order=True):
        spectra = []
        for s in queries["spectra"][int(qid)]:
            m = meta.row(int(s), named=True)
            a = parse_adduct(m["adduct"]) if m["adduct"] else None
            if a is None or a.n_mol != 1 or abs(a.charge) != 1:
                continue
            _, carrier = adduct_carrier(m["adduct"])
            mz = mz_all[off[s]:off[s + 1]].astype(np.float64)
            it = in_all[off[s]:off[s + 1]].astype(np.float64)
            below = mz < m["precursor_mz"] - 1.6
            if below.any():
                spectra.append({"mz": mz[below], "w": np.sqrt(it[below]),
                                "deltas": ion_deltas(a.charge, formula_mass(carrier) if carrier else np.nan)})
        out.append({"qid": int(qid), "rows": li["row"].to_numpy(), "smiles": li["smiles"].to_list(),
                    "formula": li["formula"].fill_null("").to_list(), "spectra": spectra})
    return rows, out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=DATA / "tmp/ranker_20261121/covnull/covnull.parquet")
    a = ap.parse_args()
    t0 = time.time()
    rows, ts = tasks()
    print(f"{len(ts)} queries, {rows.height} rows ({time.time() - t0:.0f}s)", flush=True)
    cols = {c: np.full(rows.height, np.nan) for c in COLUMNS}
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        for i, (t, r) in enumerate(zip(ts, ex.map(query_task, ts, chunksize=4), strict=True)):
            for c in COLUMNS:
                cols[c][t["rows"]] = r[c]
            if i % 250 == 0:
                print(f"{i + 1}/{len(ts)} ({time.time() - t0:.0f}s)", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows.select("qid", "ik14").with_columns(
        *[pl.Series(c, v, nan_to_null=True) for c, v in cols.items()]).write_parquet(a.out)
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
