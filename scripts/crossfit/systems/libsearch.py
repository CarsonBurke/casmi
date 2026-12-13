from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.pipeline.crossfit import ROOT, panel

TRAIN = ROOT / "data/raw/competition/train.parquet"
STAGED = ROOT / "data/tmp/v13_crossfit_20261212/staged"
OUT = ROOT / "runs/crossfit/heldout/libsearch"
PROTON = 1.007276
ELECTRON = 0.000548
ADDUCT_SHIFT = {"[M+H]+": PROTON, "[M+NH4]+": 18.033823, "[M-H2O+H]+": PROTON - 18.010565, "[M-2H2O+H]+": PROTON - 36.021129,
                "[M+Na]+": 22.989218, "[M+K]+": 38.963158, "[M-H]-": -PROTON, "[M-H2O-H]-": -PROTON - 18.010565,
                "[M+CH2O2-H]-": 44.998201, "[M+Cl]-": 34.969402}
MONO = {"C": 12.0, "H": 1.00782503207, "D": 2.01410177812, "N": 14.0030740048, "O": 15.99491461956, "S": 31.97207100,
        "P": 30.97376163, "F": 18.99840322, "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473, "Na": 22.9897692809,
        "K": 38.96370668, "Si": 27.9769265325, "B": 11.0093054, "Se": 79.9165213, "As": 74.9215965, "Fe": 55.9349375,
        "Co": 58.933195, "Cu": 62.9295975, "Zn": 63.9291422, "Mg": 23.9850417, "Ca": 39.9625909, "Li": 7.01600455,
        "Al": 26.98153863, "Sn": 119.9021947, "Hg": 201.970643, "Pt": 194.9647911, "Gd": 157.9241039, "Ge": 73.9211778,
        "Sb": 120.9038157, "Te": 129.9062244, "Ti": 47.9479463, "Cr": 51.9405075, "Mn": 54.9380451, "Ni": 57.9353429,
        "Ag": 106.905097, "Au": 196.9665687, "Bi": 208.9803987, "Pb": 207.9766521, "W": 183.9509312, "Mo": 97.9054082,
        "Ru": 101.9043493, "Rh": 102.905504, "Pd": 105.903486, "Zr": 89.9047044, "Ba": 137.9052472, "Cs": 132.905451933,
        "Rb": 84.911789738, "Sr": 87.9056121, "Tl": 204.9744275, "V": 50.9439595, "Ga": 68.9255736, "In": 114.903878}
TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")
WINDOW = 0.01
FLOOR = 0.005
TOP = 200
TOL = 0.01
BUDGET = 25
LN4 = np.log(4.0)


def formula_mass(formula: str | None) -> float:
    if not formula:
        return np.nan
    text = formula.strip().rstrip("+-")
    if TOKEN.sub("", text):
        return np.nan
    total = 0.0
    for element, count in TOKEN.findall(text):
        if element not in MONO:
            return np.nan
        total += MONO[element] * (int(count) if count else 1)
    return total


def clean(mz: np.ndarray, intensity: np.ndarray, precursor: float) -> tuple[np.ndarray, np.ndarray]:
    mz, intensity = np.asarray(mz, np.float32), np.nan_to_num(np.asarray(intensity, np.float32))
    keep = mz <= (precursor + 2.0 if np.isfinite(precursor) else 1e9)
    mz, intensity = mz[keep], intensity[keep]
    if not len(mz) or intensity.max() <= 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    top = intensity.max()
    keep = intensity >= FLOOR * top
    mz, intensity = mz[keep], intensity[keep]
    if len(mz) > TOP:
        order = np.argsort(-intensity, kind="stable")[:TOP]
        mz, intensity = mz[order], intensity[order]
    order = np.argsort(mz, kind="stable")
    return mz[order], intensity[order] / top


@njit(cache=True)
def weight(p):
    p = p / p.sum()
    h = 0.0
    for v in p:
        if v > 0:
            h -= v * np.log(v)
    if h < 3.0:
        p = p ** (0.25 + 0.25 * h)
        p = p / p.sum()
    return p


@njit(cache=True)
def similarity(m1, i1, m2, i2, tol):
    n1, n2 = len(m1), len(m2)
    if n1 == 0 or n2 == 0:
        return 0.0
    a, b = weight(i1.astype(np.float64)), weight(i2.astype(np.float64))
    ps = np.empty(n1 * n2)
    pi = np.empty(n1 * n2, np.int64)
    pj = np.empty(n1 * n2, np.int64)
    k, start = 0, 0
    for x in range(n1):
        while start < n2 and m2[start] < m1[x] - tol:
            start += 1
        y = start
        while y < n2 and m2[y] <= m1[x] + tol:
            s = a[x] + b[y]
            ps[k] = (s * np.log(s) - a[x] * np.log(a[x]) - b[y] * np.log(b[y])) / LN4
            pi[k], pj[k] = x, y
            k += 1
            y += 1
    if k == 0:
        return 0.0
    order = np.argsort(-ps[:k])
    u1, u2 = np.zeros(n1, np.bool_), np.zeros(n2, np.bool_)
    total = 0.0
    for o in order:
        if not u1[pi[o]] and not u2[pj[o]]:
            total += ps[o]
            u1[pi[o]] = True
            u2[pj[o]] = True
    return total


@njit(parallel=True, cache=True)
def score_pairs(qs, rs, mz, intensity, off, tol):
    out = np.zeros(len(qs))
    for t in prange(len(qs)):
        q, r = qs[t], rs[t]
        out[t] = similarity(mz[off[q]:off[q + 1]], intensity[off[q]:off[q + 1]], mz[off[r]:off[r + 1]], intensity[off[r]:off[r + 1]], tol)
    return out


class Library:
    def __init__(self) -> None:
        rows = pl.scan_parquet(TRAIN).select("inchikey14", "molecular_formula", "precursor_mz").collect()
        formulas = rows["molecular_formula"].unique().to_list()
        mass = pl.DataFrame({"molecular_formula": formulas, "mass": [formula_mass(f) for f in formulas]})
        rows = rows.join(mass, on="molecular_formula", how="left", maintain_order="left")
        self.structure = rows["inchikey14"].fill_null("").rank("dense").to_numpy().astype(np.int64) - 1
        order = np.argsort(self.structure, kind="stable")
        first = order[np.searchsorted(self.structure[order], np.arange(self.structure.max() + 1))]
        self.names = rows["inchikey14"].fill_null("").to_numpy()[first]
        self.mass = rows["mass"].to_numpy()[first]
        self.precursor = rows["precursor_mz"].to_numpy()
        self.rows_sorted = order
        self.start = np.searchsorted(self.structure[order], np.arange(self.structure.max() + 2))
        known = np.flatnonzero(np.isfinite(self.mass))
        self.by_mass = known[np.argsort(self.mass[known], kind="stable")]
        self.mass_sorted = self.mass[self.by_mass]

    def window(self, m: float) -> np.ndarray:
        return self.by_mass[np.searchsorted(self.mass_sorted, m - WINDOW):np.searchsorted(self.mass_sorted, m + WINDOW, side="right")]

    def rows_of(self, structures: np.ndarray) -> np.ndarray:
        if not len(structures):
            return np.zeros(0, np.int64)
        return np.concatenate([self.rows_sorted[self.start[s]:self.start[s + 1]] for s in structures])


def queries(batch: int, hidden: bool, staged: Path = STAGED) -> pl.DataFrame:
    t = pl.read_parquet(staged / f"batch{batch:02d}/test.parquet")
    shift = pl.col("adduct").replace_strict(ADDUCT_SHIFT, default=None, return_dtype=pl.Float64)
    positive = pl.col("ionization_mode").str.to_lowercase().str.starts_with("pos")
    t = t.with_columns(move=pl.when(positive & pl.lit(hidden)).then(ELECTRON).otherwise(0.0)).with_columns(precursor_mz=pl.col("precursor_mz") - pl.col("move"))
    return t.with_columns(neutral=pl.col("precursor_mz") - shift)


def run(library: Library, peaks: dict[int, tuple[np.ndarray, np.ndarray]], batch: int, removed: np.ndarray, hidden: bool, staged: Path = STAGED) -> pl.DataFrame:
    t = queries(batch, hidden, staged)
    ok = np.ones(len(library.structure), bool)
    ok[removed] = False
    count = np.bincount(library.structure[ok], minlength=len(library.mass))
    mzs, its, lens, where = [], [], [], {}

    def slot(key, mz, intensity, precursor):
        if key not in where:
            a, b = clean(mz, intensity, precursor)
            where[key] = len(lens)
            mzs.append(a)
            its.append(b)
            lens.append(len(a))
        return where[key]

    qs, rs, owner, structure = [], [], [], []
    listed: dict[str, set[int]] = {}
    masses: dict[str, list[float]] = {}
    for i, row in enumerate(t.iter_rows(named=True)):
        mol = row["molecule_id"]
        listed.setdefault(mol, set())
        if row["neutral"] is None:
            continue
        masses.setdefault(mol, []).append(row["neutral"])
        found = library.window(row["neutral"])
        found = found[count[found] > 0]
        listed[mol].update(found.tolist())
        refs = library.rows_of(found)
        refs = refs[ok[refs]]
        if not len(refs):
            continue
        q = slot(("q", i), np.asarray(row["ms2_mzs"], np.float64) - row["move"], row["ms2_normalized_intensities"], row["precursor_mz"])
        for r in refs.tolist():
            qs.append(q)
            rs.append(slot(("r", r), *peaks[r], library.precursor[r]))
            owner.append(mol)
            structure.append(library.structure[r])
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    sims = score_pairs(np.array(qs, np.int64), np.array(rs, np.int64), np.concatenate(mzs) if mzs else np.zeros(0, np.float32),
                       np.concatenate(its) if its else np.zeros(0, np.float32), off, TOL) if qs else np.zeros(0)
    best = (pl.DataFrame({"molecule_id": owner, "s": structure, "sim": sims}, schema={"molecule_id": pl.String, "s": pl.Int64, "sim": pl.Float64})
            .group_by("molecule_id", "s").agg(pl.col("sim").max()))
    score = {(m, s): v for m, s, v in best.iter_rows()}
    has = np.flatnonzero(count[library.by_mass] > 0)
    out = []
    for mol, found in listed.items():
        ranked = sorted(found, key=lambda s: (-score.get((mol, s), 0.0), -count[s]))
        fallback = False
        if not ranked and mol in masses:
            m = float(np.median(masses[mol]))
            at = np.searchsorted(library.mass_sorted[has], m)
            near = has[max(0, at - BUDGET):min(len(has), at + BUDGET)]
            ranked = library.by_mass[near[np.argsort(np.abs(library.mass_sorted[near] - m), kind="stable")][:BUDGET]].tolist()
            fallback = True
        for rank, s in enumerate(ranked[:BUDGET]):
            out.append({"molecule_id": mol, "rank": rank, "ik14": str(library.names[s]), "score": score.get((mol, s), 0.0), "fallback": fallback})
    return pl.DataFrame(out, schema={"molecule_id": pl.String, "rank": pl.Int64, "ik14": pl.String, "score": pl.Float64, "fallback": pl.Boolean})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=int, nargs="+", default=list(range(9)))
    parser.add_argument("--staged", type=Path, default=STAGED)
    parser.add_argument("--tag", default="")
    parser.add_argument("--arms", nargs="+", default=["served", "class", "all"])
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--removal", type=Path, default=panel.PANEL / "removal_by_batch.parquet")
    args = parser.parse_args()
    library = Library()
    removal = pl.read_parquet(args.removal)
    need = set()
    for batch in args.batches:
        for m in queries(batch, args.hidden, args.staged)["neutral"].drop_nulls().to_list():
            need.update(library.rows_of(library.window(m)).tolist())
    rows = np.array(sorted(need), np.int64)
    got = (pl.scan_parquet(TRAIN).select("ms2_mzs", "ms2_normalized_intensities").with_row_index("row")
           .filter(pl.col("row").is_in(rows)).collect())
    peaks = {r: (np.asarray(a, np.float32), np.asarray(b, np.float32))
             for r, a, b in zip(got["row"].to_list(), got["ms2_mzs"].to_list(), got["ms2_normalized_intensities"].to_list(), strict=True)}
    column = {"served": None, "class": "remove_rows", "all": "remove_rows_all"}
    for arm in args.arms:
        parts = []
        for batch in args.batches:
            removed = np.zeros(0, np.int64) if column[arm] is None else np.asarray(removal.filter(pl.col("batch") == batch)[column[arm]][0], np.int64)
            parts.append(run(library, peaks, batch, removed, args.hidden, args.staged).with_columns(batch=pl.lit(batch)))
        name = f"{arm}{'_hidden' if args.hidden else ''}{args.tag}"
        OUT.mkdir(parents=True, exist_ok=True)
        pl.concat(parts).write_parquet(OUT / f"{name}.parquet")
        print(name, sum(p.height for p in parts), flush=True)


if __name__ == "__main__":
    main()
