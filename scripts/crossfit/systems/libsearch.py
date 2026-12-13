from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.pipeline.crossfit import ROOT, panel
from casmi.pipeline.crossfit.entropy import TOL, clean, score_pairs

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
BUDGET = 25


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


def load_peaks(library: Library, t: pl.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    need = set()
    for m in t["neutral"].drop_nulls().to_list():
        need.update(library.rows_of(library.window(m)).tolist())
    rows = np.array(sorted(need), np.int64)
    raw = pq.ParquetFile(TRAIN)
    out, base = {}, 0
    for g in range(raw.num_row_groups):
        n = raw.metadata.row_group(g).num_rows
        sel = rows[(rows >= base) & (rows < base + n)]
        if len(sel):
            got = pl.from_arrow(raw.read_row_group(g, columns=["ms2_mzs", "ms2_normalized_intensities"]))[sel - base]
            for r, a, b in zip(sel.tolist(), got["ms2_mzs"].to_list(), got["ms2_normalized_intensities"].to_list(), strict=True):
                out[r] = (np.asarray(a, np.float32), np.asarray(b, np.float32))
        base += n
    return out


def matches(library: Library, peaks: dict[int, tuple[np.ndarray, np.ndarray]], t: pl.DataFrame, removed: np.ndarray):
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
    return listed, masses, {(m, s): v for m, s, v in best.iter_rows()}, count


def run(library: Library, peaks: dict[int, tuple[np.ndarray, np.ndarray]], t: pl.DataFrame, removed: np.ndarray) -> pl.DataFrame:
    listed, masses, score, count = matches(library, peaks, t, removed)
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
    column = {"served": None, "class": "remove_rows", "all": "remove_rows_all"}
    parts: dict[str, list[pl.DataFrame]] = {arm: [] for arm in args.arms}
    for batch in args.batches:
        t = queries(batch, args.hidden, args.staged)
        peaks = load_peaks(library, t)
        for arm in args.arms:
            removed = np.zeros(0, np.int64) if column[arm] is None else np.asarray(removal.filter(pl.col("batch") == batch)[column[arm]][0], np.int64)
            parts[arm].append(run(library, peaks, t, removed).with_columns(batch=pl.lit(batch)))
        print(batch, len(peaks), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        pl.concat(parts[arm]).write_parquet(OUT / f"{arm}{'_hidden' if args.hidden else ''}{args.tag}.parquet")


if __name__ == "__main__":
    main()
