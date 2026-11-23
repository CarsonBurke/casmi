"""Hidden-data stress sets for the Kaggle kernel's local e2e (`local_e2e.sh`), which the bundle receipt requires.

v7 (58747217, 2026-11-22) passed its commit run on the visible 400 and then hit an unhandled error on the scoring
rerun: "the hidden dataset can be larger/smaller/different than the public dataset". The visible placeholder holds
7 adducts and well-formed spectra only, so a kernel can pass every rehearsal on it and still fail there. Each set
here is a competition mount (test.parquet in the visible schema, sample_submission.csv) of labelled competition-train
molecules (enveda-np-examples and enveda-180, never NIST), with `cases.json` naming each injected case's molecule:

- `ood`: about 120 molecules. They cover the ten adducts the hidden set is described with, three of which the
  visible set lacks, plus one molecule per edge case:
  - adducts outside the vocabulary, alone and beside a known one; dimers; doubly charged ions; a null or empty adduct;
  - spectra that are empty, 1-peak, null, all-zero, or hold a null m/z;
  - a null, empty, or unparsable collision energy; null instrument and ionisation strings, or unseen ones;
  - an ionisation mode that contradicts the adduct;
  - precursor masses far beyond the train range or null, so the query has no candidates;
  - duplicate spectrum ids, a duplicated row, and 30 spectra for one molecule;
  - ids in unusual formats, and a sample row whose molecule has no spectra;
  - and the file lacks the optional columns (base_peak_intensity, collision_energy_orig and its units). A full
    column set is the 16-molecule e2e's and `big`'s.
- `big`: 3x the visible size (1,200 molecules of the ten adducts, in the visible set's adduct mix). It is the
  memory, VRAM and time test.

The same arguments always give the same sets.

usage: stress_sets.py OUT_DIR [--big N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

M = Path("/home/marvin/Documents/repositories/casmi/data")
VISIBLE = M / "raw/competition"
LIBS = ["enveda-np-examples", "enveda-180"]
TEN = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-",
       "[M+CH2O2-H]-", "[M+Cl]-"]
UNSEEN = ["[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-"]  # in the ten, absent from the visible placeholder
OPTIONAL = ["base_peak_intensity", "collision_energy_orig", "collision_energy_orig_units"]


def digest(s: str, n: int = 8) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def as_test(rows: pl.DataFrame, schema: pl.Schema, prefix: str) -> pl.DataFrame:
    """Train rows in the visible test's schema, under synthetic molecule and spectrum ids."""
    rows = rows.with_columns(
        molecule_id=pl.format(prefix + "{}", pl.col("inchikey14").map_elements(digest, return_dtype=pl.String)),
        spectrum_id=pl.format(prefix + "s{}", pl.int_range(pl.len()).cast(pl.String)),
    )
    if rows.schema["collision_energy_ev"] != pl.List(pl.Float64):
        rows = rows.with_columns(collision_energy_ev=pl.concat_list(pl.col("collision_energy_ev").cast(pl.Float64)))
    rows = rows.with_columns(collision_energy_orig=pl.col("collision_energy_orig").cast(pl.String))
    return rows.select(schema.names()).cast(dict(schema))


def pool(schema: pl.Schema) -> pl.DataFrame:
    """Every labelled np/e180 spectrum of the ten adducts, in the test schema, one molecule id per structure."""
    train = (pl.scan_parquet(VISIBLE / "train.parquet").filter(pl.col("ingest_lib").is_in(LIBS))
             .filter(pl.col("adduct").is_in(TEN)).collect())
    return as_test(train, schema, "x_")


def pick(df: pl.DataFrame, n: int, salt: str, where: pl.Expr | None = None) -> list[str]:
    """n molecule ids of `df` (under `where`) in sha256 order of id and salt: stable under the same inputs."""
    ids = (df if where is None else df.filter(where))["molecule_id"].unique().to_list()
    return sorted(ids, key=lambda m: digest(salt + m, 16))[:n]


def write(out: Path, test: pl.DataFrame, cases: dict, sample_ids: list[str] | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    test.write_parquet(out / "test.parquet")
    ids = sample_ids if sample_ids is not None else sorted(test["molecule_id"].unique().to_list())
    pl.DataFrame({"molecule_id": ids, "smiles": [";".join(["CCO"] * 25)] * len(ids)}).write_csv(out / "sample_submission.csv")
    (out / "cases.json").write_text(json.dumps(cases, indent=1) + "\n")
    print(f"{out.name}: {len(ids)} molecules, {test.height} spectra, {len(cases)} cases -> {out}", flush=True)


def ood(src: pl.DataFrame, visible: pl.DataFrame) -> tuple[pl.DataFrame, dict, list[str]]:
    one = src.group_by("molecule_id").len().filter(pl.col("len") == 1)["molecule_id"]
    singles = src.filter(pl.col("molecule_id").is_in(one.implode()))
    base = []
    for adduct in TEN:  # every adduct, 4 molecules each where the pool has them (the unseen three: all it has, up to 8)
        base += pick(src, 8 if adduct in UNSEEN else 4, adduct, pl.col("adduct") == adduct)
    base += pick(visible, 24, "visible")  # real placeholder molecules beside them
    df = pl.concat([src.filter(pl.col("molecule_id").is_in(base)), visible.filter(pl.col("molecule_id").is_in(base))])
    edge = [m for m in pick(singles, 200, "edge") if m not in base]
    cases: dict[str, dict] = {}

    def case(name: str, what: str, **changes: pl.Expr) -> str:
        nonlocal df
        mol = edge.pop(0)
        rows = singles.filter(pl.col("molecule_id") == mol).with_columns(
            molecule_id=pl.lit(f"e_{name}"), spectrum_id=pl.lit(f"es_{name}"))
        rows = rows.with_columns(**changes).cast(dict(df.schema))
        df = pl.concat([df, rows])
        cases[f"e_{name}"] = {"case": name, "what": what}
        return f"e_{name}"

    null_f = pl.lit(None, pl.List(pl.Float64))
    empty_f = pl.lit([], pl.List(pl.Float64))
    for adduct in ["[M+2H]2+", "[M+H-NH3]+", "[2M+H]+", "[2M+Na]+", "[M]+", "[M+FA-H]-", "[M-2H]2-", "Unknown"]:
        case(f"adduct_{digest(adduct, 4)}", f"only spectrum's adduct {adduct!r}, outside the vocabulary",
             adduct=pl.lit(adduct))
    case("adduct_null", "adduct null", adduct=pl.lit(None, pl.String))
    case("adduct_empty", "adduct ''", adduct=pl.lit(""))
    case("peaks_empty", "empty spectrum", ms2_mzs=empty_f, ms2_normalized_intensities=empty_f)
    case("peaks_one", "1-peak spectrum", ms2_mzs=pl.col("ms2_mzs").list.head(1),
         ms2_normalized_intensities=pl.lit([1.0], pl.List(pl.Float64)))
    case("peaks_null", "null peak lists", ms2_mzs=null_f, ms2_normalized_intensities=null_f)
    case("peaks_zero", "every intensity 0", ms2_normalized_intensities=pl.col("ms2_normalized_intensities").list.eval(pl.element() * 0))
    case("peaks_holed", "a null m/z and intensity inside the peak list",
         ms2_mzs=pl.concat_list(pl.col("ms2_mzs").list.head(1), pl.lit(None, pl.Float64), pl.col("ms2_mzs").list.slice(1)),
         ms2_normalized_intensities=pl.concat_list(pl.col("ms2_normalized_intensities").list.head(1), pl.lit(None, pl.Float64),
                                                   pl.col("ms2_normalized_intensities").list.slice(1)))
    case("peaks_unequal", "one more intensity than m/z", ms2_normalized_intensities=pl.concat_list(
        pl.col("ms2_normalized_intensities"), pl.lit(0.5, pl.Float64)))
    case("peaks_beyond", "a fragment above the precursor and a negative m/z",
         ms2_mzs=pl.concat_list(pl.lit(-1.0, pl.Float64), pl.col("ms2_mzs"), pl.col("precursor_mz") + 50.0),
         ms2_normalized_intensities=pl.concat_list(pl.lit(0.1, pl.Float64), pl.col("ms2_normalized_intensities"), pl.lit(0.1, pl.Float64)))
    case("ce_null", "collision energy null", collision_energy_ev=null_f, collision_energy_orig=pl.lit(None, pl.String))
    case("ce_empty", "collision energy []", collision_energy_ev=empty_f)
    case("ce_text", "collision energy 'HCD stepped' with unit '%'", collision_energy_orig=pl.lit("HCD stepped"),
         collision_energy_orig_units=pl.lit("%"))
    case("instrument_null", "instrument and ionisation null", instrument_type=pl.lit(None, pl.String),
         ionization_mode=pl.lit(None, pl.String))
    case("instrument_new", "instrument 'Orbitrap Astral', ionisation 'POS'", instrument_type=pl.lit("Orbitrap Astral"),
         ionization_mode=pl.lit("POS"))
    case("mode_contradicts", "ionisation mode opposite to the adduct's charge", ionization_mode=pl.when(
        pl.col("adduct").str.ends_with("-")).then(pl.lit("positive")).otherwise(pl.lit("negative")))
    case("mass_huge", "precursor m/z 3,500: no candidates", precursor_mz=pl.lit(3500.0))
    case("mass_tiny", "precursor m/z 12.5: no candidates", precursor_mz=pl.lit(12.5))
    case("mass_null", "precursor m/z null", precursor_mz=pl.lit(None, pl.Float64))
    case("bpi_null", "base peak intensity null", base_peak_intensity=pl.lit(None, pl.Float64))
    dup = case("dup_row", "the same spectrum twice")
    df = pl.concat([df, df.filter(pl.col("molecule_id") == dup)])
    clash = case("dup_spectrum_id", "a spectrum id another molecule's spectrum also has")
    df = df.with_columns(spectrum_id=pl.when(pl.col("molecule_id") == clash).then(pl.lit(df["spectrum_id"][0]))
                         .otherwise("spectrum_id"))
    for name, mol_id in [("id_numeric", "12345"), ("id_long", "m_" + "f" * 120), ("id_spaces", "m 0 1")]:
        cases[case(name, f"molecule id {mol_id!r}")]["molecule_id"] = mol_id
        df = df.with_columns(molecule_id=pl.when(pl.col("molecule_id") == f"e_{name}").then(pl.lit(mol_id))
                             .otherwise("molecule_id"))
    # No pool molecule has 30 spectra (the most is 9), so one molecule's spectra are repeated to 30 under new ids.
    many = pick(src.group_by("molecule_id").len().filter(pl.col("len") >= 5), 1, "many")[0]
    rows = src.filter(pl.col("molecule_id") == many)
    rows = pl.concat([rows] * -(-30 // rows.height)).head(30).with_columns(
        molecule_id=pl.lit("e_many_spectra"), spectrum_id=pl.format("es_many_{}", pl.int_range(pl.len())))
    df = pl.concat([df, rows])
    cases["e_many_spectra"] = {"case": "many_spectra", "what": "30 spectra, one molecule's repeated"}
    mixed = pick(src.group_by("molecule_id").len().filter(pl.col("len") >= 3), 1, "mixed")[0]
    rows = src.filter(pl.col("molecule_id") == mixed).head(3)
    df = pl.concat([df, rows.with_columns(adduct=pl.Series(["[M+2H]2+", rows["adduct"][1], "[M+H-NH3]+"]))])
    cases[mixed] = {"case": "adduct_mixed", "what": "unknown adducts beside a known one"}
    sample = sorted(df["molecule_id"].unique().to_list()) + ["e_no_spectra"]
    cases["e_no_spectra"] = {"case": "no_spectra", "what": "a sample row with no spectrum in test.parquet"}
    return df, cases, sample


def big(src: pl.DataFrame, visible: pl.DataFrame, n: int) -> pl.DataFrame:
    """The visible 400 and np/e180 molecules to n in all, drawn to the visible set's adduct mix (its share of
    molecules by first adduct), the unseen three at the visible set's rarest adducts' share."""
    first = visible.group_by("molecule_id").agg(pl.col("adduct").first())["adduct"].value_counts()
    share = {a: c / first["count"].sum() for a, c in first.iter_rows()}
    rare = min(share.values())
    weights = {a: share.get(a, rare) for a in TEN}
    total = sum(weights.values())
    need = n - visible["molecule_id"].n_unique()
    by_first = src.group_by("molecule_id").agg(pl.col("adduct").first())
    chosen: list[str] = []
    for adduct, w in weights.items():
        chosen += pick(by_first, round(need * w / total), "big" + adduct, pl.col("adduct") == adduct)
    chosen += pick(by_first, need - len(chosen), "big-rest", ~pl.col("molecule_id").is_in(chosen))
    return pl.concat([visible, src.filter(pl.col("molecule_id").is_in(chosen))])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("--big", type=int, default=1200)
    a = p.parse_args()
    visible = pl.read_parquet(VISIBLE / "test.parquet")
    src = pool(visible.schema)
    test, cases, sample = ood(src, visible)
    write(a.out / "ood", test.drop(OPTIONAL), cases, sample)
    write(a.out / "big", big(src, visible, a.big), {})


if __name__ == "__main__":
    main()
