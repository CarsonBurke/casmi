"""Replay blind clean-z formula issuance and diagnose misses with late labels."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.chem import ELECTRON, TEST_ADDUCTS, formula_mass, parse_adduct, parse_formula
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_evolve_read import _truth_path
from scripts.editsearch.c3_macro_inputs import CORPUS_META, PPM, _guarded_catalogue
from scripts.editsearch.c3_neighbor import SIZES
from scripts.editsearch.c3_neighbor_beam import _slates
from scripts.editsearch.c3_neighbor_inputs import C3, KEY

FORMAT = "c3-clean-z-formula-diagnosis-v1"
POOLS = {name: SIZES[name] for name in ("z_np", "z_other")}
WINDOWS = (5, 10, 20, 30)
CUTOFFS = (1, 3, 5, 8)
PHYSICS = {name: parse_adduct(name) for name in TEST_ADDUCTS}
SCANS = {"qid": pl.Int64, "spectrum_row": pl.Int64, "adduct": pl.String, "mode": pl.String,
         "precursor_mz": pl.Float64, "charge": pl.Int64, "n_mol": pl.Int64, "neutral_mass": pl.Float64,
         "scan_status": pl.String, "mode_disagrees": pl.Boolean, "alternate_adducts": pl.List(pl.String),
         "alternate_masses": pl.List(pl.Float64)}
RANKS = {"qid": pl.Int64, "formula": pl.String, "rank": pl.Int64, "neutral_mass": pl.Float64,
         "isomer_row": pl.UInt32, "error_da": pl.Float64, "error_ppm": pl.Float64}


def _valid_mass(value: float | None) -> bool:
    return value is not None and np.isfinite(value) and value > 0


def _scan_ions(precursors: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for qid, spectrum, name, mode, mz in precursors.iter_rows():
        ion = parse_adduct(name) if name else None
        measured_mode = (mode or "").strip().lower()
        polarity_available = measured_mode in ("positive", "negative")
        ion_valid = ion is not None and ion.n_mol > 0 and ion.charge != 0
        disagrees = ion_valid and polarity_available and ion.mode != measured_mode
        polarity = measured_mode if polarity_available else ion.mode if ion_valid else None
        neutral = ion.neutral_mass(mz) if ion_valid and _valid_mass(mz) else None
        alternatives = {}
        if _valid_mass(mz) and polarity is not None:
            for label, alternative in PHYSICS.items():
                same_ion = ion_valid and (ion.n_mol, ion.delta, ion.charge) == (
                    alternative.n_mol, alternative.delta, alternative.charge)
                if alternative.mode == polarity and not same_ion:
                    mass = alternative.neutral_mass(mz)
                    if _valid_mass(mass):
                        alternatives[label] = mass
        if not _valid_mass(mz):
            status = "invalid_precursor"
        elif name is None or not name.strip():
            status = "missing_annotation"
        elif not ion_valid:
            status = "uninterpretable_annotation"
        elif not _valid_mass(neutral):
            status = "invalid_annotated_neutral_mass"
        else:
            status = "usable"
        rows.append((qid, spectrum, name, mode, mz, ion.charge if ion_valid else None,
                     ion.n_mol if ion_valid else None, neutral, status, disagrees,
                     list(alternatives), list(alternatives.values())))
    return pl.DataFrame(rows, schema=SCANS, orient="row")


def _physical_scans(queries: pl.DataFrame, path: Path) -> pl.DataFrame:
    roster = (queries.select("qid", "spectra").explode("spectra", empty_as_null=False)
              .rename({"spectra": "spectrum_row"}))
    metadata = (pl.scan_parquet(path).with_row_index("spectrum_row")
                .select(pl.col("spectrum_row").cast(pl.Int64), "adduct", "mode", "precursor_mz")
                .join(roster.select("spectrum_row").unique().lazy(), on="spectrum_row", how="semi").collect())
    if len(metadata) != roster["spectrum_row"].n_unique() or roster.is_duplicated().any():
        raise ValueError("clean-z precursor scans must resolve to unique acquisitions in the signed store")
    return _scan_ions(roster.join(metadata, on="spectrum_row", validate="m:1").sort("qid", "spectrum_row"))


def _rank_windows(masses: pl.DataFrame, catalogue: pl.DataFrame) -> pl.DataFrame:
    """Rank distinct formula windows by the best physical row's residual and ordinal."""
    neutral = catalogue["neutral_mass"].to_numpy()
    physical = catalogue["isomer_row"].to_numpy()
    recipes = catalogue["formula"]
    rows = []
    radius = max(WINDOWS) * 1e-6
    for qid, observed in masses.iter_rows():
        lo, hi = np.searchsorted(neutral, [observed * (1 - radius), observed * (1 + radius)])
        idx = np.arange(lo, hi)
        ordered = idx[np.lexsort((physical[idx], np.abs(neutral[idx] - observed)))]
        seen = set()
        for row, formula in zip(ordered, recipes.gather(ordered).to_list(), strict=True):
            if formula not in seen:
                seen.add(formula)
                error = float(neutral[row] - observed)
                rows.append((qid, formula, len(seen), float(neutral[row]), int(physical[row]),
                             error, error / observed * 1e6))
    return pl.DataFrame(rows, schema=RANKS, orient="row")


def _inside(ppm: int | float, mass: str = "neutral_mass", measured: str = "query_mass") -> pl.Expr:
    """The production search includes the lower mass endpoint and excludes the upper."""
    return ((pl.col(mass) >= pl.col(measured) * (1 - ppm * 1e-6))
            & (pl.col(mass) < pl.col(measured) * (1 + ppm * 1e-6))).fill_null(False)


def _verify_issuance(queries: pl.DataFrame, scans: pl.DataFrame, windows: pl.DataFrame) -> None:
    q = queries.select("qid", "formula", "formula_status", "query_mass").sort("qid")
    medians = (scans.group_by("qid").agg(query_mass=pl.col("neutral_mass").median())
               .filter(pl.col("query_mass").is_finite() & (pl.col("query_mass") > 0)))
    best = (windows.join(medians, on="qid", validate="m:1").filter(_inside(PPM))
            .sort("rank").unique(subset="qid", keep="first").select("qid", "formula"))
    issued = (q.select("qid").join(medians, on="qid", how="left", validate="1:1")
              .join(best, on="qid", how="left", validate="1:1")
              .with_columns(formula_status=pl.when(pl.col("query_mass").is_null()).then(pl.lit("no_neutral_mass"))
                            .when(pl.col("formula").is_null()).then(pl.lit("no_clean_db_formula"))
                            .otherwise(pl.lit("mass_window"))).select(q.columns).sort("qid"))
    if not q.equals(issued):
        changed = q.join(issued, on="qid", suffix="_replay", validate="1:1").filter(pl.any_horizontal(
            pl.col(name).ne_missing(pl.col(f"{name}_replay")) for name in q.columns[1:]))
        raise ValueError(f"precursor/catalogue replay changed {len(changed)} sealed formula issuance rows")


def _write(path: Path, name: str, tables: dict[str, pl.DataFrame], inputs: dict, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(path) as dest:
        for table, frame in tables.items():
            frame.write_parquet(dest / table)
        info = receipt.receipt(inputs, config)
        info["outputs"] = {table: receipt.file_digest(dest / table) for table in tables}
        receipt.write(dest / name, info)


def stage(data: Path, slates: Path, out: Path) -> None:
    with usage.Scope() as scope:
        signed, _, blocked, seal = _slates(data, slates)
        prior = read_json(seal)["config"]["clean_z"]["db"]
        queries = (signed.filter(panel="clean_z")
                   .select(*KEY, "pool", "spectra", "stratum", "query_mass", "formula", "formula_status").sort(*KEY))
        if dict(queries.group_by("pool").len().iter_rows()) != POOLS or queries["qid"].is_duplicated().any():
            raise ValueError("formula replay requires the entire signed clean-z roster")
        metadata = require_digest(data / CORPUS_META, prior["precursors"])
        catalogue, proof = _guarded_catalogue(data, blocked)
        if any(prior[name] != value for name, value in proof.items()) or prior["ppm"] != PPM:
            raise ValueError("formula replay uses another guarded catalogue or ppm window")
        scans = _physical_scans(queries, metadata)
        windows = _rank_windows(queries.select("qid", "query_mass").drop_nulls(), catalogue)
        _verify_issuance(queries, scans, windows)
        formulas = (catalogue.group_by("formula").agg(catalogue_rows=pl.len(),
                    lightest_mass=pl.col("neutral_mass").min(), heaviest_mass=pl.col("neutral_mass").max())
                    .sort("formula"))
    _write(out, "stage.json", {"queries.parquet": queries, "scans.parquet": scans, "windows.parquet": windows,
                              "catalogue_formulas.parquet": formulas},
           {"slates": seal, "c3": data / C3 / "manifest.json", "macro_adapter": Path(__file__).with_name(
               "c3_macro_inputs.py")},
           {"format": FORMAT, "catalogue": prior, "ppm": WINDOWS, "alternate_adducts": TEST_ADDUCTS,
            "scope": scope.report(), "process": usage.process()})


def _mass_of(formula: str) -> float:
    counts = parse_formula(formula)
    mass = formula_mass(counts)
    charge = re.search(r"([+-])(\d*)$", formula)
    if charge:
        direction, magnitude = charge.groups()
        mass -= (1 if direction == "+" else -1) * int(magnitude or 1) * ELECTRON
    if not _valid_mass(mass):
        raise ValueError(f"nonpositive clean-z truth formula mass for {formula}")
    return mass


def _label_scans(scans: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    labeled = scans.join(truth.select("qid", "truth_mass"), on="qid", validate="m:1")
    alt_ppm = []
    alt_label = []
    for mass, names, neutral in labeled.select("truth_mass", "alternate_adducts", "alternate_masses").iter_rows():
        if not neutral:
            alt_ppm.append(None)
            alt_label.append(None)
            continue
        errors = [(mass - candidate) / candidate * 1e6 for candidate in neutral]
        closest = min(range(len(errors)), key=lambda i: abs(errors[i]))
        alt_ppm.append(errors[closest])
        alt_label.append(names[closest])
    return labeled.with_columns(
        annotated_ppm=pl.when(pl.col("scan_status") == "usable")
        .then((pl.col("truth_mass") / pl.col("neutral_mass") - 1) * 1e6),
        closest_alternate_adduct=pl.Series(alt_label, dtype=pl.String),
        alternate_ppm=pl.Series(alt_ppm, dtype=pl.Float64),
    )


def _scan_summary(scans: pl.DataFrame) -> pl.DataFrame:
    return scans.group_by("qid").agg(
        scans=pl.len(), usable_scans=(pl.col("scan_status") == "usable").sum(),
        adducts=pl.col("adduct").drop_nulls().n_unique(), charges=pl.col("charge").drop_nulls().n_unique(),
        missing_or_uninterpretable=(pl.col("adduct").is_null() | pl.col("charge").is_null()).any(),
        invalid_precursor=(pl.col("scan_status") == "invalid_precursor").any(),
        multicharged=(pl.col("charge").abs() > 1).any(), multimolecular=(pl.col("n_mol") > 1).any(),
        mode_disagrees=pl.col("mode_disagrees").any(),
        annotated_min_abs_ppm=pl.col("annotated_ppm").abs().min(),
        alternate_min_abs_ppm=pl.col("alternate_ppm").abs().min(),
        **{f"{source}_within_{ppm}": (pl.col(f"{source}_ppm").abs() <= ppm).sum()
           for ppm in WINDOWS for source in ("annotated", "alternate")},
    )


def _reason() -> pl.Expr:
    return (pl.when("right_formula").then(pl.lit("right_formula"))
            .when(pl.col("query_mass").is_null()).then(pl.lit("no_interpretable_neutral_mass"))
            .when(pl.col("catalogue_rows").is_null()).then(pl.lit("formula_absent_from_guarded_index"))
            .when(~pl.col("truth_in_10")).then(
                pl.when(pl.col("annotated_within_10") > 0).then(pl.lit("median_outside_10ppm_annotated_scan_fits"))
                .when(pl.col("alternate_within_10") >= 2).then(pl.lit("median_outside_10ppm_multiple_alternate_scans_fit"))
                .when(pl.col("alternate_within_10") == 1).then(pl.lit("median_outside_10ppm_one_alternate_scan_fits"))
                .otherwise(pl.lit("median_outside_10ppm_no_tested_scan_fits")))
            .when(pl.col("best_error_da").abs() == pl.col("truth_error_da").abs())
            .then(pl.lit("mass_distance_tie"))
            .otherwise(pl.lit("closer_competing_formula"))).alias("first_reason")


def _evaluate(queries: pl.DataFrame, truths: pl.DataFrame, scans: pl.DataFrame, windows: pl.DataFrame,
              formulas: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    truth = truths.rename({"formula": "truth_formula"}).with_columns(
        truth_mass=pl.Series([_mass_of(name) for name in truths["formula"]], dtype=pl.Float64))
    labeled = _label_scans(scans, truth)
    ranked = (windows.join(queries.select("qid", "query_mass"), on="qid", validate="m:1").sort("qid", "rank")
              .with_columns(**{f"in_{ppm}": _inside(ppm) for ppm in WINDOWS})
              .with_columns(**{f"rank_{ppm}": pl.when(pl.col(f"in_{ppm}"))
                               .then(pl.col(f"in_{ppm}").cum_sum().over("qid")) for ppm in WINDOWS}))
    issued = ranked.group_by("qid").agg(
        best_error_da=pl.col("error_da").filter(pl.col("rank_10") == 1).first(),
        **{f"formulas_{ppm}": pl.col(f"in_{ppm}").sum() for ppm in WINDOWS},
    )
    found = (ranked.join(truth.select("qid", "truth_formula"), left_on=["qid", "formula"],
                        right_on=["qid", "truth_formula"], validate="1:1")
             .select("qid", *[f"rank_{ppm}" for ppm in WINDOWS], truth_error_da="error_da",
                     **{f"truth_in_{ppm}": f"in_{ppm}" for ppm in WINDOWS}))
    physical = (*[f"{source}_within_{ppm}" for source in ("annotated", "alternate") for ppm in WINDOWS],
                "scans", "usable_scans", "adducts", "charges")
    flags = ("missing_or_uninterpretable", "invalid_precursor", "multicharged", "multimolecular", "mode_disagrees")
    per_query = (queries.join(truth, on=[*KEY, "pool"], validate="1:1")
                 .join(formulas.rename({"formula": "truth_formula"}), on="truth_formula", how="left", validate="m:1")
                 .join(issued, on="qid", how="left", validate="1:1")
                 .join(found, on="qid", how="left", validate="1:1")
                 .join(_scan_summary(labeled), on="qid", how="left", validate="1:1")
                 .with_columns(pl.col(*physical, *[f"formulas_{ppm}" for ppm in WINDOWS]).fill_null(0),
                               pl.col(*flags, *[f"truth_in_{ppm}" for ppm in WINDOWS]).fill_null(False),
                               right_formula=(pl.col("formula") == pl.col("truth_formula")).fill_null(False),
                               median_ppm=(pl.col("truth_mass") / pl.col("query_mass") - 1) * 1e6)
                 .with_columns(_reason()).sort(*KEY))
    replay = (per_query["rank_10"] == 1).fill_null(False)
    if not per_query["right_formula"].equals(replay):
        raise ValueError("the audited 10ppm K1 recall differs from the sealed blind formula recall")
    return per_query, labeled.sort("qid", "spectrum_row")


def _summary(rows: pl.DataFrame, scans: pl.DataFrame) -> dict:
    windows = rows.group_by("pool").agg(
        queries=pl.len(), formula_indexed=pl.col("catalogue_rows").is_not_null().sum(),
        **{f"median_mass_fits_{ppm}": (pl.col("median_ppm").abs() <= ppm).sum() for ppm in WINDOWS},
        **{f"any_annotated_fits_{ppm}": (pl.col(f"annotated_within_{ppm}") > 0).sum() for ppm in WINDOWS},
        **{f"any_alternate_fits_{ppm}": (pl.col(f"alternate_within_{ppm}") > 0).sum() for ppm in WINDOWS},
        **{f"two_alternate_fit_{ppm}": (pl.col(f"alternate_within_{ppm}") >= 2).sum() for ppm in WINDOWS},
        **{f"any_ion_fits_{ppm}": ((pl.col(f"annotated_within_{ppm}") > 0)
                                  | (pl.col(f"alternate_within_{ppm}") > 0)).sum() for ppm in WINDOWS},
        **{f"recall_{ppm}_all": pl.col(f"truth_in_{ppm}").sum() for ppm in WINDOWS},
        **{f"recall_{ppm}_k{k}": (pl.col(f"rank_{ppm}") <= k).sum() for ppm in WINDOWS for k in CUTOFFS},
        **{f"mean_formulas_{ppm}": pl.col(f"formulas_{ppm}").mean() for ppm in WINDOWS},
    ).sort("pool")
    query_flags = (rows.group_by("pool", "right_formula").agg(
        queries=pl.len(), heterogeneous_adducts=(pl.col("adducts") > 1).sum(),
        heterogeneous_charges=(pl.col("charges") > 1).sum(),
        **{name: pl.col(name).sum() for name in ("missing_or_uninterpretable", "invalid_precursor", "multicharged",
                                               "multimolecular", "mode_disagrees")},
        **{f"{field}_abs_p{int(q * 100)}": pl.col(field).abs().quantile(q)
           for field in ("median_ppm", "annotated_min_abs_ppm", "alternate_min_abs_ppm") for q in (.5, .9, .95)},
    ).sort("pool", "right_formula"))
    scan_adducts = (scans.join(rows.select("qid", "pool", "right_formula"), on="qid", validate="m:1")
                    .group_by("pool", "right_formula", "adduct", "mode", "charge", "scan_status")
                    .agg(scans=pl.len(), annotated_within_10=(pl.col("annotated_ppm").abs() <= 10).sum(),
                         alternate_within_10=(pl.col("alternate_ppm").abs() <= 10).sum())
                    .sort("pool", "right_formula", "adduct", "mode", "charge", "scan_status"))
    misses = (rows.filter(~pl.col("right_formula"))
              .group_by("pool", indexed=pl.col("catalogue_rows").is_not_null()).agg(
                  misses=pl.len(), any_annotated=(pl.col("annotated_within_10") > 0).sum(),
                  two_annotated=(pl.col("annotated_within_10") >= 2).sum(),
                  any_alternate_only=((pl.col("annotated_within_10") == 0)
                                      & (pl.col("alternate_within_10") > 0)).sum(),
                  two_alternate_only=((pl.col("annotated_within_10") == 0)
                                      & (pl.col("alternate_within_10") >= 2)).sum(),
              ).sort("pool", "indexed"))
    return {"windows": windows.to_dicts(), "query_flags": query_flags.to_dicts(), "miss_physics": misses.to_dicts(),
            "scan_adducts": scan_adducts.to_dicts(),
            "first_reasons": rows.group_by("pool", "first_reason").len().sort("pool", "first_reason").to_dicts()}


def read(data: Path, staged: Path, out: Path) -> None:
    with usage.Scope() as scope:
        seal = staged / "stage.json"
        signed = read_json(seal)
        if signed["config"]["format"] != FORMAT:
            raise ValueError("formula labels require the sealed diagnosis evidence")
        require_digest(data / C3 / "manifest.json", signed["inputs"]["c3"])
        paths = {name: require_digest(staged / name, signed["outputs"][name]) for name in (
            "queries.parquet", "scans.parquet", "windows.parquet", "catalogue_formulas.parquet")}
        queries = pl.read_parquet(paths["queries.parquet"])
        scans = pl.read_parquet(paths["scans.parquet"])
        windows = pl.read_parquet(paths["windows.parquet"])
        formulas = pl.read_parquet(paths["catalogue_formulas.parquet"])
        labels = _truth_path(data / C3)
        truths = (pl.scan_parquet(labels).filter((pl.col("panel") == "clean_z") & pl.col("pool").is_in(list(POOLS)))
                  .select(*KEY, "pool", "formula").sort(*KEY).collect())
        if not truths.select(*KEY, "pool").equals(queries.select(*KEY, "pool")) or truths["formula"].null_count():
            raise ValueError("late clean-z formula labels do not match the signed physical bags")
        rows, labeled_scans = _evaluate(queries, truths, scans, windows, formulas)
        summary = _summary(rows, labeled_scans)
    _write(out, "read.json", {"per_query.parquet": rows, "per_scan.parquet": labeled_scans},
           {"stage": seal, "truths": labels},
           {"format": FORMAT, **summary, "scope": scope.report(), "process": usage.process()})
    print(pl.DataFrame(summary["first_reasons"]), flush=True)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    sub = cli.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("stage")
    freeze.add_argument("--slates", type=Path, required=True)
    freeze.add_argument("--out", type=Path, required=True)
    measure = sub.add_parser("read")
    measure.add_argument("--stage", type=Path, required=True)
    measure.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "stage":
        stage(args.data.resolve(), args.slates.resolve(), args.out.resolve())
    else:
        read(args.data.resolve(), args.stage.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
