import polars as pl
import pytest

from casmi.chem import ELECTRON, parse_adduct
from scripts.editsearch.c3_formula_diagnose import (
    _evaluate,
    _mass_of,
    _rank_windows,
    _scan_ions,
    _summary,
    _verify_issuance,
)
from scripts.editsearch.c3_macro_inputs import _mass_windows


def _annotations(rows):
    return _scan_ions(pl.DataFrame(rows, schema=["qid", "spectrum_row", "adduct", "mode", "precursor"], orient="row"))


def test_formula_mass_preserves_permanent_charge():
    assert _mass_of("C6H12O6+") == _mass_of("C6H12O6") - ELECTRON
    assert _mass_of("C6H12O6-2") == _mass_of("C6H12O6") + 2 * ELECTRON


def test_annotated_ions_widen_within_observed_polarity():
    mass = 195.
    doubly_charged = parse_adduct("[M+2H]2+")
    negative = parse_adduct("[M-H]-")
    dimer = parse_adduct("[2M+Na]+")
    ions = _annotations([
        (1, 1, doubly_charged.name, "positive", doubly_charged.ion_mz(mass)),
        (1, 2, negative.name, "positive", negative.ion_mz(mass)),
        (2, 3, "uncertain", "negative", negative.ion_mz(mass)),
        (2, 4, dimer.name, "positive", dimer.ion_mz(mass)),
        (2, 5, None, "negative", None),
    ])
    assert ions["neutral_mass"].to_list() == [mass, mass, None, mass, None]
    assert ions["charge"].to_list() == [2, -1, None, 1, None]
    assert ions["n_mol"].to_list() == [1, 1, None, 2, None]
    assert ions["mode_disagrees"].to_list() == [False, True, False, False, False]
    assert "[M-H]-" not in ions["alternate_adducts"][1]
    assert "[M-H]-" in ions["alternate_adducts"][2]
    assert ions["scan_status"].to_list() == ["usable", "usable", "uninterpretable_annotation", "usable",
                                            "invalid_precursor"]


def test_replay_matches_incumbent_and_labels_after_distinct_mass_ranking():
    truth_formulas = ["C6H12O6", "C7H14O6", "C8H16O6", "C9H18O6", "C10H20O6", "C11H22O6", "C12H24O6",
                      "C13H26O6"]
    masses = [_mass_of(formula) for formula in truth_formulas]
    proton, sodium = (parse_adduct(name) for name in ("[M+H]+", "[M+Na]+"))
    scan_rows = [(i, i, proton.name, "positive", proton.ion_mz(mass)) for i, mass in enumerate(masses, 1)]
    scan_rows[2] = (3, 3, "unknown", "positive", proton.ion_mz(masses[2]))
    for i, row in [(5, 5), (5, 15)]:
        scan = (i, row, proton.name, "positive", sodium.ion_mz(masses[i - 1]))
        if row == i:
            scan_rows[i - 1] = scan
        else:
            scan_rows.append(scan)
    scan_rows[6] = (7, 7, proton.name, "positive", proton.ion_mz(masses[6] * (1 + 18e-6)))
    scan_rows.extend([(8, 18, proton.name, "positive", proton.ion_mz(masses[7] + .1)),
                      (8, 28, proton.name, "positive", proton.ion_mz(masses[7] + .1))])
    scans = _annotations(scan_rows)
    median = (scans.group_by("qid").agg(query_mass=pl.col("neutral_mass").median())
              .drop_nulls("query_mass").sort("qid"))
    draws = [
        (7, masses[0], truth_formulas[0]), (9, masses[0], truth_formulas[0]),
        (11, masses[1], "C5H16N4O3"),
        (1, masses[3], "C5H16N4O4"), (2, masses[3], truth_formulas[3]),
        (12, masses[4], truth_formulas[4]),
        (1, masses[5], "C5H16N4O5"), (5, masses[5] * (1 + 3e-6), truth_formulas[5]),
        (6, masses[6], truth_formulas[6]),
        (8, masses[7], truth_formulas[7]),
    ]
    catalogue = (pl.DataFrame(draws, schema=["isomer_row", "neutral_mass", "formula"], orient="row")
                 .with_columns(smiles=pl.lit("C"), mkey=pl.lit("placeholder")).sort("neutral_mass"))
    current, _ = _mass_windows(median, catalogue)
    queries = (pl.DataFrame({"qid": list(range(1, 9)), "panel": ["clean_z"] * 8, "pool": ["z_np"] * 8})
               .join(median, on="qid", how="left").join(current, on="qid", how="left")
               .with_columns(formula_status=pl.when(pl.col("query_mass").is_null()).then(pl.lit("no_neutral_mass"))
                             .when(pl.col("formula").is_null()).then(pl.lit("no_clean_db_formula"))
                             .otherwise(pl.lit("mass_window"))).sort("qid"))
    truths = queries.select("panel", "qid", "pool").with_columns(formula=pl.Series(truth_formulas))
    windows = _rank_windows(median, catalogue)
    _verify_issuance(queries, scans, windows)
    assert windows.filter(qid=1)["isomer_row"].to_list() == [7]
    with pytest.raises(ValueError, match="changed 1"):
        _verify_issuance(queries.with_columns(
            pl.when(pl.col("qid") == 1).then(pl.lit("C")).otherwise("formula").alias("formula")
        ), scans, windows)

    per_query, labeled = _evaluate(queries, truths, scans, windows, catalogue.group_by("formula").len("catalogue_rows"))
    assert per_query["first_reason"].to_list() == [
        "right_formula", "formula_absent_from_guarded_index", "no_interpretable_neutral_mass", "mass_distance_tie",
        "median_outside_10ppm_multiple_alternate_scans_fit", "closer_competing_formula",
        "median_outside_10ppm_no_tested_scan_fits", "median_outside_10ppm_annotated_scan_fits",
    ]
    counts = _summary(per_query, labeled)["windows"][0]
    assert (counts["recall_10_k1"], counts["recall_10_k3"], counts["recall_20_k3"]) == (1, 3, 4)
