from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from casmi.chem import ELECTRON, ELEMENT_INDEX, ELEMENT_MASSES
from casmi.forward import kinetics
from casmi.forward.isotopes import ISOTOPES
from scripts.iso_rag.h1_edge_physics import (
    compare,
    edge_errors,
    matches,
    select_comparators,
    separated_protons,
    whole_batch,
    with_sentinel,
)


def test_truth_alias_and_rival_use_highest_kin2_same_formula_distinct_identity():
    rows = pl.DataFrame({
        "qid": [4] * 6,
        "ok": [True] * 5 + [False],
        "ik14": ["a", "b", "c", "d", "e", "f"],
        "row": [0, 1, 2, 3, 4, 5],
        "mkey": ["true", "true", "wrong1", "wrong2", "wrong3", "true"],
        "is_true": [True, True, False, False, False, True],
        "formula": ["C2H6O"] * 3 + ["C3H8"] + ["C2H6O"] * 2,
        "omni_total": [1., 2., 4., 8., 3., 9.],
    })
    selected = select_comparators(rows)
    assert selected.select("role", "ik14").rows() == [("kin2_rival", "c"), ("truth", "b")]


def fixture(adduct: str, positive: bool):
    chemistry = kinetics.adduct_tables((adduct,))
    formulas = np.zeros((2, len(ELEMENT_MASSES)), np.int64)
    formulas[:, [ELEMENT_INDEX[e] for e in ("C", "H", "O")]] = [[7, 8, 2], [14, 18, 6]]
    mass = formulas @ ELEMENT_MASSES
    fragment_cuts = np.array([2, 0], np.int16)
    drawings = SimpleNamespace(candidate=lambda row: (mass, formulas, fragment_cuts))
    charge = 1 if positive else -1
    carrier = (chemistry["carrier"] @ ELEMENT_MASSES).item()
    precursor = (mass[-1] + chemistry["delta"] @ ELEMENT_MASSES - charge * ELECTRON).item()
    ions = np.array([
        mass[0] + charge * ELEMENT_MASSES[ELEMENT_INDEX["H"]] - charge * ELECTRON,
        mass[0] + carrier - charge * ELECTRON,
        0.5,  # below the explicit item minimum
        precursor,
    ])
    spectra = SimpleNamespace(
        charge=np.array([charge]), precursor_mz=np.array([precursor]),
        carrier_mass=np.array([carrier]), carrier_h=chemistry["carrier"][:, ELEMENT_INDEX["H"]].astype(int),
        adduct_id=np.zeros(1, np.int64),
    )
    row = dict(qid=5, role="truth", row=0, spectrum=0, adduct=adduct, mz=np.sort(ions),
               kept=np.array([False, True, True, True]), intensity=np.array([1., 2., 3., 4.]))
    return chemistry, drawings, spectra, row


def test_ammonium_support_preserves_peak_positions_and_counts():
    chemistry, draws, spectra, row = fixture("[M+NH4]+", True)
    row["mz"] = np.r_[row["mz"], row["mz"][-1] + 4.0]
    row["kept"] = np.r_[row["kept"], True]
    row["intensity"] = np.r_[row["intensity"], 0.25]
    bx, _, _ = whole_batch([row], draws, spectra)
    original = kinetics.isotope_rows(
        bx, torch.from_numpy(chemistry["carrier"]), torch.from_numpy(chemistry["has_carrier"]),
        torch.as_tensor(ISOTOPES),
    )
    peaks, _, _ = matches(bx | with_sentinel(original, 1))
    measures, peak_table = compare([row], draws, spectra, chemistry, {0: len(peaks)})
    assert measures[0]["raw_peaks"] == 5
    assert measures[0]["kept_peaks"] == 4
    assert measures[0]["fragment_edge_kept_peaks"] == 2
    assert measures[0]["carrier_only_kept_peaks"] == 2
    assert measures[0]["proton_only_kept_peaks"] == 1
    assert measures[0]["loss_frame_rescue_kept_peaks"] == 0
    assert peak_table.select("raw_pos", "matched", "keep_native", "above_native_precursor_unmatched").rows() == [
        (0, False, False, False), (1, True, True, False), (2, True, True, False),
        (3, True, True, False), (4, False, True, True),
    ]
    assert peak_table["min_abs_error_ppm"].null_count() == 2


def test_tight_core_filters_native_residuals_using_observed_mz():
    residuals = edge_errors(
        np.array([100., 400., 800., 1000.]),
        np.array([0, 0, 1, 2]),
        np.array([-.0009, .002, .005, -.0039]),
    )
    np.testing.assert_array_equal(residuals["native_edge_count"], [2, 1, 1, 0])
    np.testing.assert_array_equal(residuals["tight_edge_count"], [1, 0, 1, 0])
    np.testing.assert_allclose(residuals["min_abs_error_ppm"], [9., 12.5, 4.875, np.nan])


def test_chloride_proton_centroid_is_separated_only_at_order_two():
    chemistry, draws, spectra, row = fixture("[M+Cl]-", False)
    bx, _, _ = whole_batch([row], draws, spectra)
    carrier = torch.from_numpy(chemistry["carrier"])
    has = torch.from_numpy(chemistry["has_carrier"])
    baseline_shift, nominal_cols = kinetics.sub_rows(bx, carrier, has, torch.as_tensor(ISOTOPES))
    separate = separated_protons(bx, carrier, has)
    assert len(separate["row_mass"]) == 2
    assert torch.all(nominal_cols[1] == -1)
    assert torch.all(nominal_cols[2] == 1)
    assert torch.all(separate["row_shift"] > baseline_shift[2])
    assert torch.all(separate["row_shift"] - baseline_shift[2] > kinetics.CENTROID_TOL)
