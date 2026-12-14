from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.core.chem import PROTON, formula_mass, parse_formula
from casmi.pipeline.crossfit import c1_gate, entropy

TEST_FORMULA = "C16H24N2O4"
TEST_PMZ = float(formula_mass(parse_formula(TEST_FORMULA))) + PROTON


def _write_ce_train(path: Path) -> None:
    pmz = TEST_PMZ
    pl.DataFrame(
        {
            "inchikey14": [
                "AAAAAAAAAAAAAA",
                "BBBBBBBBBBBBBB",
                "CCCCCCCCCCCCCC",
                "DDDDDDDDDDDDDD",
                "EEEEEEEEEEEEEE",
            ],
            "normalized_smiles": ["CCO", "CCC", "CCN", "CCF", "CCCl"],
            "molecular_formula": [TEST_FORMULA] * 5,
            "ionization_mode": ["positive"] * 5,
            "instrument_type": ["timsTOF", "timsTOF", "Orbitrap", "timsTOF", "timsTOF"],
            "adduct": ["[M+H]+"] * 5,
            "precursor_mz": [pmz] * 5,
            "collision_energy_ev": [[60.0], [60.0], [60.0], [20.0], [60.0]],
            "ms2_mzs": [
                [100.0, 150.0, 200.0, 250.0, pmz],
                [100.0, 150.0, 200.0, 225.0, 250.0, pmz],
                [100.0, 150.0, 200.0, 225.0, 250.0, pmz],
                [100.0, 150.0, 200.0, 225.0, 250.0, pmz],
                [pmz],
            ],
            "ms2_normalized_intensities": [
                [0.2, 0.5, 1.0, 0.3, 0.1],
                [0.2, 0.05, 1.0, 0.35, 0.3, 0.1],
                [0.2, 0.05, 1.0, 0.35, 0.3, 0.1],
                [0.2, 0.05, 1.0, 0.35, 0.3, 0.1],
                [1.0],
            ],
        }
    ).write_parquet(path)


def test_score_pairs_v4_parity_and_discrepancy() -> None:
    m1 = np.array([100.0, 150.0, 200.0, 250.0], dtype=np.float32)
    i1 = np.array([0.2, 0.5, 1.0, 0.3], dtype=np.float32)
    m2 = np.array([100.0, 150.0, 200.0, 225.0, 250.0], dtype=np.float32)
    i2 = np.array([0.2, 0.05, 1.0, 0.35, 0.3], dtype=np.float32)
    mz = np.concatenate([m1, m2])
    it = np.concatenate([i1, i2])
    off = np.array([0, len(m1), len(m1) + len(m2)], dtype=np.int64)
    pmz = np.array([TEST_PMZ, TEST_PMZ], dtype=np.float64)
    qs = np.array([0, 0], dtype=np.int64)
    rs = np.array([0, 1], dtype=np.int64)

    v3 = entropy.score_pairs_v3(qs, rs, mz, it, off, pmz, 0.01, 15.0)
    v4 = entropy.score_pairs_v4(qs, rs, mz, it, off, pmz, 0.01, 15.0)
    for a, b in zip(v3, v4[:8], strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    wlr, nu5 = v4[8], v4[9]
    assert float(wlr[0]) == pytest.approx(0.0, abs=1e-9)
    assert int(nu5[0]) == 0
    assert float(wlr[1]) > 0.3
    assert int(nu5[1]) >= 1


def test_same_ce_matching_and_gate_physics_llr(tmp_path: Path) -> None:
    tr = tmp_path / "train.parquet"
    _write_ce_train(tr)
    lib = c1_gate.LibraryIndex(tr)
    pmz = TEST_PMZ

    q_df = pl.DataFrame(
        {
            "molecule_id": ["q1"],
            "ionization_mode": ["positive"],
            "instrument_type": ["timsTOF"],
            "adduct": ["[M+H]+"],
            "precursor_mz": [pmz],
            "collision_energy_ev": [[60.0]],
            "ms2_mzs": [[100.0, 150.0, 200.0, 250.0, pmz]],
            "ms2_normalized_intensities": [[0.2, 0.5, 1.0, 0.3, 0.1]],
        }
    )
    hits = {h["ik14"]: h for h in c1_gate.search_library(q_df, lib, rank_mode="v2", hidden_electron_shift=False)["q1"]}

    assert hits["AAAAAAAAAAAAAA"]["same_ce_match"] == pytest.approx(1.0)
    assert hits["AAAAAAAAAAAAAA"]["same_ce_log_ratio"] == pytest.approx(0.0, abs=1e-6)
    assert hits["AAAAAAAAAAAAAA"]["same_ce_max_unm"] == pytest.approx(0.0, abs=1e-6)

    assert hits["BBBBBBBBBBBBBB"]["same_ce_match"] == pytest.approx(1.0)
    assert hits["BBBBBBBBBBBBBB"]["same_ce_log_ratio"] > 0.3
    assert hits["BBBBBBBBBBBBBB"]["same_ce_max_unm"] > 0.3
    assert hits["BBBBBBBBBBBBBB"]["same_ce_n_unm5"] >= 1.0

    assert hits["CCCCCCCCCCCCCC"]["same_ce_match"] == pytest.approx(0.0)
    assert hits["DDDDDDDDDDDDDD"]["same_ce_match"] == pytest.approx(0.0)
    assert hits["EEEEEEEEEEEEEE"]["same_ce_match"] == pytest.approx(0.0)

    q_ramped = q_df.with_columns(pl.lit([20.0, 40.0, 60.0]).alias("collision_energy_ev"))
    hits_r = {h["ik14"]: h for h in c1_gate.search_library(q_ramped, lib, rank_mode="v2", hidden_electron_shift=False)["q1"]}
    assert hits_r["AAAAAAAAAAAAAA"]["same_ce_match"] == pytest.approx(0.0)

    base_gate = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES_V5,
        mean=(0.5,) * len(c1_gate.FEATURE_NAMES_V5),
        spread=(0.2,) * len(c1_gate.FEATURE_NAMES_V5),
        weight=(0.1,) * len(c1_gate.FEATURE_NAMES_V5),
        bias=1.0,
        schema_version=c1_gate.C1_GATE_SCHEMA_V5,
        rank_aware=True,
    )
    phys_gate = c1_gate.C1Gate.from_dict(
        {
            **base_gate.to_dict(),
            "same_ce_mean": [0.95, 0.94, 0.04, 0.15, 0.4],
            "same_ce_spread": [0.05, 0.06, 0.08, 0.20, 0.6],
            "same_ce_weight": [0.5, 1.0, -0.5, -0.6, -0.3],
            "same_ce_bias": 0.0,
            "same_ce_scale": 1.0,
        }
    )
    assert phys_gate.uses_same_ce_physics
    rt = c1_gate.C1Gate.from_dict(phys_gate.to_dict())
    assert rt.same_ce_weight == phys_gate.same_ce_weight
    assert rt.same_ce_scale == pytest.approx(1.0)

    assert phys_gate.predict_prob(hits["CCCCCCCCCCCCCC"]) == pytest.approx(base_gate.predict_prob(hits["CCCCCCCCCCCCCC"]))
    assert phys_gate.predict_prob(hits["BBBBBBBBBBBBBB"]) < base_gate.predict_prob(hits["BBBBBBBBBBBBBB"])
    assert phys_gate.predict_prob(hits["AAAAAAAAAAAAAA"]) > phys_gate.predict_prob(hits["BBBBBBBBBBBBBB"])


def test_paired_max_unm_not_erased_by_trivial_scan(tmp_path: Path) -> None:
    pmz = TEST_PMZ
    tr = tmp_path / "train_paired.parquet"
    pl.DataFrame(
        {
            "inchikey14": ["BBBBBBBBBBBBBB", "BBBBBBBBBBBBBB"],
            "normalized_smiles": ["CCC", "CCC"],
            "molecular_formula": [TEST_FORMULA, TEST_FORMULA],
            "ionization_mode": ["positive", "positive"],
            "instrument_type": ["timsTOF", "timsTOF"],
            "adduct": ["[M+H]+", "[M+H]+"],
            "precursor_mz": [pmz, pmz],
            "collision_energy_ev": [[60.0], [20.0]],
            "ms2_mzs": [
                [100.0, 150.0, 200.0, 225.0, 250.0, pmz],
                [pmz],
            ],
            "ms2_normalized_intensities": [
                [0.2, 0.05, 1.0, 0.45, 0.3, 0.1],
                [1.0],
            ],
        }
    ).write_parquet(tr)
    lib = c1_gate.LibraryIndex(tr)
    q_df = pl.DataFrame(
        {
            "molecule_id": ["q1", "q1"],
            "ionization_mode": ["positive", "positive"],
            "instrument_type": ["timsTOF", "timsTOF"],
            "adduct": ["[M+H]+", "[M+H]+"],
            "precursor_mz": [pmz, pmz],
            "collision_energy_ev": [[20.0], [60.0]],
            "ms2_mzs": [[pmz], [100.0, 150.0, 200.0, 250.0, pmz]],
            "ms2_normalized_intensities": [[1.0], [0.2, 0.5, 1.0, 0.3, 0.1]],
        }
    )
    hit = c1_gate.search_library(q_df, lib, rank_mode="v2", hidden_electron_shift=False)["q1"][0]
    assert hit["same_ce_match"] == pytest.approx(1.0)
    assert hit["same_ce_max_unm"] > 0.35


def test_parse_ce_spec_and_nan_safety() -> None:
    assert c1_gate._parse_ce_spec([60.0]) == (60.0, 0.0, 1)
    assert c1_gate._parse_ce_spec([20.0, "N/A", None, 60.0]) == (40.0, 40.0, 2)
    assert c1_gate._parse_ce_spec("40 eV") == (40.0, 0.0, 1)
    assert c1_gate._parse_ce_spec("20-40-60 eV") == (40.0, 40.0, 2)
    assert c1_gate._parse_ce_spec("10;60 eV") == (35.0, 50.0, 2)
    assert c1_gate._parse_ce_spec("30;40 eV") == (35.0, 10.0, 2)
    for bad in ("-10", "Orbitrap 2", "NCE 30%", "30%", "normalized 30", "N/A", "", None, True, [-5.0]):
        m, sp, k = c1_gate._parse_ce_spec(bad)
        assert k == 0 and np.isnan(m) and np.isnan(sp)
    vec = c1_gate.same_ce_feature_vector(
        {
            "same_ce_cos": 0.9,
            "same_ce_logcos": 0.88,
            "same_ce_max_unm": 0.05,
            "same_ce_log_ratio": 0.2,
            "same_ce_n_unm5": float("nan"),
        }
    )
    assert np.isnan(vec[4])


def test_same_ce_support_guards_domain_noisy_scan_and_min_cos(tmp_path: Path) -> None:
    pmz = TEST_PMZ
    tr = tmp_path / "train_guard.parquet"
    pl.DataFrame(
        {
            "inchikey14": ["ORBIT000000000", "GOOD0000000000", "GOOD0000000000", "RAMP0000000000"],
            "normalized_smiles": ["CCO", "CCC", "CCC", "CCN"],
            "molecular_formula": [TEST_FORMULA] * 4,
            "ionization_mode": ["positive"] * 4,
            "instrument_type": ["Orbitrap", "timsTOF", "timsTOF", "timsTOF"],
            "adduct": ["[M+H]+"] * 4,
            "precursor_mz": [pmz] * 4,
            "collision_energy_ev": [[60.0], [60.0], [20.0], [10.0, 60.0]],
            "ms2_mzs": [
                [100.0, 150.0, 200.0, 250.0, pmz],
                [100.0, 150.0, 200.0, 250.0, pmz],
                [110.0, 160.0, 210.0, 260.0, pmz],
                [100.0, 150.0, 200.0, 250.0, pmz],
            ],
            "ms2_normalized_intensities": [
                [0.2, 0.5, 1.0, 0.3, 0.1],
                [0.2, 0.5, 1.0, 0.3, 0.1],
                [0.2, 0.5, 1.0, 0.3, 0.1],
                [0.2, 0.5, 1.0, 0.3, 0.1],
            ],
        }
    ).write_parquet(tr)
    lib = c1_gate.LibraryIndex(tr)
    q_orb = pl.DataFrame(
        {
            "molecule_id": ["qo"],
            "ionization_mode": ["positive"],
            "instrument_type": ["Orbitrap"],
            "adduct": ["[M+H]+"],
            "precursor_mz": [pmz],
            "collision_energy_ev": [[60.0]],
            "ms2_mzs": [[100.0, 150.0, 200.0, 250.0, pmz]],
            "ms2_normalized_intensities": [[0.2, 0.5, 1.0, 0.3, 0.1]],
        }
    )
    hits_o = {h["ik14"]: h for h in c1_gate.search_library(q_orb, lib, rank_mode="v2", hidden_electron_shift=False)["qo"]}
    assert hits_o["ORBIT000000000"]["same_ce_match"] == pytest.approx(0.0)

    q_mix = pl.DataFrame(
        {
            "molecule_id": ["qm", "qm"],
            "ionization_mode": ["positive", "positive"],
            "instrument_type": ["timsTOF", "timsTOF"],
            "adduct": ["[M+H]+", "[M+H]+"],
            "precursor_mz": [pmz, pmz],
            "collision_energy_ev": [[60.0], [20.0]],
            "ms2_mzs": [[100.0, 150.0, 200.0, 250.0, pmz], [100.0, 150.0, 200.0, 250.0, pmz]],
            "ms2_normalized_intensities": [[0.2, 0.5, 1.0, 0.3, 0.1], [0.2, 0.5, 1.0, 0.3, 0.1]],
        }
    )
    hits_m = {h["ik14"]: h for h in c1_gate.search_library(q_mix, lib, rank_mode="v2", hidden_electron_shift=False)["qm"]}
    assert hits_m["GOOD0000000000"]["same_ce_match"] == pytest.approx(1.0)
    assert hits_m["GOOD0000000000"]["same_ce_cos"] > 0.99

    q_ramp = pl.DataFrame(
        {
            "molecule_id": ["qr"],
            "ionization_mode": ["positive"],
            "instrument_type": ["timsTOF"],
            "adduct": ["[M+H]+"],
            "precursor_mz": [pmz],
            "collision_energy_ev": [[30.0, 40.0]],
            "ms2_mzs": [[100.0, 150.0, 200.0, 250.0, pmz]],
            "ms2_normalized_intensities": [[0.2, 0.5, 1.0, 0.3, 0.1]],
        }
    )
    hits_r = {h["ik14"]: h for h in c1_gate.search_library(q_ramp, lib, rank_mode="v2", hidden_electron_shift=False)["qr"]}
    assert hits_r["RAMP0000000000"]["same_ce_match"] == pytest.approx(0.0)

    base_gate = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES_V5,
        mean=(0.5,) * len(c1_gate.FEATURE_NAMES_V5),
        spread=(0.2,) * len(c1_gate.FEATURE_NAMES_V5),
        weight=(0.1,) * len(c1_gate.FEATURE_NAMES_V5),
        bias=1.0,
        schema_version=c1_gate.C1_GATE_SCHEMA_V5,
        rank_aware=True,
    )
    phys_gate = c1_gate.C1Gate.from_dict(
        {
            **base_gate.to_dict(),
            "same_ce_mean": [0.95, 0.94, 0.04, 0.15, 0.4],
            "same_ce_spread": [0.05, 0.06, 0.08, 0.20, 0.6],
            "same_ce_weight": [0.5, 1.0, -0.5, -0.6, -0.3],
            "same_ce_bias": 0.0,
            "same_ce_scale": 1.0,
            "same_ce_min_cos": 0.80,
        }
    )
    low_hit = dict(hits_m["GOOD0000000000"])
    low_hit["same_ce_best_f"] = 0.65
    low_hit["same_ce_cos"] = 0.65
    assert phys_gate.predict_prob(low_hit) == pytest.approx(base_gate.predict_prob(low_hit))


def test_fit_same_ce_physics_llr_monotonic_and_leak_free(tmp_path: Path) -> None:
    pmz = TEST_PMZ
    rows = []
    for k_idx in range(6):
        ik = f"KEY{k_idx:011d}"
        base_mzs = [100.0 + k_idx * 3.0, 150.0, 200.0, 250.0, pmz]
        base_its = [0.25, 0.50, 1.0, 0.30, 0.10]
        rows.append((ik, TEST_FORMULA, "timsTOF", "[M+H]+", pmz, [60.0], base_mzs, base_its))
        rep_its = [0.24, 0.52, 1.0, 0.29, 0.10]
        rows.append((ik, TEST_FORMULA, "timsTOF", "[M+H]+", pmz, [60.0], base_mzs, rep_its))
    rows.append(("HELD0000000000", TEST_FORMULA, "timsTOF", "[M+H]+", pmz, [60.0], [100.0, 150.0, 200.0, 250.0, pmz], [0.2, 0.5, 1.0, 0.3, 0.1]))
    rows.append(("HELD0000000000", TEST_FORMULA, "timsTOF", "[M+H]+", pmz, [60.0], [100.0, 150.0, 200.0, 250.0, pmz], [0.2, 0.5, 1.0, 0.3, 0.1]))
    tr = tmp_path / "train_fit.parquet"
    pl.DataFrame(
        rows,
        schema=[
            "inchikey14",
            "molecular_formula",
            "instrument_type",
            "adduct",
            "precursor_mz",
            "collision_energy_ev",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ],
        orient="row",
    ).write_parquet(tr)

    mean, spread, w, bias, diag = c1_gate.fit_same_ce_physics_llr(
        tr,
        excluded_keys={"HELD0000000000"},
        min_cos=0.50,
    )
    assert len(mean) == len(c1_gate.SAME_CE_FEATURE_NAMES)
    assert len(spread) == len(c1_gate.SAME_CE_FEATURE_NAMES)
    assert w[0] >= 0.0 and w[1] >= 0.0
    assert w[2] <= 0.0 and w[3] <= 0.0 and w[4] <= 0.0
    assert diag["n_pos"] == 6
    assert diag["tp_llr_med"] > diag["fp_llr_med"]
