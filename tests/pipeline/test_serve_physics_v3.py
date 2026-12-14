from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from casmi.core.chem import (
    CANONICAL_ADDUCTS,
    ELECTRON,
    PROTON,
    metric_key,
    normalize_adduct_alias,
    parse_adduct,
)
from casmi.models.inverse.bag.model import BagConfig, BagModel
from casmi.models.isophys.config import DEFAULT_ADDUCTS
from casmi.models.isophys.data import extract_bag_from_raw_scans
from casmi.pipeline.crossfit import analog_engine, c1_gate, catalogue
from casmi.pipeline.crossfit.inference import (
    InferenceAssets,
    _extract_raw_scans_clean,
    _pack_bag_scans,
    _pack_crossfit_scans,
    predict_dataframe,
    resolve_electron_shift,
    resolve_electron_shift_mask,
)
from casmi.pipeline.crossfit.pipeline_cfg import PipelineConfig
from casmi.pipeline.crossfit.serve import _load_smiles_lookup
from tests.pipeline.test_unified_ensemble import (
    _build_full_bag_static,
    _make_tiny_isophys_model,
)


def _load_fit_c1_gate_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts/crossfit/fit_c1_gate.py"
    spec = importlib.util.spec_from_file_location("fit_c1_gate_v3_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_normalize_adduct_alias_canonicalizes_22_vocab_synonyms_and_preserves_others(tmp_path: Path) -> None:
    assert CANONICAL_ADDUCTS == DEFAULT_ADDUCTS
    assert len(CANONICAL_ADDUCTS) == 22
    for canon in CANONICAL_ADDUCTS:
        assert normalize_adduct_alias(canon) == canon

    expected_map = {
        "[M+HCOO]-": "[M+CH2O2-H]-",
        "[M+CHO2]-": "[M+CH2O2-H]-",
        "[M+HCOOH-H]-": "[M+CH2O2-H]-",
        "[M+FA-H]-": "[M+CH2O2-H]-",
        "[M+H-H2O]+": "[M-H2O+H]+",
        "[M-HO]+": "[M-H2O+H]+",
        "[M+CH3COO]-": "[M+C2H4O2-H]-",
        "[M+C2H3O2]-": "[M+C2H4O2-H]-",
        "[M+CH3COOH-H]-": "[M+C2H4O2-H]-",
        "[M+HAc-H]-": "[M+C2H4O2-H]-",
        "[M+H4N]+": "[M+NH4]+",
        "[M+NH3+H]+": "[M+NH4]+",
        "[M+C2H3N+H]+": "[M+C2H4N]+",
        "[M+ACN+H]+": "[M+C2H4N]+",
        "[M+MeCN+H]+": "[M+C2H4N]+",
        "M+ACN+H": "[M+C2H4N]+",
        "M+MeCN+H": "[M+C2H4N]+",
        "[M+CH4O+H]+": "[M+CH5O]+",
        "[M+MeOH+H]+": "[M+CH5O]+",
        "M+MeOH+H": "[M+CH5O]+",
        "[M-3H2O+H]+": "[M-H5O3]+",
        "[M+H-NH3]+": "[M-H2N]+",
        "[M-H+2Na]+": "[M+2Na-H]+",
        "M+H-H2O+": "[M-H2O+H]+",
        "M+HCOO-": "[M+CH2O2-H]-",
    }
    for raw, want in expected_map.items():
        got = normalize_adduct_alias(raw)
        assert got == want, (raw, got, want)
        assert normalize_adduct_alias(got) == want

    for preserved in ("[2M+Na]+", "[M+2H]2+", "[M+2CH2O2-H]-", "[M+2C2H3N+H]+", "foo", "M+NH42+"):
        assert normalize_adduct_alias(preserved) == preserved

    adducts_list = list(DEFAULT_ADDUCTS)
    adduct_vocab = {name: i for i, name in enumerate(adducts_list)}
    m0 = 200.1
    df_syn = pl.DataFrame(
        [
            {
                "molecule_id": "M0",
                "precursor_mz": parse_adduct("[M+CH2O2-H]-").ion_mz(m0),
                "adduct": "[M+HCOO]-",
                "ionization_mode": "negative",
                "ms2_mzs": [80.0, 120.0],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
            {
                "molecule_id": "M1",
                "precursor_mz": parse_adduct("[M-H2O+H]+").ion_mz(m0),
                "adduct": "[M+H-H2O]+",
                "ionization_mode": "positive",
                "ms2_mzs": [80.0, 120.0],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
            {
                "molecule_id": "M2",
                "precursor_mz": parse_adduct("[M+C2H4N]+").ion_mz(m0),
                "adduct": "[M+C2H3N+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [80.0, 120.0],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
            {
                "molecule_id": "M3",
                "precursor_mz": m0 + PROTON,
                "adduct": "weird_unparseable",
                "ionization_mode": "positive",
                "ms2_mzs": [80.0, 120.0],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
            {
                "molecule_id": "M4",
                "precursor_mz": m0 - PROTON,
                "adduct": "weird_unparseable",
                "ionization_mode": "negative",
                "ms2_mzs": [80.0, 120.0],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
        ]
    )

    sp_bag, neut_bag = _pack_bag_scans(df_syn, adducts_list, max_peaks=64, above_precursor_da=2.5, shift_pos=False)
    assert int(sp_bag.adduct[0]) == adduct_vocab["[M+CH2O2-H]-"]
    assert int(sp_bag.adduct[1]) == adduct_vocab["[M-H2O+H]+"]
    assert int(sp_bag.adduct[2]) == adduct_vocab["[M+C2H4N]+"]
    assert neut_bag[0] == pytest.approx(m0, abs=1e-6)
    assert neut_bag[1] == pytest.approx(m0, abs=1e-6)
    assert neut_bag[2] == pytest.approx(m0, abs=1e-6)
    assert neut_bag[3] == pytest.approx(m0, abs=1e-6)
    assert neut_bag[4] == pytest.approx(m0, abs=1e-6)

    packed_cf, neut_cf = _pack_crossfit_scans(df_syn, adduct_vocab, max_peaks=64, above_precursor_da=2.5, shift_pos=False)
    assert int(packed_cf["adduct"][0]) == adduct_vocab["[M+CH2O2-H]-"]
    assert int(packed_cf["adduct"][1]) == adduct_vocab["[M-H2O+H]+"]
    assert int(packed_cf["adduct"][2]) == adduct_vocab["[M+C2H4N]+"]
    assert neut_cf[3] == pytest.approx(m0, abs=1e-6)
    assert neut_cf[4] == pytest.approx(m0, abs=1e-6)

    raw_bags = _extract_raw_scans_clean(
        df_syn,
        [[0], [1], [2]],
        [0, 1, 2],
        max_scans=4,
        max_peaks=64,
        above_precursor_da=2.5,
        shift_pos=False,
    )
    for idx_b, want_ad in enumerate(("[M+CH2O2-H]-", "[M-H2O+H]+", "[M+C2H4N]+")):
        sd = extract_bag_from_raw_scans(raw_bags[idx_b], DEFAULT_ADDUCTS, max_peaks=64)
        assert int(sd["adduct_id"][0]) == DEFAULT_ADDUCTS.index(want_ad)

    m_fa = c1_gate.formula_mass("C10H14N2")
    pmz_fa = parse_adduct("[M+CH2O2-H]-").ion_mz(m_fa)
    train_p = tmp_path / "train_analog_alias.parquet"
    pl.DataFrame(
        {
            "inchikey14": ["SNICXCGAKADSCV"],
            "normalized_smiles": ["CN1CCC[C@H]1c2cccnc2"],
            "adduct": ["[M+FA-H]-"],
            "ionization_mode": ["NEGATIVE"],
            "instrument_type": ["Orbitrap"],
            "precursor_mz": [pmz_fa],
            "collision_energy_ev": [[20.0]],
            "ms2_mzs": [[79.05, 105.05, 130.07]],
            "ms2_normalized_intensities": [[0.4, 0.8, 1.0]],
        }
    ).write_parquet(train_p)
    an_idx = analog_engine.AnalogIndex(train_p, max_reps=2, device="cpu", use_own_map=False)
    assert len(an_idx.by_pol[-1].nm) == 1
    assert float(an_idx.by_pol[-1].nm[0]) == pytest.approx(m_fa, abs=1e-5)
    q_an = pl.DataFrame(
        {
            "molecule_id": ["QFA"],
            "adduct": ["[M+HCOO]-"],
            "ionization_mode": ["negative"],
            "precursor_mz": [pmz_fa],
            "ms2_mzs": [[79.05, 105.05, 130.07]],
            "ms2_normalized_intensities": [[0.4, 0.8, 1.0]],
        }
    )
    hits_an = an_idx.search_batch(q_an, np.zeros(0, dtype=np.int64), hidden_electron_shift=False)
    assert len(hits_an) == 1
    assert hits_an[0]["same_adduct"] == 1
    assert abs(hits_an[0]["delta_mass"]) < 1e-4


def _build_mixed_instrument_lib_and_queries(tmp_path: Path):
    mols = [
        ("C6H12O", "CCCCCC=O", [41.04, 55.05, 71.05, 83.09]),
        ("C7H14O", "CCCCCCC=O", [43.05, 57.07, 71.09, 97.10]),
        ("C8H16O", "CCCCCCCC=O", [41.04, 57.07, 83.09, 111.12]),
        ("C9H18O", "CCCCCCCCC=O", [43.05, 69.07, 95.09, 125.13]),
        ("C10H20O", "CCCCCCCCCC=O", [41.04, 69.07, 97.10, 139.15]),
        ("C11H22O", "CCCCCCCCCCC=O", [55.05, 83.09, 111.12, 153.16]),
        ("C6H14N2", "CN1CCN(C)CC1", [42.03, 56.05, 70.07, 98.10]),
        ("C7H16N2", "CCN1CCN(C)CC1", [44.05, 58.07, 84.08, 112.11]),
        ("C8H18N2", "CCN1CCN(CC)CC1", [44.05, 72.08, 98.10, 126.13]),
        ("C9H20N2", "CCCN1CCN(CC)CC1", [58.07, 86.10, 112.11, 140.14]),
        ("C10H22N2", "CCCN1CCN(CCC)CC1", [58.07, 100.11, 126.13, 154.16]),
        ("C11H24N2", "CCCCN1CCN(CCC)CC1", [72.08, 100.11, 140.14, 168.17]),
        ("C8H10O2", "COc1ccccc1O", [65.04, 81.03, 109.03, 124.05]),
        ("C9H12O2", "CCOc1ccccc1O", [65.04, 95.05, 110.04, 138.07]),
    ]
    lib_rows = []
    masses = []
    keys = []
    for form, smi, mzs in mols:
        m0 = c1_gate.formula_mass(form)
        mk = str(metric_key(smi))
        masses.append(m0)
        keys.append(mk)
        lib_rows.append(
            {
                "inchikey14": mk,
                "normalized_smiles": smi,
                "molecular_formula": form,
                "precursor_mz": m0 + PROTON,
                "ionization_mode": "POSITIVE",
                "instrument_type": "Orbitrap",
                "adduct": "[M+H]+",
                "collision_energy_ev": [20.0],
                "ms2_mzs": mzs,
                "ms2_normalized_intensities": [0.3, 0.5, 0.8, 1.0],
            }
        )
    train_p = tmp_path / "train_mixed.parquet"
    pl.DataFrame(lib_rows).write_parquet(train_p)

    q_rows = []
    for i in range(6):
        m0 = masses[i]
        mzs = mols[i][2]
        q_rows.append(
            {
                "molecule_id": f"TIMS_{i}",
                "precursor_mz": m0 + PROTON + ELECTRON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "timsTOF",
                "ms2_mzs": [x + ELECTRON for x in mzs],
                "ms2_normalized_intensities": [0.3, 0.5, 0.8, 1.0],
            }
        )
    for i in range(6, 12):
        m0 = masses[i]
        mzs = mols[i][2]
        q_rows.append(
            {
                "molecule_id": f"ORBI_{i}",
                "precursor_mz": m0 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "Orbitrap",
                "ms2_mzs": mzs,
                "ms2_normalized_intensities": [0.3, 0.5, 0.8, 1.0],
            }
        )
    for i in range(12, 14):
        m0 = masses[i]
        mzs = mols[i][2]
        q_rows.append(
            {
                "molecule_id": f"QTOF_{i}",
                "precursor_mz": m0 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "QTOF",
                "ms2_mzs": mzs,
                "ms2_normalized_intensities": [0.3, 0.5, 0.8, 1.0],
            }
        )
    df_mixed = pl.DataFrame(q_rows)
    return train_p, df_mixed, mols, masses, keys


@pytest.mark.filterwarnings(r"ignore:index_reduce\(\) is in beta:UserWarning")
def test_resolve_electron_shift_mask_mixed_instruments_and_end_to_end_threading(tmp_path: Path) -> None:
    train_p, df_mixed, mols, masses, keys = _build_mixed_instrument_lib_and_queries(tmp_path)
    lib = c1_gate.LibraryIndex(train_p)

    m_true, bi_true = resolve_electron_shift_mask(True, df_mixed, lib)
    assert m_true.all() and bi_true == {"orbitrap": True, "qtof": True, "timstof": True}
    m_on, _ = resolve_electron_shift_mask("on", df_mixed, lib)
    assert m_on.all()
    m_off, bi_off = resolve_electron_shift_mask("off", df_mixed, lib)
    assert (~m_off).all() and bi_off == {"orbitrap": False, "qtof": False, "timstof": False}
    m_false, _ = resolve_electron_shift_mask(False, df_mixed, lib)
    assert (~m_false).all()
    with pytest.raises(ValueError, match="hidden_electron_shift"):
        resolve_electron_shift_mask("bogus", df_mixed, lib)

    mask, by_inst = resolve_electron_shift_mask("auto", df_mixed, lib)
    mask_upper, by_inst_upper = resolve_electron_shift_mask(" AUTO ", df_mixed, lib)
    assert np.array_equal(mask, mask_upper) and by_inst == by_inst_upper
    assert by_inst["timstof"] is True
    assert by_inst["orbitrap"] is False
    assert by_inst["qtof"] is False
    assert mask.shape == (df_mixed.height,)
    assert mask[:6].all()
    assert (~mask[6:12]).all()
    assert (~mask[12:14]).all()

    global_b = resolve_electron_shift("auto", df_mixed, lib)
    assert isinstance(global_b, bool)
    assert global_b is False

    hits_auto = c1_gate.search_library(df_mixed, lib, hidden_electron_shift="auto", rank_mode="v2")
    hits_auto_upper = c1_gate.search_library(df_mixed, lib, hidden_electron_shift=" AUTO ", rank_mode="v2")
    hits_mask = c1_gate.search_library(df_mixed, lib, hidden_electron_shift=mask, rank_mode="v2")
    for idx_m, mid in enumerate([f"TIMS_{i}" for i in range(6)] + [f"ORBI_{i}" for i in range(6, 12)]):
        for hmap in (hits_auto, hits_auto_upper, hits_mask):
            assert mid in hmap and hmap[mid][0]["key"] == keys[idx_m]
            assert hmap[mid][0]["pmz_err_ppm"] < 1.0

    adduct_names = list(DEFAULT_ADDUCTS)
    adduct_vocab = {name: i for i, name in enumerate(adduct_names)}
    sp_bag, neut_bag = _pack_bag_scans(df_mixed, adduct_names, max_peaks=64, above_precursor_da=2.5, shift_pos=mask)
    packed_cf, neut_cf = _pack_crossfit_scans(df_mixed, adduct_vocab, max_peaks=64, above_precursor_da=2.5, shift_pos=mask)
    raw_bags = _extract_raw_scans_clean(
        df_mixed,
        [[i] for i in range(df_mixed.height)],
        list(range(df_mixed.height)),
        max_scans=4,
        max_peaks=64,
        above_precursor_da=2.5,
        shift_pos=mask,
    )
    for i in range(12):
        assert neut_bag[i] == pytest.approx(masses[i], abs=1e-6)
        assert neut_cf[i] == pytest.approx(masses[i], abs=1e-6)
        assert sp_bag.precursor[i] == pytest.approx(masses[i] + PROTON, abs=1e-6)
        assert raw_bags[i][0]["precursor_mz"] == pytest.approx(masses[i] + PROTON, abs=1e-6)
        assert raw_bags[i][0]["mz"][0] == pytest.approx(mols[i][2][0], abs=1e-5)

    an_idx = analog_engine.AnalogIndex(train_p, max_reps=2, device="cpu", use_own_map=False)
    an_hits = an_idx.search_batch(df_mixed, np.zeros(0, dtype=np.int64), hidden_electron_shift=mask)
    by_mid_an: dict[str, list[dict]] = {}
    for row in an_hits:
        by_mid_an.setdefault(row["molecule_id"], []).append(row)
    for idx_m, mid in enumerate([f"TIMS_{i}" for i in range(6)] + [f"ORBI_{i}" for i in range(6, 12)]):
        top_an = [r for r in by_mid_an[mid] if r["ref_key"] == keys[idx_m]][0]
        assert abs(top_an["delta_mass"]) < 1e-4

    smis_all = [m[1] for m in mols]
    static_root = tmp_path / "static"
    store_d, cat_d = _build_full_bag_static(static_root, smis_all)
    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_d, cat)

    torch.manual_seed(0)
    bag_cfg = BagConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        ffn_mult=2,
        d_embed=16,
        dropout=0.0,
        use_ret=False,
        n_fourier=8,
        n_adducts=len(adduct_names),
        mol_hidden=32,
        graph_d=32,
        graph_layers=1,
        graph_heads=2,
        cross_layers=1,
        cross_heads=2,
        cross_tokens=16,
        fragment_cuts=0,
        bits=False,
        formula=True,
    )
    bag_model = BagModel(bag_cfg).eval()
    bag_serve = importlib.import_module("casmi.models.inverse.bag.serve")
    bag_mols = bag_serve.ShardMolecules(cat, store_d / "db_row.npy", static_root / "inverse_shards")
    try:
        iso_model, _ = _make_tiny_isophys_model(0)
        n_f = len(c1_gate.FEATURE_NAMES_V3)
        gate_v3 = c1_gate.C1Gate(
            feature_names=c1_gate.FEATURE_NAMES_V3,
            mean=(0.0,) * n_f,
            spread=(1.0,) * n_f,
            weight=(5.0,) + (0.0,) * (n_f - 1),
            bias=-2.0,
            schema_version=c1_gate.C1_GATE_SCHEMA_V3,
            rank_aware=True,
        )
        assets = InferenceAssets(
            device=torch.device("cpu"),
            stage1_kind="bag",
            cat=cat,
            store_smi=store_smi,
            ext_smi=ext_smi,
            bag_model=bag_model,
            bag_models=(bag_model,),
            bag_adduct_names=adduct_names,
            bag_mols=bag_mols,
            isophys_model=iso_model,
            c1_gate_model=gate_v3,
            c1_lib=lib,
            analog_index=an_idx,
        )
        cfg = PipelineConfig(
            stage1_kind="bag",
            use_isophys=True,
            use_c1_gate=True,
            use_analog=True,
            hidden_electron_shift="auto",
            max_peaks=64,
            topk=8,
            iso_topk=4,
        )
        res = predict_dataframe(df_mixed, assets, cfg, strict=True, return_intermediates=True)
        assert res.report["resolved_electron_shift"] is True
        assert res.report["electron_shift_by_instrument"] == {"orbitrap": False, "qtof": False, "timstof": True}
        assert res.report["electron_shift_support_by_instrument"] == {"orbitrap": 6, "qtof": 2, "timstof": 6}
        assert res.intermediates is not None
        for idx_m, mid in enumerate([f"TIMS_{i}" for i in range(6)] + [f"ORBI_{i}" for i in range(6, 12)]):
            c1_h = res.intermediates[mid]["c1_hits"]
            assert c1_h and c1_h[0]["key"] == keys[idx_m]
            assert c1_h[0]["pmz_err_ppm"] < 1.0
            assert res.ranked_keys[mid][0] == keys[idx_m]
    finally:
        bag_mols.close()


def test_high_mass_c1_search_window_and_ppm_jitter_augmentation(tmp_path: Path) -> None:
    assert c1_gate.search_window_da(300.0) == pytest.approx(c1_gate.WINDOW_DA)
    assert c1_gate.search_window_da(600.0) == pytest.approx(c1_gate.WINDOW_DA)
    assert c1_gate.search_window_da(1000.0) == pytest.approx(c1_gate.WINDOW_PPM * 1e-6 * 1000.0)

    m_hi = c1_gate.formula_mass("C60H100O12")
    assert m_hi > 1000.0
    m_lo = c1_gate.formula_mass("C18H36O3")
    assert m_lo < 400.0

    train_p = tmp_path / "train_hi_mass.parquet"
    pl.DataFrame(
        {
            "inchikey14": ["HIMASSKEY00001", "LOMASSKEY00001"],
            "normalized_smiles": ["CCCCCCCCCCCCCCCCCCCC", "CCCCCCCCCCCCCCCCCC"],
            "molecular_formula": ["C60H100O12", "C18H36O3"],
            "precursor_mz": [m_hi + PROTON, m_lo + PROTON],
            "ionization_mode": ["POSITIVE", "POSITIVE"],
            "adduct": ["[M+H]+", "[M+H]+"],
            "ms2_mzs": [[200.1, 400.2, 600.3, 800.4], [85.1, 145.1, 215.2]],
            "ms2_normalized_intensities": [[0.3, 0.5, 0.8, 1.0], [0.4, 0.7, 1.0]],
        }
    ).write_parquet(train_p)
    lib = c1_gate.LibraryIndex(train_p)

    drift_in = 20e-6 * m_hi
    assert drift_in > c1_gate.WINDOW_DA
    drift_out = 28e-6 * m_hi
    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "HI_IN",
                "precursor_mz": m_hi + PROTON + drift_in,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [200.1, 400.2, 600.3, 800.4],
                "ms2_normalized_intensities": [0.3, 0.5, 0.8, 1.0],
            },
            {
                "molecule_id": "HI_OUT",
                "precursor_mz": m_hi + PROTON + drift_out,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [200.1, 400.2, 600.3, 800.4],
                "ms2_normalized_intensities": [0.3, 0.5, 0.8, 1.0],
            },
            {
                "molecule_id": "LO_IN",
                "precursor_mz": m_lo + PROTON + 0.012,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [85.1, 145.1, 215.2],
                "ms2_normalized_intensities": [0.4, 0.7, 1.0],
            },
            {
                "molecule_id": "LO_OUT",
                "precursor_mz": m_lo + PROTON + 0.018,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [85.1, 145.1, 215.2],
                "ms2_normalized_intensities": [0.4, 0.7, 1.0],
            },
        ]
    )
    hits = c1_gate.search_library(q_df, lib, hidden_electron_shift=False, rank_mode="v2")
    assert "HI_IN" in hits and hits["HI_IN"][0]["ik14"] == "HIMASSKEY00001"
    assert hits["HI_IN"][0]["pmz_err_ppm"] == pytest.approx(20.0, abs=0.5)
    assert "HI_OUT" not in hits
    assert "LO_IN" in hits and hits["LO_IN"][0]["ik14"] == "LOMASSKEY00001"
    assert "LO_OUT" not in hits

    mod = _load_fit_c1_gate_module()
    rng = np.random.default_rng(17)
    ann_rows = []
    cls_rows = []
    all_rows = []
    for i in range(120):
        mid = f"M{i:03d}"
        fold_i = 0 if i < 20 else (1 + (i % 3))
        is_c1 = (i % 2) == 0
        tr_k = f"KEY_{i:04d}"
        ann_rows.append(
            {
                "bag": i,
                "molecule_id": mid,
                "class": 1 if is_c1 else 2,
                "kind": "np",
                "absent": False,
                "tims": True,
                "fold": fold_i,
                "buffer": 0,
                "cluster": i % 8,
                "population": None,
                "key": tr_k,
            }
        )
        if is_c1:
            cls_rows.append(
                {
                    "batch": 0,
                    "molecule_id": mid,
                    "rank": 0,
                    "key": tr_k,
                    "ik14": tr_k,
                    "smiles": "CCO",
                    "s1": float(rng.uniform(0.76, 0.92)),
                    "s1_mean": float(rng.uniform(0.72, 0.90)),
                    "s2": 0.68,
                    "margin": float(rng.uniform(0.05, 0.22)),
                    "s_noprec": float(rng.uniform(0.74, 0.92)),
                    "s_noprec_mean": float(rng.uniform(0.70, 0.88)),
                    "s_noprec_margin": float(rng.uniform(0.05, 0.22)),
                    "modcos_nl": float(rng.uniform(0.76, 0.94)),
                    "modcos_nl_mean": float(rng.uniform(0.72, 0.90)),
                    "frac_scans_ge50": 1.0,
                    "n_matched_frag": int(rng.integers(10, 24)),
                    "n_frag": int(rng.integers(10, 24)),
                    "same_adduct": 1.0,
                    "pmz_err_ppm": float(rng.uniform(0.2, 1.5)),
                    "n_ge50": 2,
                    "n_ge70": 1,
                    "n_ge80": 1,
                    "gap_to_best": 0.0,
                    "rank_score": 0.85,
                    "bitp_cos": float(rng.uniform(0.72, 0.90)),
                    "bitq_pearson": float(rng.uniform(0.55, 0.82)),
                }
            )
        all_rows.append(
            {
                "batch": 0,
                "molecule_id": mid,
                "rank": 0,
                "key": f"FP_{i:04d}",
                "ik14": f"FP_{i:04d}",
                "smiles": "CCC",
                "s1": float(rng.uniform(0.66, 0.84)),
                "s1_mean": float(rng.uniform(0.62, 0.80)),
                "s2": 0.65,
                "margin": float(rng.uniform(0.01, 0.14)),
                "s_noprec": float(rng.uniform(0.64, 0.82)),
                "s_noprec_mean": float(rng.uniform(0.60, 0.78)),
                "s_noprec_margin": float(rng.uniform(0.01, 0.14)),
                "modcos_nl": float(rng.uniform(0.66, 0.85)),
                "modcos_nl_mean": float(rng.uniform(0.62, 0.82)),
                "frac_scans_ge50": 0.8,
                "n_matched_frag": int(rng.integers(6, 18)),
                "n_frag": int(rng.integers(6, 18)),
                "same_adduct": 1.0,
                "pmz_err_ppm": float(rng.uniform(6.0, 14.0)),
                "n_ge50": 2,
                "n_ge70": 2,
                "n_ge80": 1,
                "gap_to_best": 0.0,
                "rank_score": 0.76,
                "bitp_cos": float(rng.uniform(0.55, 0.78)),
                "bitq_pearson": float(rng.uniform(0.35, 0.65)),
            }
        )

    ann_df = pl.DataFrame(ann_rows)
    df_cls = pl.DataFrame(cls_rows, schema=mod.LIB_FEATURE_SCHEMA)
    df_all = pl.DataFrame(all_rows, schema=mod.LIB_FEATURE_SCHEMA)

    gate_clean, diag_clean = mod.fit_gate_on_fit_folds(
        ann_df, df_cls, df_all, held_fold=0, v4=True, ppm_jitter_std=0.0
    )
    gate_jit, diag_jit = mod.fit_gate_on_fit_folds(
        ann_df, df_cls, df_all, held_fold=0, v4=True, ppm_jitter_std=4.0
    )
    gate_jit_repeat, _ = mod.fit_gate_on_fit_folds(
        ann_df, df_cls, df_all, held_fold=0, v4=True, ppm_jitter_std=4.0
    )
    assert gate_jit.weight == gate_jit_repeat.weight
    assert diag_clean["ppm_jitter_std"] == 0.0
    assert diag_jit["ppm_jitter_std"] == 4.0

    ppm_idx = gate_clean.feature_names.index("pmz_err_ppm_excess")
    w_clean = abs(gate_clean.weight[ppm_idx])
    w_jit = abs(gate_jit.weight[ppm_idx])
    slope_clean = abs(gate_clean.weight[ppm_idx] / gate_clean.spread[ppm_idx])
    slope_jit = abs(gate_jit.weight[ppm_idx] / gate_jit.spread[ppm_idx])
    assert w_jit < w_clean
    assert slope_jit < slope_clean

    with pytest.raises(ValueError, match="ppm_jitter_std"):
        mod.fit_gate_on_fit_folds(ann_df, df_cls, df_all, held_fold=0, v4=True, ppm_jitter_std=-1.0)


def test_multi_shard_electron_shift_minority_fallback_vs_strong_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kaggle import submit
    from scripts.kaggle.stage_release import stage_release

    repo_root = Path(__file__).resolve().parents[2]
    mod_dir = tmp_path / "fake_mods"
    mod_dir.mkdir()
    (mod_dir / "fake_shift_serve.py").write_text(
        "\n".join(
            [
                "from __future__ import annotations",
                "import argparse, csv, json",
                "from pathlib import Path",
                "import polars as pl",
                "ap = argparse.ArgumentParser()",
                "ap.add_argument('--test', type=Path, required=True)",
                "ap.add_argument('--out', type=Path, required=True)",
                "ap.add_argument('--report', type=Path, required=True)",
                "ap.add_argument('--mode', required=True)",
                "a, _ = ap.parse_known_args()",
                "mids = pl.read_parquet(a.test, columns=['molecule_id'])['molecule_id'].unique(maintain_order=True).to_list()",
                "with a.out.open('w', encoding='utf-8', newline='') as fh:",
                "    w = csv.writer(fh)",
                "    w.writerow(['molecule_id', 'smiles'])",
                "    for mid in mids:",
                "        w.writerow([mid, 'CCO'])",
                "is_s0 = 'shard_0' in str(a.report)",
                "if a.mode == 'minority':",
                "    rep = {",
                "        'n_queries': len(mids),",
                "        'n_fallbacks': 0,",
                "        'resolved_electron_shift': (not is_s0),",
                "        'electron_shift_by_instrument': {'orbitrap': False, 'timstof': (not is_s0)},",
                "        'electron_shift_support_by_instrument': {'orbitrap': 12, 'timstof': 4 if is_s0 else 5},",
                "    }",
                "elif a.mode == 'strong_conflict':",
                "    rep = {",
                "        'n_queries': len(mids),",
                "        'n_fallbacks': 0,",
                "        'resolved_electron_shift': True,",
                "        'electron_shift_by_instrument': {'orbitrap': False, 'timstof': is_s0},",
                "        'electron_shift_support_by_instrument': {'orbitrap': 12, 'timstof': 6 if is_s0 else 7},",
                "    }",
                "else:",
                "    rep = {'n_queries': len(mids), 'n_fallbacks': 0, 'resolved_electron_shift': is_s0}",
                "a.report.write_text(json.dumps(rep), encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", f"{mod_dir}:{repo_root / 'src'}")

    n_mols = 60
    mids = [f"Q{i:03d}" for i in range(n_mols)]
    test_p = tmp_path / "test.parquet"
    pl.DataFrame(
        {
            "molecule_id": mids,
            "precursor_mz": [200.1] * n_mols,
            "adduct": ["[M+H]+"] * n_mols,
            "ionization_mode": ["positive"] * n_mols,
            "instrument_type": ["Orbitrap"] * n_mols,
            "ms2_mzs": [[100.0, 150.0]] * n_mols,
            "ms2_normalized_intensities": [[0.5, 1.0]] * n_mols,
        }
    ).write_parquet(test_p)
    sample_p = tmp_path / "sample_submission.csv"
    sample_p.write_text("molecule_id,smiles\n" + "".join(f"{m},C\n" for m in mids), encoding="utf-8")

    inp = tmp_path / "inp"
    inp.mkdir()

    b_min = inp / "rel_minority"
    stage_release(
        out_dir=b_min,
        name="shift-minority",
        entrypoint="fake_shift_serve",
        artifacts={},
        serve_args=["--mode", "minority"],
        repo=repo_root,
        live_tree=True,
    )
    rep_min = submit.run(
        input_root=inp,
        bundle=b_min,
        test_path=test_p,
        sample_csv=sample_p,
        out_csv=tmp_path / "sub_min.csv",
        work_dir=tmp_path / "work_min",
        full_rerun=True,
        gpus=0,
        shards=2,
    )
    assert rep_min["scored_queries"] == n_mols
    assert len(rep_min["shard_reports"]) == 2
    assert rep_min["shard_reports"][0]["electron_shift_by_instrument"] == {"orbitrap": False, "timstof": False}
    assert rep_min["shard_reports"][0]["electron_shift_support_by_instrument"] == {"orbitrap": 12, "timstof": 4}
    assert rep_min["shard_reports"][1]["electron_shift_by_instrument"] == {"orbitrap": False, "timstof": True}
    assert rep_min["shard_reports"][1]["electron_shift_support_by_instrument"] == {"orbitrap": 12, "timstof": 5}
    assert rep_min["electron_shift_warnings"]

    b_conf = inp / "rel_conflict"
    stage_release(
        out_dir=b_conf,
        name="shift-conflict",
        entrypoint="fake_shift_serve",
        artifacts={},
        serve_args=["--mode", "strong_conflict"],
        repo=repo_root,
        live_tree=True,
    )
    rep_conf = submit.run(
        input_root=inp,
        bundle=b_conf,
        test_path=test_p,
        sample_csv=sample_p,
        out_csv=tmp_path / "sub_conf.csv",
        work_dir=tmp_path / "work_conf",
        full_rerun=True,
        gpus=0,
        shards=2,
    )
    assert any(
        "inconsistent resolved_electron_shift across shards for instrument 'timstof'" in w
        for w in rep_conf["electron_shift_warnings"]
    )

    b_leg = inp / "rel_legacy"
    stage_release(
        out_dir=b_leg,
        name="shift-legacy",
        entrypoint="fake_shift_serve",
        artifacts={},
        serve_args=["--mode", "legacy"],
        repo=repo_root,
        live_tree=True,
    )
    rep_leg = submit.run(
        input_root=inp,
        bundle=b_leg,
        test_path=test_p,
        sample_csv=sample_p,
        out_csv=tmp_path / "sub_leg.csv",
        work_dir=tmp_path / "work_leg",
        full_rerun=True,
        gpus=0,
        shards=2,
    )
    assert any(
        "inconsistent resolved_electron_shift across shards" in w
        for w in rep_leg["electron_shift_warnings"]
    )
