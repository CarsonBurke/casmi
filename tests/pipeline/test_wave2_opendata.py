from __future__ import annotations

import importlib.util
import sys
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.core.chem import PROTON, parse_adduct
from casmi.pipeline.crossfit import c1_gate, catalogue

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(rel_path: str, name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


wave2_mod = _load_script("scripts/crossfit/build_open_ext_wave2.py", "build_open_ext_wave2")
cations_mod = _load_script("scripts/crossfit/build_curated_cations_ext.py", "build_curated_cations_ext")


def test_is_high_res_instrument():
    assert wave2_mod.is_high_res_instrument("ESI-Orbitrap")
    assert wave2_mod.is_high_res_instrument("LC-ESI-QTOF (UPLC Q-Tof Premier, Waters)")
    assert wave2_mod.is_high_res_instrument("LC-ESI-ITFT (LTQ Orbitrap XL, Thermo Scientfic)")
    assert wave2_mod.is_high_res_instrument("LC-ESI- impact HD")
    assert wave2_mod.is_high_res_instrument("timsTOF")
    assert wave2_mod.is_high_res_instrument("ESI-QIT-TOF")
    assert not wave2_mod.is_high_res_instrument("Quattro_QQQ")
    assert not wave2_mod.is_high_res_instrument("ESI-Flow-injection QqQ/MS")
    assert not wave2_mod.is_high_res_instrument("ESI-Ion Trap")
    assert not wave2_mod.is_high_res_instrument("ESI-QIT")
    assert not wave2_mod.is_high_res_instrument("EI-B (HITACHI M-80)")
    assert not wave2_mod.is_high_res_instrument("")
    assert not wave2_mod.is_high_res_instrument(None)


def test_strip_salt_parent_and_charge_adjusted_mass():
    salt_smi = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C.[Cl-].[Na+]"
    rec = wave2_mod.strip_salt_parent(salt_smi)
    assert rec is not None
    can_smi, ik14, form, chg, exact_mass, neutral_mass = rec
    assert "." not in can_smi
    assert len(ik14) == 14
    assert form == "C8H10N4O2"
    assert chg == 0
    assert abs(exact_mass - neutral_mass) < 1e-12

    cat_smi = "C[N+](C)(C)CCO.[Cl-]"
    rec_c = wave2_mod.strip_salt_parent(cat_smi)
    assert rec_c is not None
    can_c, _, form_c, chg_c, exact_c, neut_c = rec_c
    assert "." not in can_c
    assert chg_c == 1
    assert form_c == "C5H14NO+"
    assert abs(neut_c - (exact_c - PROTON)) < 1e-12
    assert wave2_mod.pmz_consistent(exact_c, "[M+H]+", neut_c, exact_c, chg_c)
    assert wave2_mod.pmz_consistent(exact_c, "[M]+", neut_c, exact_c, chg_c)


def test_clean_peaks_and_pmz_resolution():
    cleaned = wave2_mod.clean_peaks(["200.1", "bad", "100.0", "-5.0", "150.0"], ["50", "10", "200", "5", "0"])
    assert cleaned is not None
    mzs, ins = cleaned
    assert mzs == [100.0, 200.1]
    assert np.allclose(ins, [1.0, 0.25])
    assert wave2_mod.clean_peaks([100.0], [10.0]) is None
    assert wave2_mod.clean_peaks([100.0, 200.0], [0.0, -1.0]) is None

    dex_smi = "C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@@]4([C@]3([C@H](C[C@@]2([C@]1(C(=O)CO)O)C)O)F)C"
    rec = wave2_mod.strip_salt_parent(dex_smi)
    assert rec is not None
    _, _, _, chg, exact_m, neut_m = rec
    hac_mz = parse_adduct("[M+C2H4O2-H]-").ion_mz(neut_m)
    assert wave2_mod.resolve_gnps_adduct("Dexamethasone - 40.0 eV Unknown", -1, hac_mz, neut_m, exact_m, chg) == "[M+C2H4O2-H]-"
    assert wave2_mod.resolve_gnps_adduct("Dexamethasone - 40.0 eV M-H", -1, hac_mz, neut_m, exact_m, chg) is None
    assert wave2_mod.resolve_gnps_adduct("Dexamethasone - 40.0 eV M+H", 1, round(neut_m + 1.0), neut_m, exact_m, chg) is None


def test_build_open_ext_wave2_end_to_end_and_c1_load(tmp_path: Path):
    base_smi = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
    hmdb_smi = "CC(=O)OC1=CC=CC=C1C(=O)O"
    gnps_smi = "O=C(O)c1ccccc1O"
    env_smi = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"

    base_mol = Chem.MolFromSmiles(base_smi)
    hmdb_mol = Chem.MolFromSmiles(hmdb_smi)
    gnps_mol = Chem.MolFromSmiles(gnps_smi)
    env_mol = Chem.MolFromSmiles(env_smi)

    base_ik = Chem.MolToInchiKey(base_mol)[:14]
    hmdb_ik = Chem.MolToInchiKey(hmdb_mol)[:14]
    env_ik = Chem.MolToInchiKey(env_mol)[:14]

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    pl.DataFrame({"mol_id": [0], "key": [base_ik], "train_ik14s": [[base_ik]]}).write_parquet(
        corpus_dir / "structures.parquet"
    )
    pl.DataFrame({"mol_id": [0], "mode": ["positive"], "adduct": ["[M+H]+"], "high_res": [True]}).write_parquet(
        corpus_dir / "spectra.parquet"
    )

    lib_v2_dir = tmp_path / "lib_v2"
    lib_v2_dir.mkdir()
    pl.DataFrame({"mol_id": [0], "key": [base_ik], "train_ik14s": [[base_ik]]}).write_parquet(
        lib_v2_dir / "structures.parquet"
    )
    pl.DataFrame({"mol_id": [0], "mode": ["positive"], "adduct": ["[M+H]+"], "high_res": [True]}).write_parquet(
        lib_v2_dir / "spectra.parquet"
    )

    hmdb_db_pq = tmp_path / "hmdb.parquet"
    pl.DataFrame(
        {
            "source_id": ["HMDB00001", "HMDB00002"],
            "smiles": [f"{hmdb_smi}.[Na+]", base_smi],
            "ik14": [hmdb_ik, base_ik],
            "metric_key": [hmdb_ik, base_ik],
        }
    ).write_parquet(hmdb_db_pq)

    hmdb_pmz = parse_adduct("[M-H]-").ion_mz(Descriptors.ExactMolWt(hmdb_mol))
    base_pmz = parse_adduct("[M+H]+").ion_mz(Descriptors.ExactMolWt(base_mol))
    hmdb_zip = tmp_path / "hmdb.zip"
    with zipfile.ZipFile(hmdb_zip, "w") as zf:
        zf.writestr(
            "HMDB00001_ms_ms_spectrum_1_experimental.xml",
            f"""<ms-ms>
            <predicted>false</predicted>
            <instrument-type>LC-ESI-QTOF</instrument-type>
            <ionization-mode>Negative</ionization-mode>
            <adduct>M-H</adduct>
            <adduct-mass>{hmdb_pmz:.6f}</adduct-mass>
            <collision-energy-voltage>20</collision-energy-voltage>
            <database-id>HMDB00001</database-id>
            <ms-ms-peaks>
                <ms-ms-peak><mass-charge>93.034</mass-charge><intensity>100</intensity></ms-ms-peak>
                <ms-ms-peak><mass-charge>137.024</mass-charge><intensity>50</intensity></ms-ms-peak>
            </ms-ms-peaks>
            </ms-ms>""",
        )
        zf.writestr(
            "HMDB00001_ms_ms_spectrum_2_experimental.xml",
            f"""<ms-ms>
            <predicted>false</predicted>
            <notes>NIST17 library</notes>
            <instrument-type>LC-ESI-QTOF</instrument-type>
            <ionization-mode>Negative</ionization-mode>
            <adduct>M-H</adduct>
            <adduct-mass>{hmdb_pmz:.6f}</adduct-mass>
            <database-id>HMDB00001</database-id>
            <ms-ms-peaks>
                <ms-ms-peak><mass-charge>93.034</mass-charge><intensity>100</intensity></ms-ms-peak>
                <ms-ms-peak><mass-charge>137.024</mass-charge><intensity>50</intensity></ms-ms-peak>
            </ms-ms-peaks>
            </ms-ms>""",
        )
        zf.writestr(
            "HMDB00002_ms_ms_spectrum_3_experimental.xml",
            f"""<ms-ms>
            <predicted>false</predicted>
            <instrument-type>LC-ESI-QTOF</instrument-type>
            <ionization-mode>Positive</ionization-mode>
            <adduct>M+H</adduct>
            <adduct-mass>{base_pmz:.6f}</adduct-mass>
            <database-id>HMDB00002</database-id>
            <ms-ms-peaks>
                <ms-ms-peak><mass-charge>110.0</mass-charge><intensity>100</intensity></ms-ms-peak>
                <ms-ms-peak><mass-charge>138.0</mass-charge><intensity>50</intensity></ms-ms-peak>
            </ms-ms-peaks>
            </ms-ms>""",
        )

    gnps_dir = tmp_path / "gnps2"
    birm_dir = gnps_dir / "BIRMINGHAM-UHPLC-MS-NEG"
    birm_dir.mkdir(parents=True)
    gnps_pmz = parse_adduct("[M-H]-").ion_mz(Descriptors.ExactMolWt(gnps_mol))
    (birm_dir / "BIRMINGHAM-UHPLC-MS-NEG.mgf").write_text(
        f"""BEGIN IONS
PEPMASS={gnps_pmz:.6f}
CHARGE=1
MSLEVEL=2
SOURCE_INSTRUMENT=ESI-Orbitrap
IONMODE=Negative
NAME=Salicylic acid - 30.0 eV M-H
SMILES={gnps_smi}.[Na+]
93.0345\t1000.0
137.0244\t500.0
END IONS
BEGIN IONS
PEPMASS=137.5000
CHARGE=1
MSLEVEL=2
SOURCE_INSTRUMENT=ESI-Orbitrap
IONMODE=Negative
NAME=Salicylic acid bad pmz M-H
SMILES={gnps_smi}
93.0345\t1000.0
137.0244\t500.0
END IONS
""",
        encoding="utf-8",
    )

    env_pq = tmp_path / "enveda180.parquet"
    env_nm = Descriptors.ExactMolWt(env_mol)
    env_mono_pmz = parse_adduct("[M-H]-").ion_mz(env_nm)
    env_dim_pmz = parse_adduct("[2M-H]-").ion_mz(env_nm)
    pl.DataFrame(
        {
            "pepmass": [f"{env_mono_pmz:.6f}", f"{env_dim_pmz:.6f}"],
            "adduct": ["[M-H]-", "[2M-H]-"],
            "ionmode": ["ESI Negative", "ESI Negative"],
            "collision_energies": ["20", "30"],
            "inchikey": [f"{env_ik}-UHFFFAOYSA-N", f"{env_ik}-UHFFFAOYSA-N"],
            "smiles": [env_smi, env_smi],
            "formula": ["C13H18O2", "C13H18O2"],
            "mzs": [["161.133", "205.123"], ["161.133", "205.123"]],
            "intensities": [["100.0", "50.0"], ["80.0", "40.0"]],
        }
    ).write_parquet(env_pq)

    out_pq = tmp_path / "wave2.parquet"
    stats = wave2_mod.build_open_ext_wave2(
        out_path=out_pq,
        workers=1,
        corpus_dir=corpus_dir,
        lib_v2_dir=lib_v2_dir,
        massbank_pq=None,
        ext_v3_pq=None,
        ext_v4_pq=None,
        enveda_pq=env_pq,
        hmdb_zip=hmdb_zip,
        hmdb_db_pq=hmdb_db_pq,
        gnps2_dir=gnps_dir,
    )
    assert stats["total_rows"] == 4
    assert stats["overlap_kp_with_baseline"] == 0
    assert stats["salt_smiles_rows"] == 0
    assert stats["monomer_rows"] == 3
    assert stats["dimer_rows"] == 1

    out_df = pl.read_parquet(out_pq)
    assert tuple(out_df.columns[: len(wave2_mod.UNIFIED_COLS)]) == wave2_mod.UNIFIED_COLS
    assert set(out_df["source"].to_list()) == {
        "hmdb_exp_hr_netnew",
        "gnps2_birmingham_neg_netnew",
        "enveda180_neg_timstof_monomer",
        "enveda180_neg_timstof_dimer",
    }

    train_pq = tmp_path / "train.parquet"
    pl.DataFrame(
        {
            "inchikey14": [base_ik],
            "normalized_smiles": [base_smi],
            "molecular_formula": ["C8H10N4O2"],
            "precursor_mz": [float(base_pmz)],
            "ionization_mode": ["positive"],
            "adduct": ["[M+H]+"],
            "ms2_mzs": [[110.0, 138.0]],
            "ms2_normalized_intensities": [[1.0, 0.5]],
        }
    ).write_parquet(train_pq)

    idx = c1_gate.LibraryIndex(train_pq, extra_ms2_parquets=[out_pq])
    assert idx.n_train == 1
    assert idx.n_extra == 4
    assert int(idx.dimer.sum()) == 1


def test_parse_curated_candidate_filters():
    assert cations_mod.parse_curated_candidate("CN1C=NC2=C1C(=O)N(C(=O)N2C)C") is None
    assert cations_mod.parse_curated_candidate("[2H]C([2H])([2H])[N+](C)(C)CCO") is None
    assert cations_mod.parse_curated_candidate("[Pt+2]([NH3])([NH3])(Cl)Cl") is None

    berb_smi = "COc1ccc2cc3[n+](cc2c1OC)CCc1cc2c(cc1-3)OCO2"
    rec = cations_mod.parse_curated_candidate(berb_smi)
    assert rec is not None
    can_smi, ik14, form, chg, exact_m, neut_m, was_salt = rec
    assert "." not in can_smi
    assert len(ik14) == 14
    assert form == "C20H18NO4+"
    assert chg == 1
    assert not was_salt
    assert abs(neut_m - (exact_m - PROTON)) < 1e-12

    salt_smi = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C.[Cl-]"
    rec_s = cations_mod.parse_curated_candidate(salt_smi)
    assert rec_s is not None
    assert rec_s[3] == 0
    assert rec_s[6] is True
    assert "." not in rec_s[0]


def test_build_curated_cations_ext_end_to_end(tmp_path: Path):
    berb_smi = "COc1ccc2cc3[n+](cc2c1OC)CCc1cc2c(cc1-3)OCO2"
    caf_salt = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C.[Cl-]"
    in_store_smi = "C[N+](C)(C)CCCCCC(=O)[O-]"
    in_store_cat = "C[N+](C)(C)CCCCCC(=O)O"

    berb_mol = Chem.MolFromSmiles(berb_smi)
    berb_ik = Chem.MolToInchiKey(berb_mol)[:14]
    caf_mol = Chem.MolFromSmiles("CN1C=NC2=C1C(=O)N(C(=O)N2C)C")
    caf_ik = Chem.MolToInchiKey(caf_mol)[:14]
    store_mol = Chem.MolFromSmiles(in_store_cat)
    store_ik = Chem.MolToInchiKey(store_mol)[:14]

    c10_csv = tmp_path / "coconut10.csv"
    pl.DataFrame(
        {
            "standard_inchi_key": [f"{berb_ik}-UHFFFAOYSA-N", f"{store_ik}-UHFFFAOYSA-N"],
            "canonical_smiles": [berb_smi, in_store_cat],
            "formal_charge": [1, 1],
        }
    ).write_csv(c10_csv)

    chebi_pq = tmp_path / "chebi.parquet"
    pl.DataFrame(
        {
            "smiles": [berb_smi, caf_salt, in_store_smi],
            "ik14": [berb_ik, caf_ik, "DUMMYIK1400001"],
            "metric_key": [berb_ik, caf_ik, "DUMMYIK1400001"],
            "charge": [1, 0, 0],
        }
    ).write_parquet(chebi_pq)

    store_dir = tmp_path / "store"
    store_dir.mkdir()
    np.save(store_dir / "ik14.npy", np.array([store_ik.encode("ascii")], dtype="S14"))
    np.save(store_dir / "key.npy", np.array([store_ik.encode("ascii")], dtype="S14"))

    cat_v2_dir = tmp_path / "cat_v2"
    cat_v2_dir.mkdir()
    pl.DataFrame({"metric_key": [caf_ik], "ik14": [caf_ik]}).write_parquet(cat_v2_dir / "ext.parquet")

    out_pq = tmp_path / "cations.parquet"
    stats = cations_mod.build_curated_cations_ext(
        out_path=out_pq,
        workers=1,
        store_dir=store_dir,
        cat_v2_dir=cat_v2_dir,
        curated_prior_pq=None,
        roster_pq=None,
        corpus_struct_pq=None,
        coconut_10_csv=c10_csv,
        coconut_11_zip=None,
        lotus_csv_gz=None,
        chebi_pq=chebi_pq,
        hmdb_pq=None,
        lipidmaps_pq=None,
        lipidmaps_2026_tsv=None,
        npatlas_pq=None,
    )
    assert stats["total_rows"] == 2
    assert stats["netnew_vs_catalogue_v2_ext"] == 1
    assert stats["permanent_cation_rows"] == 1
    assert stats["salt_stripped_neutral_rows"] == 1
    assert stats["salt_smiles_remaining"] == 0
    assert stats["spectral_lib_rows"] == 0

    df = pl.read_parquet(out_pq)
    assert df["neutral_mass"].to_list() == sorted(df["neutral_mass"].to_list())
    assert (df["neutral_mass"] == df["charge_adj_mass"]).all()
    assert not any(catalogue.is_spectral_lib_ext_source(s) for s in df["primary_source"].to_list())

    berb_row = df.filter(pl.col("charge") == 1).to_dicts()[0]
    assert berb_row["in_coconut"] is True
    assert berb_row["in_chebi"] is True
    assert berb_row["in_catalogue_v2_ext"] is False
    assert abs(berb_row["neutral_mass"] - (Descriptors.ExactMolWt(berb_mol) - PROTON)) < 1e-9

    caf_row = df.filter(pl.col("charge") == 0).to_dicts()[0]
    assert caf_row["was_salt_stripped"] is True
    assert caf_row["in_chebi"] is True
    assert caf_row["in_catalogue_v2_ext"] is True
