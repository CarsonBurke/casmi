from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.pipeline.crossfit import ROOT, bench_f0, lb_calibrate, panel


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tanimoto_row_exact_values():
    mod = _load_script("stage_c3_bench_f0", "scripts/crossfit/stage_c3_bench_f0.py")
    bits = np.zeros((3, 4), dtype=np.uint64)
    bits[0, 0] = np.uint64(0b1111)
    bits[1, 0] = np.uint64(0b1100)
    bits[2, 0] = np.uint64(0b11110000)
    cnts = mod.compute_bit_counts(bits)
    assert cnts.tolist() == [4, 2, 4]
    tans = mod._tanimoto_row(bits[0], int(cnts[0]), bits, cnts)
    assert abs(float(tans[0]) - 1.0) < 1e-6
    assert abs(float(tans[1]) - 0.5) < 1e-6
    assert abs(float(tans[2]) - 0.0) < 1e-6


def test_c3_bench_staged_masks_zero_self_leak_and_signed_skeleton():
    out_dir = panel.RUNS / "c3_bench_f0"
    p_c3b = out_dir / "c3b_timstof_f0_masks.parquet"
    if not p_c3b.is_file():
        return
    df = pl.read_parquet(p_c3b)
    assert df.height == 53
    for row in df.iter_rows(named=True):
        assert row["mol_id"] in row["remove_mol_ids_tan85"]
        assert row["mol_id"] in row["remove_mol_ids_tan65"]
        assert row["key"] in row["remove_ik14s_tan85"]
        assert row["key"] in row["remove_db_ik14s_tan85"]
        assert row["max_surv_tan85"] < 0.85 + 1e-6
        assert row["max_surv_tan65"] < 0.65 + 1e-6


def test_paired_np_tims_gap_and_c3_sensitivity():
    sens = lb_calibrate.c3_sensitivity_scores(0.70, 0.20)
    assert sens["w00"] == pytest.approx(0.70)
    assert sens["w20"] == pytest.approx(0.60)
    assert sens["w30"] == pytest.approx(0.55)

    rows = []
    rr_rows = []
    bag = 0
    for i in range(12):
        rows.append({
            "bag": bag,
            "mol_id": i,
            "cluster": i,
            "fold": 0,
            "class": 1,
            "kind": "np",
            "tims": True,
            "population": None,
            "ppm": 1.0,
        })
        rr_rows.append({"bag": bag, "rr": 0.20})
        bag += 1
        for _ in range(2):
            rows.append({
                "bag": bag,
                "mol_id": i,
                "cluster": i,
                "fold": 0,
                "class": 1,
                "kind": "np",
                "tims": False,
                "population": panel.PAIRED_OTHER,
                "ppm": 1.0,
            })
            rr_rows.append({"bag": bag, "rr": 0.50})
            bag += 1
    rows.append({
        "bag": bag,
        "mol_id": 99,
        "cluster": 99,
        "fold": 0,
        "class": 1,
        "kind": "np",
        "tims": True,
        "population": None,
        "ppm": 50.0,
    })
    rr_rows.append({"bag": bag, "rr": 1.0})
    ann = pl.DataFrame(rows)
    rr_all = pl.DataFrame(rr_rows)
    res_bad = lb_calibrate.paired_np_tims_gap(ann, rr_all, fold=0, draws=200)
    assert res_bad["pairs"] == 12
    assert res_bad["gap"] == pytest.approx(-0.30)
    assert res_bad["tims_synth_bias"] is True

    rr_good = rr_all.with_columns(pl.when(pl.col("rr") < 0.3).then(0.65).otherwise(pl.col("rr")).alias("rr"))
    res_good = lb_calibrate.paired_np_tims_gap(ann, rr_good, fold=0, draws=200)
    assert res_good["gap"] == pytest.approx(0.15)
    assert res_good["tims_synth_bias"] is False


def test_bench_f0_judges_and_slice_edge_cases(tmp_path: Path):
    c2_dir = tmp_path / "c2"
    c2_dir.mkdir()
    bags_c2 = pl.DataFrame(
        [
            {"bag": 0, "mol_id": 10, "molecule_id": "m0", "key": "K0", "cluster": 0, "fold": 0, "domain": "orbitrap", "source": "s", "lit_bin": "le10", "literature": 2.0, "truth_row": 0, "ppm": 1.0},
            {"bag": 1, "mol_id": 11, "molecule_id": "m1", "key": "K1", "cluster": 1, "fold": 0, "domain": "qtof", "source": "s", "lit_bin": "11_100", "literature": 50.0, "truth_row": 1, "ppm": 3.5},
            {"bag": 2, "mol_id": 12, "molecule_id": "m2", "key": "K2", "cluster": 2, "fold": 0, "domain": "orbitrap", "source": "s", "lit_bin": "101_1000", "literature": 300.0, "truth_row": 2, "ppm": 8.0},
            {"bag": 3, "mol_id": 13, "molecule_id": "m3", "key": "K3", "cluster": 3, "fold": 0, "domain": "qtof", "source": "s", "lit_bin": "gt1000", "literature": 5000.0, "truth_row": 3, "ppm": 25.0},
        ]
    )
    bags_c2.write_parquet(c2_dir / "bags.parquet")
    pl.DataFrame(
        [
            {"molecule_id": "m0", "adduct": "[M+H]+", "ionization_mode": "positive", "precursor_mz": 200.0},
            {"molecule_id": "m0", "adduct": "[M-H]-", "ionization_mode": "negative", "precursor_mz": 198.0},
            {"molecule_id": "m1", "adduct": "[M-H]-", "ionization_mode": "negative", "precursor_mz": 300.0},
            {"molecule_id": "m2", "adduct": "[M+Na]+", "ionization_mode": "positive", "precursor_mz": 500.0},
            {"molecule_id": "m3", "adduct": None, "ionization_mode": None, "precursor_mz": None},
        ]
    ).write_parquet(c2_dir / "test.parquet")

    iss_c2 = pl.DataFrame(
        [
            {"molecule_id": "m0", "rank": 0, "key": "K0"},
            {"molecule_id": "m1", "rank": 0, "key": "WRONG"},
            {"molecule_id": "m1", "rank": 1, "key": "K1"},
            {"molecule_id": "m2", "rank": 0, "key": "WRONG"},
            {"molecule_id": "m3", "rank": 0, "key": "K3"},
        ],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String},
    )
    res_c2 = bench_f0.judge_c2_np_bench(iss_c2, bench_dir=c2_dir, draws=100)
    assert res_c2["overall"]["rr"] == pytest.approx((1.0 + 0.5 + 0.0 + 1.0) / 4.0)
    assert res_c2["top1"] == pytest.approx(0.5)
    assert res_c2["hit25"] == pytest.approx(0.75)
    assert res_c2["by_domain"]["orbitrap"]["rr"] == pytest.approx(0.5)
    assert res_c2["by_domain"]["qtof"]["rr"] == pytest.approx(0.75)
    assert "unknown" in res_c2["slices"]["mass_bin"]
    assert ">10ppm" in res_c2["slices"]["ppm_bin"]
    assert res_c2["slices"]["polarity"]["multi_pol"]["bags"] == 1
    assert res_c2["slices"]["adduct"]["[M+H]+"]["bags"] == 1

    c3_dir = tmp_path / "c3"
    c3_dir.mkdir()
    pl.DataFrame(
        [
            {
                "bag": 0,
                "mol_id": 100,
                "molecule_id": "c3_0",
                "key": "TRUTH0",
                "cluster": 0,
                "fold": 0,
                "remove_ik14s_tan85": ["TRUTH0", "LIB_DECOY"],
                "remove_db_ik14s_tan85": ["TRUTH0", "DB_DECOY"],
            },
            {
                "bag": 1,
                "mol_id": 101,
                "molecule_id": "c3_1",
                "key": "TRUTH1",
                "cluster": 1,
                "fold": 0,
                "remove_ik14s_tan85": ["TRUTH1"],
                "remove_db_ik14s_tan85": ["TRUTH1"],
            },
        ]
    ).write_parquet(c3_dir / "c3b_timstof_f0_masks.parquet")

    iss_c3_clean = pl.DataFrame(
        [
            {"molecule_id": "c3_0", "rank": 0, "key": "TRUTH0"},
            {"molecule_id": "c3_1", "rank": 0, "key": "OTHER"},
        ],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String},
    )
    res_c3_clean = bench_f0.judge_c3_bench(iss_c3_clean, "c3b_tan85", bench_dir=c3_dir, draws=100)
    assert res_c3_clean["overall"]["rr"] == pytest.approx(0.5)
    assert res_c3_clean["lib_mask_hits"] == 0
    assert res_c3_clean["db_mask_hits"] == 0
    assert res_c3_clean["flags"] == []

    iss_c3_leak = pl.DataFrame(
        [
            {"molecule_id": "c3_0", "rank": 0, "key": "LIB_DECOY"},
            {"molecule_id": "c3_0", "rank": 1, "key": "DB_DECOY"},
            {"molecule_id": "c3_1", "rank": 0, "key": "TRUTH1"},
        ],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String},
    )
    res_c3_leak = bench_f0.judge_c3_bench(iss_c3_leak, "c3b_tan85", bench_dir=c3_dir, draws=100)
    assert res_c3_leak["lib_mask_hits"] == 1
    assert res_c3_leak["db_mask_hits"] == 1
    assert "C3_LIB_MASK_HIT=1" in res_c3_leak["flags"]
    assert "C3_DB_MASK_HIT=1" in res_c3_leak["flags"]

    sb = _load_script("scoreboard_mod", "scripts/crossfit/scoreboard.py")
    ext_dir = tmp_path / "ext"
    ext_dir.mkdir()
    pl.DataFrame(
        [
            {"bag": 0, "mol_id": 20, "molecule_id": "e0", "key": "EK0", "cluster": 0, "fold": 0, "domain": "orbitrap", "source": "s", "truth_row": 0, "ppm": 1.0},
            {"bag": 1, "mol_id": 21, "molecule_id": "e1", "key": "EK1", "cluster": 1, "fold": 0, "domain": "qtof", "source": "s", "truth_row": 1, "ppm": 1.0},
        ]
    ).write_parquet(ext_dir / "bags.parquet")
    ext_iss_p = tmp_path / "ext_iss.parquet"
    pl.DataFrame(
        [
            {"molecule_id": "e0", "rank": 0, "key": "MISS"},
            {"molecule_id": "e1", "rank": 0, "key": "MISS"},
        ],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String},
    ).write_parquet(ext_iss_p)
    b_out = sb.evaluate_supplementary_benches(
        {},
        {"sysA": ext_iss_p},
        [],
        panel_ref_by_name={"sysA": 0.55},
        ext_bench_dir=ext_dir,
        draws=50,
    )
    assert "EXT_PRIOR_COLLAPSE" in b_out["ext_bench_f0"][0]["flags"]
