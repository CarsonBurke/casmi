from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from casmi.core.chem import ELECTRON, PROTON, metric_key
from casmi.pipeline.crossfit import ROOT, bench_f0, catalogue, lb_calibrate, panel, perturb, scorer
from casmi.pipeline.crossfit.inference import InferenceAssets
from casmi.pipeline.crossfit.pipeline_cfg import PIPELINE_CONFIG_NAME, PipelineConfig


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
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
    sens_nan = lb_calibrate.c3_sensitivity_scores(0.70, float("nan"))
    assert sens_nan["w00"] == pytest.approx(0.70)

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
            {"molecule_id": "m1", "adduct": "[M-H]-", "ionization_mode": "-", "precursor_mz": 300.0},
            {"molecule_id": "m1", "adduct": None, "ionization_mode": None, "precursor_mz": float("nan")},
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
    assert res_c2["slices"]["polarity"]["single_pol"]["bags"] == 2
    assert res_c2["slices"]["polarity"]["unknown"]["bags"] == 1
    assert res_c2["slices"]["adduct"]["[M+H]+"]["bags"] == 1

    tie_iss = pl.DataFrame(
        [{"molecule_id": "m0", "rank": 0, "key": "K0"}]
        + [{"molecule_id": "m0", "rank": 0, "key": f"D{i}"} for i in range(24)],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String},
    )
    tie_rr, _ = bench_f0._judge_against_bags(tie_iss, bags_c2.head(1))
    assert tie_rr["top1"][0] == pytest.approx(1.0 / 25.0)
    assert tie_rr["top5"][0] == pytest.approx(5.0 / 25.0)
    assert tie_rr["hit25"][0] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="null rank"):
        bench_f0._judge_against_bags(
            pl.DataFrame({"molecule_id": ["m0"], "rank": [None], "key": ["K0"]}, schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String}),
            bags_c2.head(1),
        )
    with pytest.raises(ValueError, match="null molecule_id"):
        bench_f0._judge_against_bags(
            pl.DataFrame({"molecule_id": [None], "rank": [0], "key": ["K0"]}, schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String}),
            bags_c2.head(1),
        )

    c3_dir = tmp_path / "c3"
    c3_dir.mkdir()
    pl.DataFrame(
        [
            {
                "bag": 0,
                "mol_id": 100,
                "molecule_id": "c3_0",
                "key": "TRUTH0_MK",
                "cluster": 0,
                "fold": 0,
                "remove_ik14s_tan85": ["TRUTH0_RAW", "LIB_DECOY"],
                "remove_db_ik14s_tan85": ["TRUTH0_RAW", "LIB_DECOY", "DB_DECOY_RAW"],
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
    alias_map = {
        "TRUTH0_RAW": {"TRUTH0_MK"},
        "DB_DECOY_RAW": {"DB_DECOY_MK"},
    }

    iss_c3_clean = pl.DataFrame(
        [
            {"molecule_id": "c3_0", "rank": 0, "key": "TRUTH0_MK"},
            {"molecule_id": "c3_1", "rank": 0, "key": "OTHER"},
        ],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String},
    )
    res_c3_clean = bench_f0.judge_c3_bench(iss_c3_clean, "c3b_tan85", bench_dir=c3_dir, ik14_to_mk=alias_map, draws=100)
    assert res_c3_clean["overall"]["rr"] == pytest.approx(0.5)
    assert res_c3_clean["lib_mask_hits"] == 0
    assert res_c3_clean["db_mask_hits"] == 0
    assert res_c3_clean["flags"] == []

    iss_c3_lib_only = pl.DataFrame(
        [
            {"molecule_id": "c3_0", "rank": 0, "key": "LIB_DECOY"},
            {"molecule_id": "c3_1", "rank": 0, "key": "TRUTH1"},
        ],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String},
    )
    res_c3_lib = bench_f0.judge_c3_bench(iss_c3_lib_only, "c3b_tan85", bench_dir=c3_dir, ik14_to_mk=alias_map, draws=100)
    assert res_c3_lib["lib_mask_hits"] == 1
    assert res_c3_lib["db_mask_hits"] == 0
    assert res_c3_lib["masked_decoy_hits"] == 1

    iss_c3_leak = pl.DataFrame(
        [
            {"molecule_id": "c3_0", "rank": 0, "key": "LIB_DECOY"},
            {"molecule_id": "c3_0", "rank": 1, "key": "DB_DECOY_MK"},
            {"molecule_id": "c3_1", "rank": 0, "key": "TRUTH1"},
        ],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String},
    )
    res_c3_leak = bench_f0.judge_c3_bench(iss_c3_leak, "c3b_tan85", bench_dir=c3_dir, ik14_to_mk=alias_map, draws=100)
    assert res_c3_leak["lib_mask_hits"] == 1
    assert res_c3_leak["db_mask_hits"] == 1
    assert res_c3_leak["masked_decoy_hits"] == 2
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
    b_low = sb.evaluate_supplementary_benches(
        {},
        {"sysA": ext_iss_p},
        [],
        panel_ref_by_name={"sysA": 0.20},
        ext_bench_dir=ext_dir,
        draws=50,
    )
    assert "EXT_LOW_RR" in b_low["ext_bench_f0"][0]["flags"]


def _build_synthetic_bundle_and_static(tmp_path: Path) -> tuple[Path, Path, PipelineConfig]:
    static = tmp_path / "static"
    store = static / "casmi-isomers-index"
    cat = static / "crossfit/catalogue"
    store.mkdir(parents=True)
    cat.mkdir(parents=True)
    smis = ["CCO", "COC", "CCCO", "CC(C)O"]
    masses = np.array([46.041865, 60.057515], dtype=np.float64)
    group_off = np.array([0, 2, 4], dtype=np.int64)
    rng = np.random.default_rng(7)
    fps = rng.integers(0, np.iinfo(np.uint64).max, size=(len(smis), 32), dtype=np.uint64)
    np.save(store / "fp.npy", fps)
    np.save(store / "ident.npy", np.arange(len(smis), dtype=np.uint64))
    np.save(store / "group_off.npy", group_off)
    np.save(store / "group_mass.npy", masses)
    np.save(store / "group_formula.npy", np.ones((2, 16), dtype=np.int16))
    raw = [s.encode("utf-8") for s in smis]
    offs = np.cumsum([0, *(len(x) for x in raw)], dtype=np.int64)
    np.save(store / "smiles_heap.npy", np.frombuffer(b"".join(raw), dtype=np.uint8))
    np.save(store / "smiles_off.npy", offs)
    (store / "meta.json").write_text(json.dumps({"build": "syn-perturb", "rows": len(smis)}), encoding="utf-8")
    np.save(cat / "prior.npy", np.zeros((len(smis), len(catalogue.PRIOR)), dtype=np.float16))
    np.save(cat / "ext_fp.npy", np.zeros((0, 32), dtype=np.uint64))
    np.save(cat / "ext_formula.npy", np.zeros((0, 16), dtype=np.int16))
    np.save(cat / "ext_mass.npy", np.zeros((0,), dtype=np.float64))
    np.save(cat / "ext_ok.npy", np.zeros((0,), dtype=bool))
    pl.DataFrame(
        {"metric_key": [], "ik14": [], "smiles": [], "formula": [], "charge": [], "primary_source": []},
        schema={"metric_key": pl.String, "ik14": pl.String, "smiles": pl.String, "formula": pl.String, "charge": pl.Int64, "primary_source": pl.String},
    ).write_parquet(cat / "ext.parquet")
    (cat / "manifest.json").write_text(
        json.dumps({"store_build": "syn-perturb", "store_rows": len(smis), "extension_rows": 0, "prior": list(catalogue.PRIOR)}),
        encoding="utf-8",
    )

    bundle = tmp_path / "bundle"
    (bundle / "artifacts").mkdir(parents=True)
    torch.manual_seed(11)
    s_cfg = scorer.Config(width=32, layers=1, heads=2, embed=16, candidate_width=32, frequencies=8, dropout=0.0)
    model = scorer.Scorer(s_cfg)
    prior = scorer.Prior(len(catalogue.PRIOR))
    torch.save(
        {
            "config": model.describe(),
            "model": model.state_dict(),
            "prior": prior.state_dict(),
            "adduct_vocab": {"[M+H]+": 6, "[M-H]-": 19},
            "prior_names": list(catalogue.PRIOR),
        },
        bundle / "artifacts/scorer.pt",
    )
    cfg = PipelineConfig(stage1_kind="crossfit", max_scans=4, max_peaks=64, chunk_size=2)
    cfg.save(bundle / "artifacts" / PIPELINE_CONFIG_NAME)
    return bundle, static, cfg


def test_perturb_transforms_and_suite_end_to_end(tmp_path: Path):
    pmz_pos = 46.041865 + PROTON
    pmz_neg = 60.057515 - PROTON
    df = pl.DataFrame(
        [
            {
                "molecule_id": "Q0",
                "precursor_mz": pmz_pos,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [29.01, 45.03],
                "ms2_normalized_intensities": [0.4, 1.0],
                "collision_energy_ev": "20;40 eV",
                "instrument_type": "timsTOF",
            },
            {
                "molecule_id": "Q1",
                "precursor_mz": pmz_neg,
                "adduct": "[M-H]-",
                "ionization_mode": "negative",
                "ms2_mzs": [41.02, 59.05],
                "ms2_normalized_intensities": [0.5, 1.0],
                "collision_energy_ev": "30 eV",
                "instrument_type": "Orbitrap",
            },
        ]
    )

    sh_ms1 = perturb.apply_ppm_shift(df, 4.0, shift_ms2=False)
    assert sh_ms1["precursor_mz"][0] == pytest.approx(pmz_pos * (1.0 + 4e-6))
    assert sh_ms1["ms2_mzs"][0].to_list() == pytest.approx([29.01, 45.03])

    sh_both = perturb.apply_ppm_shift(df, 4.0, shift_ms2=True)
    assert sh_both["ms2_mzs"][0].to_list() == pytest.approx([29.01 * (1.0 + 4e-6), 45.03 * (1.0 + 4e-6)])

    sh_e = perturb.apply_pos_electron_shift(df, 1.0)
    assert sh_e["precursor_mz"][0] == pytest.approx(pmz_pos + ELECTRON)
    assert sh_e["ms2_mzs"][0].to_list() == pytest.approx([29.01 + ELECTRON, 45.03 + ELECTRON])
    assert sh_e["precursor_mz"][1] == pytest.approx(pmz_neg)
    assert sh_e["ms2_mzs"][1].to_list() == pytest.approx([41.02, 59.05])

    noisy = perturb.inject_tims_noise_floor(df, seed=123, n_noise=20, max_intensity=0.004)
    assert len(noisy["ms2_mzs"][0]) == 22
    assert np.all(np.diff(noisy["ms2_mzs"][0].to_numpy()) >= 0.0)
    noisy_again = perturb.inject_tims_noise_floor(df, seed=123, n_noise=20, max_intensity=0.004)
    assert noisy["ms2_mzs"][0].to_list() == noisy_again["ms2_mzs"][0].to_list()

    no_ce = perturb.drop_collision_energy(df)
    assert no_ce["collision_energy_ev"].null_count() == 2

    wt_ok = perturb.project_wall_time(1.0, 100, target_queries=5000, budget_minutes=180.0)
    assert wt_ok["projected_5k_minutes"] == pytest.approx(50.0 / 60.0, abs=0.02)
    assert wt_ok["timeout_risk"] is False
    wt_bad = perturb.project_wall_time(300.0, 100, target_queries=5000, budget_minutes=180.0)
    assert wt_bad["timeout_risk"] is True

    bundle, static, cfg = _build_synthetic_bundle_and_static(tmp_path)
    assets = InferenceAssets.load(bundle, static, cfg, device_name="cpu", strict=True)
    bags_df = pl.DataFrame(
        [
            {"bag": 0, "molecule_id": "Q0", "key": metric_key("CCO"), "cluster": 0},
            {"bag": 1, "molecule_id": "Q1", "key": metric_key("CCCO"), "cluster": 1},
        ]
    )
    out = perturb.run_perturbation_suite(
        [(df, None)],
        bags_df,
        assets,
        cfg,
        perturbations=("clean", "ppm_p4", "pos_plus_e", "noise_floor_tims", "drop_ce"),
        draws=50,
    )
    assert set(out["perturbations"].keys()) == {"clean", "ppm_p4", "pos_plus_e", "noise_floor_tims", "drop_ce"}
    assert out["wall_clean"]["n_queries"] == 2

    bad_ref = pl.DataFrame(
        [
            {"molecule_id": "Q0", "rank": 0, "key": "NONEXISTENT_KEY"},
            {"molecule_id": "Q1", "rank": 0, "key": "NONEXISTENT_KEY"},
        ],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String},
    )
    out_drift = perturb.run_perturbation_suite(
        [(df, None)],
        bags_df,
        assets,
        cfg,
        perturbations=("clean",),
        ref_issued=bad_ref,
        draws=50,
    )
    assert "SERVE_EVAL_DRIFT" in out_drift["flags"]
    assert out_drift["parity"]["parity_ok"] is False

    partial_pred = pl.DataFrame(
        [{"molecule_id": "Q0", "rank": 0, "key": "K0"}],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String},
    )
    full_ref = pl.DataFrame(
        [
            {"molecule_id": "Q0", "rank": 0, "key": "K0"},
            {"molecule_id": "Q1", "rank": 0, "key": "K1"},
        ],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String},
    )
    p_miss = perturb.compare_issued_parity(partial_pred, full_ref, expected_mols=["Q0", "Q1"])
    assert p_miss["missing_in_pred"] == 1
    assert p_miss["parity_ok"] is False
    sanitized = perturb.json_sanitize({"a": float("nan"), "b": [float("inf"), 1.5]})
    assert json.loads(json.dumps(sanitized, allow_nan=False)) == {"a": None, "b": [None, 1.5]}


def test_removed_keys_for_bags_and_cache_random_access(tmp_path):
    from casmi.core import cache

    struct_p = tmp_path / "structures.parquet"
    pl.DataFrame(
        [
            {"mol_id": 0, "key": "K_C1", "train_ik14s": ["ALT_C1"]},
            {"mol_id": 1, "key": "K_C2", "train_ik14s": ["ALT_C2A", "ALT_C2B"]},
            {"mol_id": 2, "key": "K_C3", "train_ik14s": []},
            {"mol_id": 3, "key": "K_PARTNER", "train_ik14s": ["ALT_C2A"]},
        ],
        schema={"mol_id": pl.UInt32, "key": pl.String, "train_ik14s": pl.List(pl.String)},
    ).write_parquet(struct_p)
    bags = pl.DataFrame(
        [
            {"bag": 0, "mol_id": 0, "molecule_id": "M0", "key": "K_C1", "class": 1},
            {"bag": 1, "mol_id": 1, "molecule_id": "M1", "key": "K_C2", "class": 2},
            {"bag": 2, "mol_id": -1, "molecule_id": "M2", "key": "K_C3", "class": None},
        ]
    )
    all_k = perturb.removed_keys_for_bags(bags, arm="all", struct_path=struct_p)
    assert all_k == {"K_C1", "ALT_C1", "K_C2", "ALT_C2A", "ALT_C2B", "K_PARTNER", "K_C3"}
    cls_k = perturb.removed_keys_for_bags(bags, arm="class", struct_path=struct_p)
    assert cls_k == {"K_C2", "ALT_C2A", "ALT_C2B", "K_PARTNER", "K_C3"}
    assert perturb.removed_keys_for_bags(bags, arm="served", struct_path=struct_p) == set()

    arr_p = tmp_path / "test_mm.npy"
    np.save(arr_p, np.arange(1024, dtype=np.float32))
    mm = np.load(arr_p, mmap_mode="r")
    sliced_view = np.asarray(mm)[10:100]
    cache.random_access(sliced_view)
    assert mm._mmap in cache._RANDOM
    mm._mmap.close()
    cache.random_access(sliced_view)


def test_lb_calibrate_excluding_systems_lofo_and_c3_scale():
    from casmi.pipeline.crossfit import c3_gate, inference, lb_calibrate

    cons = lb_calibrate.tight_probe_constraints()
    rem_w1 = cons.excluding_systems({"release510"}, {"W1/.510/v13"})
    assert rem_w1 is not None
    assert "c2_np_lowlit_upper_0.03" not in rem_w1.labels
    assert "c1_upper_0.22" in rem_w1.labels

    vecs = {
        "a1": [0.8, 0.7, 0.5, 0.4, 0.3, 0.3, 0.4, 0.5, 0.0, 0.0],
        "a2": [0.81, 0.71, 0.51, 0.41, 0.31, 0.31, 0.41, 0.51, 0.0, 0.0],
        "b1": [0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0, 0.0],
        "c1": [0.9, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }
    scores = {"a1": 0.30, "a2": 0.31, "b1": 0.10, "c1": 0.16}
    learned = {"a1": True, "a2": True, "b1": False, "c1": False}
    fams = {"a1": "famA", "a2": "famA", "b1": "famB", "c1": "famC"}
    dt = lb_calibrate.evaluate_discounted_calibration(vecs, scores, learned, families=fams, constraints=cons)
    assert "lofo" in dt and "r2" in dt["lofo"]

    params = c3_gate.PostFusionSpliceParams(protect_slots=2, promote_max=1, promote_tot_margin=5.0, promote_iso_margin=2.0)
    cat_ranked = ["C0", "C1", "C2"]
    sp_default = c3_gate.splice_c3_post_fusion(
        cat_ranked,
        cat_top1_sc=10.0,
        cat_top1_iso=0.0,
        gen_keys=["G0"],
        gen_s1=np.array([1.0]),
        gen_cross=np.array([0.0]),
        gen_iso=np.array([4.0]),
        gen_an=np.array([0.0]),
        w_iso=4.0,
        params=params,
    )
    assert sp_default[0] == "G0"
    sp_no_iso = c3_gate.splice_c3_post_fusion(
        cat_ranked,
        cat_top1_sc=10.0,
        cat_top1_iso=0.0,
        gen_keys=["G0"],
        gen_s1=np.array([1.0]),
        gen_cross=np.array([0.0]),
        gen_iso=np.array([4.0]),
        gen_an=np.array([0.0]),
        w_iso=0.0,
        params=params,
    )
    assert sp_no_iso[0] == "C0"

    df_bag = pl.DataFrame(
        [
            {
                "molecule_id": "M0",
                "precursor_mz": 201.1,
                "adduct": "[M+2H]2+",
                "ionization_mode": "positive",
                "ms2_mzs": [100.0, 150.0],
                "ms2_normalized_intensities": [0.5, 1.0],
            }
        ]
    )
    spec_bag, _ = inference._pack_bag_scans(df_bag, ["[M+H]+", "[M+2H]2+"], max_peaks=32, above_precursor_da=2.0)
    assert hasattr(spec_bag, "charge")
    assert spec_bag.charge.tolist() == [1, 2]

    pw = np.array([lb_calibrate.PROBE_ALIGNED_WEIGHTS[s] for s in lb_calibrate.STRATA], dtype=np.float64)
    assert float(pw.sum()) == pytest.approx(1.0)
    assert np.all(cons.g @ pw <= cons.h + 1e-12)
    pmap = perturb.build_perturbation_map(seed=13)
    assert "noise_floor_test" in pmap
    df_nt = pmap["noise_floor_test"](df_bag)
    assert len(df_nt["ms2_mzs"][0]) == 152

    submit_mod = _load_script("submit_dedup_mod", "kaggle/submit.py")
    with pytest.raises(RuntimeError, match="duplicate canonical metric_key"):
        submit_mod._check_duplicate_metric_keys([("M0", "CC(=O)CC(=O)C;CC(=O)C=C(C)O")])
    assert submit_mod._check_duplicate_metric_keys([("M0", "CCO;CCCO")]) == 0


def test_pack_bag_scans_raw_iso_table_pre_truncation():
    from casmi.core.isotopes import DEFAULT_TOL_DA, DM_C13, DM_C13_2, DM_S34, _extract_scan
    from casmi.pipeline.crossfit import inference

    pmz1 = 300.1234
    mzs1 = [120.0, pmz1, pmz1 + DM_C13, pmz1 + DM_S34, pmz1 + DM_C13_2]
    its1 = [1.0, 0.5, 0.1, 0.04, 0.02]

    pmz2 = 250.25
    mzs2 = [100.0, pmz2, pmz2 + DM_C13 / 2.0, pmz2 + DM_S34 / 2.0]
    its2 = [0.8, 0.4, 0.08, 0.02]

    df = pl.DataFrame(
        [
            {
                "molecule_id": "M0",
                "precursor_mz": pmz1,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": mzs1,
                "ms2_normalized_intensities": its1,
            },
            {
                "molecule_id": "M1",
                "precursor_mz": pmz2,
                "adduct": "[M+2H]2+",
                "ionization_mode": "positive",
                "ms2_mzs": mzs2,
                "ms2_normalized_intensities": its2,
            },
            {
                "molecule_id": "M2",
                "precursor_mz": 200.0,
                "adduct": "[M-H]-",
                "ionization_mode": "negative",
                "ms2_mzs": None,
                "ms2_normalized_intensities": None,
            },
        ]
    )
    adducts = ["[M+H]+", "[M+2H]2+", "[M-H]-"]
    spec, _ = inference._pack_bag_scans(df, adducts, max_peaks=1, above_precursor_da=2.5, shift_pos=False)
    assert spec.raw_iso_table.shape == (3, 6)
    assert spec.raw_iso_table.dtype == np.float32
    assert int(spec.count[0]) == 1
    assert int(spec.count[1]) == 1
    assert int(spec.count[2]) == 0

    exp0 = np.asarray(
        _extract_scan(pmz1, np.asarray(mzs1, np.float64), np.asarray(its1, np.float64), 0, len(mzs1), DEFAULT_TOL_DA, 1),
        dtype=np.float32,
    )
    exp1 = np.asarray(
        _extract_scan(pmz2, np.asarray(mzs2, np.float64), np.asarray(its2, np.float64), 0, len(mzs2), DEFAULT_TOL_DA, 2),
        dtype=np.float32,
    )
    assert np.array_equal(spec.raw_iso_table[0], exp0)
    assert float(spec.raw_iso_table[0, 1]) == pytest.approx(0.2, abs=1e-6)
    assert float(spec.raw_iso_table[0, 2]) == pytest.approx(0.08, abs=1e-6)
    assert float(spec.raw_iso_table[0, 3]) == pytest.approx(0.04, abs=1e-6)
    assert np.array_equal(spec.raw_iso_table[1], exp1)
    assert float(spec.raw_iso_table[1, 1]) == pytest.approx(0.2, abs=1e-6)
    assert float(spec.raw_iso_table[1, 2]) == pytest.approx(0.05, abs=1e-6)
    assert np.all(spec.raw_iso_table[2] == 0.0)

    spec_sh, _ = inference._pack_bag_scans(df, adducts, max_peaks=1, above_precursor_da=2.5, shift_pos=True)
    assert np.allclose(spec_sh.raw_iso_table[0], exp0, atol=1e-6)
    assert np.allclose(spec_sh.raw_iso_table[1], exp1, atol=1e-6)
    assert np.all(spec_sh.raw_iso_table[2] == 0.0)


def test_key_smiles_mismatch_gate_across_bench_perturb_and_scoreboard(tmp_path: Path, monkeypatch):
    from casmi.pipeline.crossfit.inference import PredictionResult

    keto = "CC(=O)CC(=O)C"
    enol = "CC(=O)C=C(C)O"
    mk_taut = str(metric_key(keto))
    assert mk_taut == str(metric_key(enol))
    mk_eth = str(metric_key("CCO"))

    bags = pl.DataFrame(
        [
            {"bag": 0, "molecule_id": "m0", "key": mk_taut, "cluster": 0},
            {"bag": 1, "molecule_id": "m1", "key": mk_eth, "cluster": 1},
        ]
    )
    iss_ok = pl.DataFrame(
        [
            {"molecule_id": "m0", "rank": 0, "key": mk_taut, "smiles": enol},
            {"molecule_id": "m1", "rank": 0, "key": mk_eth, "smiles": "CCO"},
        ],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String, "smiles": pl.String},
    )
    assert bench_f0.count_key_smiles_mismatches(iss_ok) == 0
    rr_ok, flags_ok = bench_f0._judge_against_bags(iss_ok, bags)
    assert flags_ok == []
    assert rr_ok["rr"].to_list() == pytest.approx([1.0, 1.0])

    iss_bad = pl.DataFrame(
        [
            {"molecule_id": "m0", "rank": 0, "key": "WRONGIK14KEY00", "smiles": enol},
            {"molecule_id": "m1", "rank": 0, "key": mk_eth, "smiles": "not_a_valid_smiles"},
        ],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String, "smiles": pl.String},
    )
    assert bench_f0.count_key_smiles_mismatches(iss_bad) == 2
    _, flags_bad = bench_f0._judge_against_bags(iss_bad, bags)
    assert "KEY_SMILES_MISMATCH=2" in flags_bad

    q_df = pl.DataFrame(
        [
            {"molecule_id": "m0", "precursor_mz": 101.06, "adduct": "[M+H]+", "ms2_mzs": [43.02], "ms2_normalized_intensities": [1.0]},
            {"molecule_id": "m1", "precursor_mz": 47.05, "adduct": "[M+H]+", "ms2_mzs": [31.02], "ms2_normalized_intensities": [1.0]},
        ]
    )
    cfg = PipelineConfig(stage1_kind="crossfit")

    def _fake_predict_bad(df_in, assets_in, cfg_in, *, mask=None, strict=True):
        return PredictionResult(
            ranked_smiles={"m0": [enol], "m1": ["CCO"]},
            ranked_keys={"m0": ["WRONGIK14KEY00"], "m1": [mk_eth]},
            report={"n_queries": 2, "n_fallbacks": 0, "elapsed_s": 0.01, "resolved_electron_shift": False},
        )

    monkeypatch.setattr(perturb, "predict_dataframe", _fake_predict_bad)
    out_bad = perturb.run_perturbation_suite(
        [(q_df, None)],
        bags,
        object(),
        cfg,
        perturbations=("clean",),
        draws=20,
    )
    assert out_bad["perturbations"]["clean"]["key_smiles_mismatches"] == 1
    assert "KEY_SMILES_MISMATCH=1" in out_bad["flags"]

    def _fake_predict_ok(df_in, assets_in, cfg_in, *, mask=None, strict=True):
        return PredictionResult(
            ranked_smiles={"m0": [enol], "m1": ["CCO"]},
            ranked_keys={"m0": [mk_taut], "m1": [mk_eth]},
            report={"n_queries": 2, "n_fallbacks": 0, "elapsed_s": 0.01, "resolved_electron_shift": False},
        )

    monkeypatch.setattr(perturb, "predict_dataframe", _fake_predict_ok)
    out_ok = perturb.run_perturbation_suite(
        [(q_df, None)],
        bags,
        object(),
        cfg,
        perturbations=("clean",),
        draws=20,
    )
    assert out_ok["perturbations"]["clean"]["key_smiles_mismatches"] == 0
    assert not any(f.startswith("KEY_SMILES_MISMATCH") for f in out_ok["flags"])

    sb = _load_script("scoreboard_km_test", "scripts/crossfit/scoreboard.py")
    p_cls = tmp_path / "cls.parquet"
    p_all = tmp_path / "all.parquet"
    iss_bad.write_parquet(p_cls)
    iss_ok.write_parquet(p_all)
    sb_flags = sb.audit_issued_files({"panel_issued": {"class": str(p_cls), "all": str(p_all)}}, {"m0", "m1"})
    assert "class:KEY_SMILES_MISMATCH=2" in sb_flags
    assert not any(f.startswith("all:KEY_SMILES_MISMATCH") for f in sb_flags)


def test_isophys_analog_masked_exclusion_and_chem_metric_keys_chunk(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    from casmi.core.chem import metric_keys_chunk
    from casmi.models.isophys import analog as iso_analog
    from casmi.models.isophys import score as iso_score
    from casmi.pipeline.crossfit import inference

    assert inference._metric_keys_chunk is metric_keys_chunk
    assert metric_keys_chunk.__module__ == "casmi.core.chem"
    assert metric_keys_chunk(["CCO", ""]) == [str(metric_key("CCO")), ""]

    h0 = int(iso_analog.hash_ik14_bytes(b"KEYZERO0000000"))
    h1 = int(iso_analog.hash_ik14_bytes(b"KEYONE00000000"))
    idx = iso_analog.AnalogIndex(
        schema=iso_analog.ANALOG_INDEX_SCHEMA,
        mol_id=np.array([10, 20], dtype=np.int64),
        pol=np.array([1, 1], dtype=np.int8),
        adduct_id=np.array([0, 0], dtype=np.int32),
        pmz=np.array([100.0, 100.0], dtype=np.float64),
        mass=np.array([99.0, 99.0], dtype=np.float64),
        ik14_hash=np.array([h0, h1], dtype=np.uint64),
        cluster=np.array([1, 2], dtype=np.int64),
        skel=np.array([11, 22], dtype=np.uint64),
        fp_u64=np.zeros((2, 32), dtype=np.uint64),
        fp_bits=np.array([4, 4], dtype=np.int16),
        ref_mz=np.zeros((2, iso_analog.REF_MAX_PEAKS), dtype=np.float32),
        ref_w=np.zeros((2, iso_analog.REF_MAX_PEAKS), dtype=np.float16),
        wl2_hashes=np.zeros(0, dtype=np.uint64),
        wl2_off=np.array([0, 0, 0], dtype=np.int64),
        pos_indices=np.array([0, 1], dtype=np.int32),
        neg_indices=np.zeros(0, dtype=np.int32),
    )
    rec = SimpleNamespace(
        formula_mass=np.array([100.0], dtype=np.float64),
        atom_feat=np.zeros((0, 4), dtype=np.int64),
        bonds=np.zeros((0, 2), dtype=np.int64),
        bond_feat=np.zeros((0, 2), dtype=np.int64),
    )
    sd = {"charge": np.array([1], dtype=np.int8)}
    nbr = (
        np.array([0, 1], dtype=np.int32),
        np.array([0.85, 0.75], dtype=np.float32),
        np.array([-1, -1], dtype=np.int32),
        np.array([0.0, 0.0], dtype=np.float32),
        0,
    )
    arr_unmasked = iso_score._build_analog_arrays(
        [(0, 0), (1, 0)],
        [rec, rec],
        [sd, sd],
        [["CCO"], ["CCO"]],
        idx,
        {"CCO": nbr},
        m_tmpl=2,
    )
    assert arr_unmasked["tmpl_ref_idx"][0].tolist() == [0, 1]
    assert arr_unmasked["tmpl_ref_idx"][1].tolist() == [0, 1]

    arr_masked = iso_score._build_analog_arrays(
        [(0, 0), (1, 0)],
        [rec, rec],
        [sd, sd],
        [["CCO"], ["CCO"]],
        idx,
        {"CCO": nbr},
        m_tmpl=2,
        excl_ik14_hashes={h0},
        per_bag_excl_ik14_hashes=[None, {h1}],
    )
    assert arr_masked["tmpl_ref_idx"][0].tolist() == [1, -1]
    assert arr_masked["tmpl_ref_idx"][1].tolist() == [-1, -1]

    seen: dict[str, object] = {}

    def _spy_iso(
        model,
        raw_bags,
        iso_smis,
        device,
        analog_index=None,
        excl_ik14_hashes=None,
        per_bag_excl_ik14_hashes=None,
        **kw,
    ):
        seen["analog_index"] = analog_index
        seen["excl_ik14_hashes"] = excl_ik14_hashes
        seen["per_bag_excl_ik14_hashes"] = per_bag_excl_ik14_hashes
        return [{"score": np.zeros(len(sl), dtype=np.float32), "valid": np.ones(len(sl), dtype=np.bool_)} for sl in iso_smis]

    monkeypatch.setattr(iso_score, "score_raw_bags_candidates", _spy_iso)
    monkeypatch.setattr(
        inference,
        "_score_crossfit_candidates",
        lambda *a, **k: (
            np.array([1.0], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            np.array([False], dtype=np.bool_),
            np.array([0], dtype=np.int64),
        ),
    )

    raw_b = b"CCO"
    heap = np.frombuffer(raw_b, dtype=np.uint8)
    off = np.array([0, len(raw_b)], dtype=np.int64)
    cat = SimpleNamespace(
        n=1,
        x=0,
        ident=np.array([0], dtype=np.int64),
        window=lambda m, ppm: (
            np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int64),
        ),
    )
    fake_cf = SimpleNamespace(
        adduct_vocab={"[M+H]+": 0},
        to=lambda d: None,
        query=lambda *a, **k: (torch.zeros((1, 4)), None, None),
    )
    fake_iso = SimpleNamespace(cfg=SimpleNamespace(eval_max_peaks=32, pre_denoise_abc_iso=False))
    assets = inference.InferenceAssets(
        stage1_kind="crossfit",
        device=torch.device("cpu"),
        cat=cat,
        store_smi=(heap, off),
        ext_smi=[],
        crossfit_model=fake_cf,
        adduct_vocab={"[M+H]+": 0},
        isophys_model=fake_iso,
        iso_models=(fake_iso,),
        isophys_analog_index=idx,
    )
    cfg = PipelineConfig(stage1_kind="crossfit", use_isophys=True, w_iso=2.0, hidden_electron_shift="false")
    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "Q0",
                "precursor_mz": 47.05,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [31.02],
                "ms2_normalized_intensities": [1.0],
            }
        ]
    )
    res_key_mask = inference.predict_dataframe(
        q_df,
        assets,
        cfg,
        mask=inference.ReferenceMask(removed_keys={"KEYZERO0000000"}, per_mol_removed_keys={"Q0": {"KEYONE00000000"}}),
        strict=True,
    )
    assert res_key_mask.report["has_isophys_analog"] is True
    assert res_key_mask.report["used_isophys_analog"] is True
    assert seen["analog_index"] is idx
    assert seen["excl_ik14_hashes"] == {h0}
    assert seen["per_bag_excl_ik14_hashes"] == [{h1}]

    seen.clear()
    res_row_mask = inference.predict_dataframe(
        q_df,
        assets,
        cfg,
        mask=inference.ReferenceMask(removed_rows=np.array([0], dtype=np.int64)),
        strict=True,
    )
    assert res_row_mask.report["has_isophys_analog"] is True
    assert res_row_mask.report["used_isophys_analog"] is False
    assert seen["analog_index"] is None

    import casmi.core.chem as core_chem

    def _forbid_disk_cache(*a, **k):
        raise AssertionError("MetricKeys disk cache must not be opened during serving")

    monkeypatch.setattr(core_chem, "MetricKeys", _forbid_disk_cache)
    iso_score._ANALOG_MK_CACHE.clear()
    lookup, gpu_tbls = iso_score._prepare_eval_analog_lookup(idx, [["CCO", "CCCO"]], torch.device("cpu"))
    assert lookup is not None and gpu_tbls is not None
    assert lookup["CCO"][4] == int(iso_analog.hash_ik14_bytes(str(metric_key("CCO")).encode("ascii")))
    assert lookup["CCCO"][4] == int(iso_analog.hash_ik14_bytes(str(metric_key("CCCO")).encode("ascii")))


def test_c3a_mask_provenance_flags_in_judge_and_writer(tmp_path: Path):
    c3_dir = tmp_path / "c3_meta"
    c3_dir.mkdir()
    pl.DataFrame(
        [
            {
                "bag": 0,
                "mol_id": 100,
                "molecule_id": "c3a_0",
                "key": "TRUTH0",
                "cluster": 0,
                "fold": 0,
                "remove_ik14s_fold_disjoint": ["TRUTH0"],
                "remove_db_ik14s_fold_disjoint": ["TRUTH0"],
            }
        ]
    ).write_parquet(c3_dir / "c3a_absent_np_f0_masks.parquet")

    iss_df = pl.DataFrame(
        [{"molecule_id": "c3a_0", "rank": 0, "key": "TRUTH0"}],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String},
    )
    p_unver = c3_dir / "legacy__c3a_fold_disjoint.parquet"
    iss_df.write_parquet(p_unver)
    res_unver = bench_f0.judge_c3_bench(p_unver, "c3a_fold_disjoint", bench_dir=c3_dir, ik14_to_mk={}, draws=20)
    assert "C3_MASK_UNVERIFIED" in res_unver["flags"]

    p_unmasked = c3_dir / "unmasked__c3a_fold_disjoint.parquet"
    iss_df.write_parquet(p_unmasked)
    p_unmasked.with_suffix(".meta.json").write_text(json.dumps({"exclude_gnps_sub": False}), encoding="utf-8")
    res_unmasked = bench_f0.judge_c3_bench(p_unmasked, "c3a_fold_disjoint", bench_dir=c3_dir, ik14_to_mk={}, draws=20)
    assert "C3_GNPS_SUB_UNMASKED" in res_unmasked["flags"]

    mod = _load_script("eval_c3_online_meta_test", "scripts/crossfit/eval_c3_online_bench_f0.py")
    p_clean = c3_dir / "clean__c3a_fold_disjoint.parquet"
    mod.write_issued_if_clean(iss_df, p_clean, {"total_leaks": 0}, "c3a_fold_disjoint", meta={"exclude_gnps_sub": True})
    assert p_clean.with_suffix(".meta.json").is_file()
    res_clean = bench_f0.judge_c3_bench(p_clean, "c3a_fold_disjoint", bench_dir=c3_dir, ik14_to_mk={}, draws=20)
    assert res_clean["flags"] == []


def test_spectral_lib_ext_eval_mask_and_c3_leak_audit(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    from casmi.pipeline.crossfit import catalogue, inference

    smi_msg = "CCO"
    smi_mb = "CCCO"
    smi_coco = "CCCCO"
    mk_msg = str(metric_key(smi_msg))
    mk_mb = str(metric_key(smi_mb))
    mk_coco = str(metric_key(smi_coco))

    ext_df = pl.DataFrame(
        [
            {"metric_key": mk_msg, "ik14": "RAWIK14MSG0001", "smiles": smi_msg, "formula": "C2H6O", "charge": 0, "primary_source": "massspecgym_15"},
            {"metric_key": mk_mb, "ik14": mk_mb, "smiles": smi_mb, "formula": "C3H8O", "charge": 0, "primary_source": "massbank_2026"},
            {"metric_key": mk_coco, "ik14": mk_coco, "smiles": smi_coco, "formula": "C4H10O", "charge": 0, "primary_source": "coconut_2026"},
        ]
    )
    cat_dir = tmp_path / "cat_v2_mock"
    cat_dir.mkdir()
    ext_df.write_parquet(cat_dir / "ext.parquet")
    spec_keys = catalogue.spectral_lib_ext_keys(cat_dir)
    assert spec_keys == {mk_msg, mk_mb}
    assert mk_coco not in spec_keys

    cat = SimpleNamespace(
        n=10,
        x=3,
        ext=ext_df,
        ext_ok=np.array([True, True, True], dtype=np.bool_),
        ident=np.arange(10, dtype=np.int64),
        window=lambda m, ppm: (
            np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([3], dtype=np.int64),
        ),
    )
    k2r, r2k = inference._build_spectral_ext_index(cat)
    assert k2r[mk_msg] == (0,)
    assert k2r["RAWIK14MSG0001"] == (0,)
    assert k2r[mk_mb] == (1,)
    assert mk_coco not in k2r
    assert r2k == {0: frozenset({mk_msg, "RAWIK14MSG0001"}), 1: frozenset({mk_mb})}

    with inference._masked_spectral_ext_ok(cat, None, k2r) as n_m:
        assert n_m == 0
        assert cat.ext_ok.tolist() == [True, True, True]

    with inference._masked_spectral_ext_ok(cat, {"RAWIK14MSG0001", mk_coco}, k2r) as n_m:
        assert n_m == 1
        assert cat.ext_ok.tolist() == [False, True, True]
        fake_assets = SimpleNamespace(cat=cat)
        ext_km = {mk_msg: 0, mk_mb: 1, mk_coco: 2}
        assert inference._lookup_catalogue_row_for_smiles(smi_msg, mk_msg, 46.04, fake_assets, PipelineConfig(), ext_km) == -1
        assert inference._lookup_catalogue_row_for_smiles(smi_mb, mk_mb, 60.06, fake_assets, PipelineConfig(), ext_km) == 11
        assert inference._lookup_catalogue_row_for_smiles(smi_coco, mk_coco, 74.07, fake_assets, PipelineConfig(), ext_km) == 12
    assert cat.ext_ok.tolist() == [True, True, True]

    with pytest.raises(RuntimeError), inference._masked_spectral_ext_ok(cat, {mk_mb}, k2r) as n_m:
        assert n_m == 1
        assert cat.ext_ok.tolist() == [True, False, True]
        raise RuntimeError("boom")
    assert cat.ext_ok.tolist() == [True, True, True]

    ext_v3_df = pl.DataFrame(
        [
            {"metric_key": mk_msg, "ik14": mk_msg, "smiles": smi_msg, "formula": "C2H6O", "charge": 0, "primary_source": "library_open_v2"},
            {"metric_key": mk_coco, "ik14": mk_coco, "smiles": smi_coco, "formula": "C4H10O", "charge": 0, "primary_source": "coconut_2026_11"},
        ]
    )
    cat_v3 = SimpleNamespace(n=10, x=2, ext=ext_v3_df, ext_ok=np.array([True, True], dtype=np.bool_))
    k2r_v3, _ = inference._build_spectral_ext_index(cat_v3)
    assert mk_msg in k2r_v3
    assert mk_coco not in k2r_v3

    def _fake_cf_score(_m, _p, _q, _mt, _cat, s_rows, e_rows, *_a):
        n_e = len(e_rows)
        return (
            np.arange(n_e, 0, -1, dtype=np.float64),
            np.zeros(n_e, dtype=np.float64),
            np.ones(n_e, dtype=np.bool_),
            e_rows.astype(np.int64),
        )

    monkeypatch.setattr(inference, "_score_crossfit_candidates", _fake_cf_score)
    fake_cf = SimpleNamespace(
        adduct_vocab={"[M+H]+": 0},
        to=lambda d: None,
        query=lambda *a, **k: (torch.zeros((1, 4)), None, None),
    )
    assets = inference.InferenceAssets(
        stage1_kind="crossfit",
        device=torch.device("cpu"),
        cat=cat,
        store_smi=None,
        ext_smi=[smi_msg, smi_mb, smi_coco],
        ext_keys=[mk_msg, mk_mb, mk_coco],
        crossfit_model=fake_cf,
        adduct_vocab={"[M+H]+": 0},
    )
    cfg = PipelineConfig(stage1_kind="crossfit", use_isophys=False, hidden_electron_shift="false")
    q_df = pl.DataFrame(
        [
            {"molecule_id": "Q0", "precursor_mz": 47.05, "adduct": "[M+H]+", "ionization_mode": "positive", "ms2_mzs": [31.02], "ms2_normalized_intensities": [1.0]},
            {"molecule_id": "Q1", "precursor_mz": 61.06, "adduct": "[M+H]+", "ionization_mode": "positive", "ms2_mzs": [43.02], "ms2_normalized_intensities": [1.0]},
        ]
    )

    res_unmasked = inference.predict_dataframe(q_df, assets, cfg, mask=None, strict=True)
    assert res_unmasked.report["masked_spectral_ext_rows"] == 0
    assert mk_msg in res_unmasked.ranked_keys["Q0"]
    assert mk_mb in res_unmasked.ranked_keys["Q0"]
    assert mk_coco in res_unmasked.ranked_keys["Q0"]

    res_batch = inference.predict_dataframe(
        q_df,
        assets,
        cfg,
        mask=inference.ReferenceMask(removed_keys={mk_msg, mk_coco}),
        strict=True,
    )
    assert res_batch.report["masked_spectral_ext_rows"] == 1
    assert mk_msg not in res_batch.ranked_keys["Q0"]
    assert mk_mb in res_batch.ranked_keys["Q0"]
    assert mk_coco in res_batch.ranked_keys["Q0"]
    assert cat.ext_ok.tolist() == [True, True, True]

    res_per_mol = inference.predict_dataframe(
        q_df,
        assets,
        cfg,
        mask=inference.ReferenceMask(per_mol_removed_keys={"Q0": {mk_msg}, "Q1": {mk_mb, mk_coco}}),
        strict=True,
    )
    assert res_per_mol.report["masked_spectral_ext_rows"] == 2
    assert mk_msg not in res_per_mol.ranked_keys["Q0"]
    assert mk_mb in res_per_mol.ranked_keys["Q0"]
    assert mk_mb not in res_per_mol.ranked_keys["Q1"]
    assert mk_msg in res_per_mol.ranked_keys["Q1"]
    assert mk_coco in res_per_mol.ranked_keys["Q1"]

    res_row_only = inference.predict_dataframe(
        q_df,
        assets,
        cfg,
        mask=inference.ReferenceMask(removed_rows=np.array([0], dtype=np.int64)),
        strict=True,
    )
    assert res_row_only.report["masked_spectral_ext_rows"] == 2
    assert mk_msg not in res_row_only.ranked_keys["Q0"]
    assert mk_mb not in res_row_only.ranked_keys["Q0"]
    assert mk_coco in res_row_only.ranked_keys["Q0"]
    assert cat.ext_ok.tolist() == [True, True, True]

    c3_dir = tmp_path / "c3_spec_leak"
    c3_dir.mkdir()
    c3_rows = [
        {"bag": 0, "mol_id": 100, "molecule_id": "c3a_0", "key": mk_msg, "cluster": 0, "fold": 0, "remove_ik14s_fold_disjoint": [mk_msg], "remove_db_ik14s_fold_disjoint": [mk_msg]},
        {"bag": 1, "mol_id": 101, "molecule_id": "c3a_1", "key": mk_mb, "cluster": 1, "fold": 0, "remove_ik14s_fold_disjoint": [mk_mb], "remove_db_ik14s_fold_disjoint": [mk_mb]},
        {"bag": 2, "mol_id": 102, "molecule_id": "c3a_2", "key": "SPECKEY0000003", "cluster": 2, "fold": 0, "remove_ik14s_fold_disjoint": ["SPECKEY0000003"], "remove_db_ik14s_fold_disjoint": ["SPECKEY0000003"]},
        {"bag": 3, "mol_id": 103, "molecule_id": "c3a_3", "key": "SPECKEY0000004", "cluster": 3, "fold": 0, "remove_ik14s_fold_disjoint": ["SPECKEY0000004"], "remove_db_ik14s_fold_disjoint": ["SPECKEY0000004"]},
    ]
    for j in range(4, 34):
        k_ns = f"NONSPEC0000{j:03d}"
        c3_rows.append(
            {"bag": j, "mol_id": 100 + j, "molecule_id": f"c3a_{j}", "key": k_ns, "cluster": j, "fold": 0, "remove_ik14s_fold_disjoint": [k_ns], "remove_db_ik14s_fold_disjoint": [k_ns]}
        )
    c3_bags = pl.DataFrame(c3_rows)
    c3_bags.write_parquet(c3_dir / "c3a_absent_np_f0_masks.parquet")
    spec_keys_big = {mk_msg, mk_mb, "SPECKEY0000003", "SPECKEY0000004"}

    iss_leak = pl.DataFrame(
        [
            {"molecule_id": "c3a_0", "rank": 0, "key": mk_msg, "smiles": ""},
            {"molecule_id": "c3a_1", "rank": 0, "key": mk_mb, "smiles": ""},
            {"molecule_id": "c3a_2", "rank": 0, "key": "SPECKEY0000003", "smiles": ""},
            *[
                {"molecule_id": f"c3a_{j}", "rank": 0, "key": mk_coco, "smiles": smi_coco}
                for j in range(3, 34)
            ],
        ],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String, "smiles": pl.String},
    )
    res_leak = bench_f0.judge_c3_bench(
        iss_leak,
        "c3a_fold_disjoint",
        bench_dir=c3_dir,
        ik14_to_mk={},
        spec_ext_keys=spec_keys_big,
        draws=20,
    )
    assert any(f.startswith("C3_SPEC_EXT_LEAK=3/4(") for f in res_leak["flags"])

    iss_clean_c3 = pl.DataFrame(
        [
            {"molecule_id": "c3a_0", "rank": 0, "key": mk_msg, "smiles": smi_msg},
            {"molecule_id": "c3a_1", "rank": 0, "key": mk_mb, "smiles": smi_mb},
            {"molecule_id": "c3a_2", "rank": 0, "key": mk_coco, "smiles": smi_coco},
            {"molecule_id": "c3a_3", "rank": 0, "key": mk_coco, "smiles": smi_coco},
            *[
                {"molecule_id": f"c3a_{j}", "rank": 0, "key": f"NONSPEC0000{j:03d}" if j < 19 else mk_coco, "smiles": ""}
                for j in range(4, 34)
            ],
        ],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String, "smiles": pl.String},
    )
    res_clean_c3 = bench_f0.judge_c3_bench(
        iss_clean_c3,
        "c3a_fold_disjoint",
        bench_dir=c3_dir,
        ik14_to_mk={},
        spec_ext_keys=spec_keys_big,
        draws=20,
    )
    assert not any(f.startswith("C3_SPEC_EXT_LEAK") for f in res_clean_c3["flags"])

    sb = _load_script("scoreboard_spec_leak_test", "scripts/crossfit/scoreboard.py")
    p_cls = tmp_path / "cls_leak.parquet"
    p_all = tmp_path / "all_clean.parquet"
    iss_leak.write_parquet(p_cls)
    iss_clean_c3.write_parquet(p_all)
    sb_flags = sb.audit_issued_files(
        {"panel_issued": {"class": str(p_cls), "all": str(p_all)}},
        {f"c3a_{j}" for j in range(34)},
        c3_bags=c3_bags,
        spec_ext_keys=spec_keys_big,
    )
    assert any(f.startswith("class:C3_SPEC_EXT_LEAK=3/4(") for f in sb_flags)
    assert not any(f.startswith("all:C3_SPEC_EXT_LEAK") for f in sb_flags)


def test_lists_structure_db_ext_ok_and_eval_panel1012(tmp_path: Path, monkeypatch):
    import os
    from types import SimpleNamespace

    from casmi.pipeline.crossfit import lists
    from casmi.pipeline.crossfit.inference import PredictionResult

    ext_df = pl.DataFrame(
        [
            {"metric_key": "K_COCO", "primary_source": "coconut_2026"},
            {"metric_key": "K_MSG", "primary_source": "massspecgym_15"},
            {"metric_key": "K_LIB", "primary_source": "library_open_v2"},
            {"metric_key": "K_COCO11", "primary_source": "coconut_2026_11"},
        ]
    )
    fake_cat = SimpleNamespace(x=4, ext=ext_df, ext_ok=np.array([True, True, True, True], dtype=np.bool_))
    assert lists._structure_db_ext_ok(fake_cat).tolist() == [True, False, False, True]

    mod = _load_script("eval_panel1012_test", "scripts/crossfit/eval_panel1012_f0.py")
    mk_a = str(metric_key("CCO"))
    mk_b = str(metric_key("CCCO"))
    mk_c = str(metric_key("CCCCO"))

    ev_path = tmp_path / "evalsets.parquet"
    pl.DataFrame(
        [
            {"evalset": "panel_1012", "qid": "w1:1", "mol_id": 1, "key": mk_a, "cell": "np", "is_np": True, "instrument": "timstof", "cls": "C1", "spec_ids": [0, 5], "spec_rows": [0, 5], "n_spectra": 2, "subset": "", "family": "famA", "fold": 0, "absent": False},
            {"evalset": "panel_1012", "qid": "w1:2", "mol_id": 2, "key": mk_b, "cell": "np", "is_np": True, "instrument": "orbitrap", "cls": "C2", "spec_ids": [2], "spec_rows": [2], "n_spectra": 1, "subset": "", "family": "famB", "fold": 0, "absent": False},
            {"evalset": "panel_1012", "qid": "w1:3", "mol_id": 3, "key": mk_c, "cell": "np", "is_np": True, "instrument": "timstof", "cls": "C3", "spec_ids": [3], "spec_rows": [3], "n_spectra": 1, "subset": "masked_c3", "family": "famC", "fold": 0, "absent": True},
        ]
    ).write_parquet(ev_path)

    meta_path = tmp_path / "panel_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "slices_uids": {
                    "c2_no_c3_queries": ["w1:1", "w1:2"],
                    "strict_db_c2": ["w1:1", "w1:2"],
                    "c1_48q": ["w1:1"],
                    "timstof_np_250": ["w1:1"],
                },
                "c3_slices_uids": {"combined_c3": ["w1:3"]},
            }
        ),
        encoding="utf-8",
    )

    train_path = tmp_path / "train.parquet"
    pl.DataFrame(
        [
            {"ms2_mzs": [31.0], "ms2_normalized_intensities": [1.0], "base_peak_intensity": 100.0, "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "timsTOF", "precursor_mz": 47.05, "collision_energy_orig": "20", "collision_energy_ev": 20.0, "collision_energy_orig_units": "eV", "inchikey14": mk_a},
            {"ms2_mzs": [31.0], "ms2_normalized_intensities": [1.0], "base_peak_intensity": 100.0, "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "Orbitrap", "precursor_mz": 47.05, "collision_energy_orig": "20", "collision_energy_ev": 20.0, "collision_energy_orig_units": "eV", "inchikey14": mk_a},
            {"ms2_mzs": [43.0], "ms2_normalized_intensities": [1.0], "base_peak_intensity": 100.0, "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "Orbitrap", "precursor_mz": 61.06, "collision_energy_orig": "20", "collision_energy_ev": 20.0, "collision_energy_orig_units": "eV", "inchikey14": mk_b},
            {"ms2_mzs": [55.0], "ms2_normalized_intensities": [1.0], "base_peak_intensity": 100.0, "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "timsTOF", "precursor_mz": 75.08, "collision_energy_orig": "20", "collision_energy_ev": 20.0, "collision_energy_orig_units": "eV", "inchikey14": mk_c},
            {"ms2_mzs": [43.0], "ms2_normalized_intensities": [1.0], "base_peak_intensity": 100.0, "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "qTof", "precursor_mz": 61.06, "collision_energy_orig": "20", "collision_energy_ev": 20.0, "collision_energy_orig_units": "eV", "inchikey14": "ALIASKEYB00000"},
            {"ms2_mzs": [31.0], "ms2_normalized_intensities": [1.0], "base_peak_intensity": 100.0, "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "LC-ESI-QTOF", "precursor_mz": 47.05, "collision_energy_orig": "20", "collision_energy_ev": 20.0, "collision_energy_orig_units": "eV", "inchikey14": mk_a},
            {"ms2_mzs": [31.0], "ms2_normalized_intensities": [1.0], "base_peak_intensity": 100.0, "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "qTof", "precursor_mz": 47.05, "collision_energy_orig": "20", "collision_energy_ev": 20.0, "collision_energy_orig_units": "eV", "inchikey14": mk_a},
            {"ms2_mzs": [31.0], "ms2_normalized_intensities": [1.0], "base_peak_intensity": 100.0, "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "", "precursor_mz": 47.05, "collision_energy_orig": "20", "collision_energy_ev": 20.0, "collision_energy_orig_units": "eV", "inchikey14": mk_a},
        ]
    ).write_parquet(train_path)

    struct_path = tmp_path / "structures.parquet"
    pl.DataFrame(
        [
            {"mol_id": 1, "key": mk_a, "train_ik14s": [mk_a]},
            {"mol_id": 2, "key": mk_b, "train_ik14s": [mk_b, "ALIASKEYB00000"]},
        ],
        schema={"mol_id": pl.UInt32, "key": pl.String, "train_ik14s": pl.List(pl.String)},
    ).write_parquet(struct_path)

    batches, bags_df, slices_map = mod.load_panel1012_queries(
        fold=0,
        evalsets_path=ev_path,
        panel_meta_path=meta_path,
        train_path=train_path,
        struct_path=struct_path,
    )
    assert bags_df["qid"].to_list() == ["w1:1", "w1:2"]
    assert len(batches) == 2
    b_map = {name: (df_b, m_b) for name, df_b, m_b in batches}
    assert b_map["c1_48q"][1].removed_rows.tolist() == [0, 5, 6, 7]
    assert b_map["c1_48q"][1].removed_keys is None
    assert b_map["c2_pool"][1].removed_rows.tolist() == [2, 4]
    assert b_map["c2_pool"][1].removed_keys == {mk_b, "ALIASKEYB00000"}

    scores_dir = tmp_path / "scores"
    scores_dir.mkdir()
    pl.DataFrame(
        [
            {"evalset": "panel_1012", "qid": "w1:1", "score": 1.0, "writer_exposure": "structure", "top1": True},
            {"evalset": "panel_1012", "qid": "w1:2", "score": 0.5, "writer_exposure": "unseen", "top1": False},
        ]
    ).write_parquet(scores_dir / "panel_1012__v13_shipped_raw_mass_emulated.parquet")
    pl.DataFrame(
        [
            {"evalset": "panel_1012", "qid": "w1:1", "score": 1.0, "writer_exposure": "structure", "top1": True},
            {"evalset": "panel_1012", "qid": "w1:2", "score": 0.25, "writer_exposure": "unseen", "top1": False},
        ]
    ).write_parquet(scores_dir / "panel_1012__v13_nowrites_raw_mass_emulated.parquet")
    pl.DataFrame(
        [
            {"evalset": "panel_1012", "qid": "w1:1", "score": 0.5, "top1": False},
            {"evalset": "panel_1012", "qid": "w1:2", "score": 0.5, "top1": False},
        ]
    ).write_parquet(scores_dir / "panel_1012__v32.parquet")

    issued = pl.DataFrame(
        [
            {"molecule_id": "w1:1", "rank": 0, "key": mk_a, "smiles": "CCO"},
            {"molecule_id": "w1:2", "rank": 0, "key": mk_b, "smiles": "CCCO"},
        ],
        schema={"molecule_id": pl.String, "rank": pl.Int32, "key": pl.String, "smiles": pl.String},
    )
    summary = mod.judge_panel1012(issued, bags_df, slices_map, scores_dir=scores_dir, draws=50)
    assert summary["flags"] == []
    assert summary["overall"]["rr"] == pytest.approx(1.0)
    assert summary["slices"]["strict_db_c2"]["vs_v13_nowr"]["delta"] == pytest.approx(0.375)
    assert summary["slices"]["pure_c2_strict"]["vs_v13_ship"]["delta"] == pytest.approx(0.5)
    table_txt = mod.format_panel1012_table(summary)
    assert "strict_db_c2" in table_txt
    assert "pure_c2_strict" in table_txt

    bundle = tmp_path / "bundle"
    (bundle / "artifacts").mkdir(parents=True)
    PipelineConfig(alpha_prior=0.5, prior_margin_scale=0.1, use_c3=True).save(
        bundle / "artifacts" / "pipeline_config.json"
    )
    seen_cli: dict[str, object] = {}

    def _fake_load_assets(b_root, s_root, cfg_in, *, device_name="auto", strict=True):
        seen_cli["device_name"] = device_name
        seen_cli["alpha_prior"] = cfg_in.alpha_prior
        seen_cli["prior_margin_scale"] = cfg_in.prior_margin_scale
        seen_cli["use_c3"] = cfg_in.use_c3
        return SimpleNamespace()

    def _fake_predict(df_b, assets_in, cfg_in, *, mask=None, strict=True):
        mids = sorted(df_b["molecule_id"].unique().to_list())
        rk = {m: ([mk_a] if m == "w1:1" else [mk_b]) for m in mids}
        rs = {m: (["CCO"] if m == "w1:1" else ["CCCO"]) for m in mids}
        return PredictionResult(ranked_smiles=rs, ranked_keys=rk, report={"n_queries": len(mids)})

    monkeypatch.delenv("CASMI_FORCE_FP16", raising=False)
    monkeypatch.setattr(mod, "EVALSETS_PATH", ev_path)
    monkeypatch.setattr(mod, "PANEL_META_PATH", meta_path)
    monkeypatch.setattr(mod, "V13_SCORES_DIR", scores_dir)
    monkeypatch.setattr(mod.panel, "TRAIN", train_path)
    monkeypatch.setattr(
        mod,
        "load_panel1012_queries",
        lambda fold=0, strict_db_only=True, limit=None: (batches, bags_df, slices_map),
    )
    monkeypatch.setattr(mod.InferenceAssets, "load", staticmethod(_fake_load_assets))
    monkeypatch.setattr(mod, "predict_dataframe", _fake_predict)
    monkeypatch.setattr(
        mod,
        "judge_panel1012",
        lambda iss, b, sm, draws=1000: summary,
    )
    out_dir = tmp_path / "out_p1012"
    mod.main(
        [
            "--bundle",
            str(bundle),
            "--static-root",
            str(tmp_path),
            "--tag",
            "smoke_t",
            "--zero-prior",
            "--force-fp16",
            "--limit",
            "2",
            "--draws",
            "20",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert os.environ.get("CASMI_FORCE_FP16") == "1"
    assert seen_cli == {"device_name": "auto", "alpha_prior": 0.0, "prior_margin_scale": 0.0, "use_c3": False}
    out_json = out_dir / "_smoke" / "smoke_t__f0_zp_fp16.json"
    assert out_json.is_file()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["limit"] == 2
    assert parsed["zero_prior"] is True
    assert parsed["force_fp16"] is True


def test_audit_bundle_fold_catches_all_artifact_mismatches(tmp_path: Path):
    bundle = tmp_path / "b_fold"
    art = bundle / "artifacts"
    (art / "analog_neural_bank").mkdir(parents=True)

    (art / "prior_f0.json").write_text(json.dumps({"held": -1}), encoding="utf-8")
    (art / "c1_gate.json").write_text(json.dumps({"held_fold": 0}), encoding="utf-8")
    (art / "analog_neural_bank/manifest.json").write_text(json.dumps({"held_fold": 0}), encoding="utf-8")
    torch.save({"config": {"held": 0}}, art / "bag_f0.pt")
    torch.save({"held": 1}, art / "iso_f1.pt")

    cfg = PipelineConfig(
        stage1_kind="bag",
        bag_ckpts=("bag_f0.pt",),
        use_isophys=True,
        iso_ckpts=("iso_f1.pt",),
        use_c1_gate=True,
        use_analog=True,
        alpha_prior=0.25,
    )

    issues_f0 = bench_f0.audit_bundle_fold(bundle, 0, cfg=cfg)
    assert any(x.startswith("PRIOR_FOLD_MISMATCH:prior_f0.json:held=-1:want=0") for x in issues_f0)
    assert any(x.startswith("ISO_CKPT_FOLD_MISMATCH:iso_f1.pt:held=1:want=0") for x in issues_f0)
    assert not any("BAG_CKPT_FOLD_MISMATCH" in x for x in issues_f0)
    assert not any("C1_GATE_FOLD_MISMATCH" in x for x in issues_f0)
    assert not any("ANALOG_BANK_FOLD_MISMATCH" in x for x in issues_f0)

    with pytest.raises(ValueError, match="bundle fold audit failed"):
        bench_f0.enforce_bundle_fold(bundle, 0, cfg=cfg, allow_mismatch=False)
    allowed = bench_f0.enforce_bundle_fold(bundle, 0, cfg=cfg, allow_mismatch=True)
    assert allowed == issues_f0

    (art / "prior_f0.json").write_text(json.dumps({"held": 0}), encoding="utf-8")
    torch.save({"held": 0}, art / "iso_f1.pt")
    assert bench_f0.audit_bundle_fold(bundle, 0, cfg=cfg) == []

    issues_f1 = bench_f0.audit_bundle_fold(bundle, 1, cfg=cfg)
    assert len(issues_f1) == 5

    cfg_zp = PipelineConfig(stage1_kind="bag", bag_ckpts=("bag_f0.pt",), use_c1_gate=False, use_analog=False, alpha_prior=0.0)
    (art / "prior_f0.json").write_text(json.dumps({"held": -1}), encoding="utf-8")
    (art / "analog_neural_bank/manifest.json").write_text(json.dumps({"held_fold": 1}), encoding="utf-8")
    assert bench_f0.audit_bundle_fold(bundle, 0, cfg=cfg_zp) == []

    torch.save({"recipe": {"held": [0]}}, art / "c3_writer.pt")
    cfg_c3 = PipelineConfig(
        stage1_kind="bag",
        bag_ckpts=("bag_f0.pt",),
        use_c1_gate=False,
        use_analog=False,
        alpha_prior=0.0,
        use_c3=True,
        c3_mode="online",
        c3_writer_ckpt="c3_writer.pt",
    )
    assert bench_f0.audit_bundle_fold(bundle, 0, cfg=cfg_c3) == []
    issues_wr = bench_f0.audit_bundle_fold(bundle, 1, cfg=cfg_c3)
    assert any(x.startswith("WRITER_CKPT_FOLD_MISMATCH:c3_writer.pt:held=0:want=1") for x in issues_wr)


def test_scoreboard_discover_panel1012_runs(tmp_path: Path):
    sb = _load_script("scoreboard_p1012_test", "scripts/crossfit/scoreboard.py")
    d_ok = {
        "tag": "cand_a",
        "fold": 0,
        "zero_prior": False,
        "force_fp16": True,
        "limit": None,
        "flags": [],
        "slices": {
            "strict_db_c2": {
                "n": 109,
                "rr": 0.8177,
                "top1": 0.743,
                "hit25": 0.945,
                "vs_v13_nowr": {"delta": 0.0010},
                "vs_v13_ship": {"delta": -0.0074},
                "vs_v32": {"delta": 0.0},
            },
            "pure_c2_strict": {"rr": 0.7983},
            "e180_clean": {"rr": 0.8944},
            "writer_unexposed_pub": {"rr": 0.6839},
            "timstof_np_250": {"rr": 0.9157},
            "c1_48q": {"rr": 0.9615},
        },
    }
    (tmp_path / "cand_a__f0_fp16.json").write_text(json.dumps(d_ok), encoding="utf-8")
    (tmp_path / "cand_smoke__f0.json").write_text(json.dumps({**d_ok, "tag": "sm", "limit": 5}), encoding="utf-8")
    (tmp_path / "cand_f1__f1.json").write_text(json.dumps({**d_ok, "tag": "f1", "fold": 1}), encoding="utf-8")

    rows = sb._discover_panel1012_runs(fold=0, root_dir=tmp_path)
    assert len(rows) == 1
    assert rows[0]["name"] == "cand_a[fp16]"
    assert rows[0]["strict_rr"] == pytest.approx(0.8177)
    assert rows[0]["d_v13nw"] == pytest.approx(0.0010)
    assert rows[0]["e180"] == pytest.approx(0.8944)


def test_audit_bundle_fold_catches_iso_analog_s2v6_and_c3_gate(tmp_path: Path):
    bundle = tmp_path / "b_deep"
    art = bundle / "artifacts"
    ia_dir = art / "isophys_analog_idx.mmap"
    ia_dir.mkdir(parents=True)

    folds_df = pl.DataFrame(
        {
            "mol_id": [10, 20, 30, 40],
            "fold": [0, 1, 2, 2],
            "buffer": [0, 0, 1, 2],
        },
        schema={"mol_id": pl.Int64, "fold": pl.Int8, "buffer": pl.UInt8},
    )

    np.save(ia_dir / "mol_id.npy", np.array([-1, 10, 30, 40], dtype=np.int32))
    (art / "c3_gate.json").write_text(json.dumps({"held_fold": 1}), encoding="utf-8")
    torch.save({"info": {"outer_held": 1, "target_fold": 0}}, art / "s2v6_ranker.pt")

    cfg = PipelineConfig(
        stage1_kind="bag",
        bag_ckpts=(),
        use_isophys=True,
        iso_ckpts=(),
        use_c1_gate=False,
        use_analog=False,
        alpha_prior=0.0,
        use_c3=True,
        c3_mode="online",
        s2v6_ckpt="s2v6_ranker.pt",
    )

    issues_f0 = bench_f0.audit_bundle_fold(bundle, 0, cfg=cfg, folds_df=folds_df)
    assert any(x.startswith("ISO_ANALOG_IDX_FOLD_LEAK:isophys_analog_idx.mmap:leaked=2:want=0") for x in issues_f0)
    assert any(x.startswith("C3_GATE_FOLD_MISMATCH:c3_gate.json:held=1:want=0") for x in issues_f0)
    assert any(x.startswith("S2V6_CKPT_FOLD_MISMATCH:s2v6_ranker.pt:held=1:want=0") for x in issues_f0)
    assert any(x.startswith("S2V6_CKPT_TARGET_LEAK:s2v6_ranker.pt:target=0:want=0") for x in issues_f0)

    np.save(ia_dir / "mol_id.npy", np.array([-1, 20, 40], dtype=np.int32))
    (art / "c3_gate.json").write_text(json.dumps({"held_fold": 0}), encoding="utf-8")
    torch.save({"info": {"outer_held": 0, "target_fold": 1}}, art / "s2v6_ranker.pt")
    assert bench_f0.audit_bundle_fold(bundle, 0, cfg=cfg, folds_df=folds_df) == []

    (ia_dir / "mol_id.npy").unlink()
    np.savez(art / "isophys_analog_idx.npz", mol_id=np.array([-1, 30], dtype=np.int32))
    issues_npz = bench_f0.audit_bundle_fold(bundle, 0, cfg=cfg, folds_df=folds_df)
    assert any(x.startswith("ISO_ANALOG_IDX_FOLD_LEAK:isophys_analog_idx.npz:leaked=1:want=0") for x in issues_npz)

    (art / "isophys_analog_idx.npz").unlink()
    torch.save({"config": {"held": 0, "held_extra": [1]}}, art / "bag_multi.pt")
    torch.save({"info": {"outer_held": 0, "target_fold": 1}}, art / "s2v6_a.pt")
    torch.save({"info": {"outer_held": 2, "target_fold": 1}}, art / "s2v6_b.pt")
    (art / "c3_trigger_gate.json").write_text(json.dumps({"held_fold": 2}), encoding="utf-8")
    cfg_m = PipelineConfig(
        stage1_kind="bag",
        bag_ckpts=("bag_multi.pt",),
        use_isophys=False,
        use_c1_gate=False,
        use_analog=False,
        alpha_prior=0.0,
        use_c3=True,
        c3_mode="static",
        s2v6_ckpts=("s2v6_a.pt", "s2v6_b.pt"),
    )
    issues_m0 = bench_f0.audit_bundle_fold(bundle, 0, cfg=cfg_m, folds_df=folds_df)
    assert not any("BAG_CKPT_FOLD_MISMATCH" in x for x in issues_m0)
    assert any("S2V6_CKPT_FOLD_MISMATCH:s2v6_b.pt" in x for x in issues_m0)
    assert any("C3_GATE_FOLD_MISMATCH:c3_trigger_gate.json" in x for x in issues_m0)
    issues_m1 = bench_f0.audit_bundle_fold(bundle, 1, cfg=cfg_m, folds_df=folds_df)
    assert not any("BAG_CKPT_FOLD_MISMATCH" in x for x in issues_m1)
    issues_m2 = bench_f0.audit_bundle_fold(bundle, 2, cfg=cfg_m, folds_df=folds_df)
    assert any("BAG_CKPT_FOLD_MISMATCH:bag_multi.pt" in x for x in issues_m2)


def test_analog_only_open_ext_mutual_exclusion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bundle, static, base_cfg = _build_synthetic_bundle_and_static(tmp_path)
    tr_p = static / "train.parquet"
    pl.DataFrame(
        {
            "inchikey14": ["AAAAAAAAAAAAAA"],
            "normalized_smiles": ["CCO"],
            "molecular_formula": ["C2H6O"],
            "ionization_mode": ["positive"],
            "instrument_type": ["Orbitrap"],
            "adduct": ["[M+H]+"],
            "precursor_mz": [47.049141],
            "ms2_mzs": [[29.01, 45.03]],
            "ms2_normalized_intensities": [[0.5, 1.0]],
        }
    ).write_parquet(tr_p)
    empty_ext = pl.DataFrame(
        {
            "metric_key": [],
            "inchikey14": [],
            "normalized_smiles": [],
            "mass": [],
            "ionization_mode": [],
            "adduct": [],
            "precursor_mz": [],
            "ms2_mzs": [],
            "ms2_normalized_intensities": [],
        },
        schema={
            "metric_key": pl.String,
            "inchikey14": pl.String,
            "normalized_smiles": pl.String,
            "mass": pl.Float64,
            "ionization_mode": pl.String,
            "adduct": pl.String,
            "precursor_mz": pl.Float64,
            "ms2_mzs": pl.List(pl.Float64),
            "ms2_normalized_intensities": pl.List(pl.Float64),
        },
    )
    empty_ext.write_parquet(static / "open_ext_v4_ms2_hr.parquet")
    empty_ext.write_parquet(static / "open_ext_netnew_ms2_hr.parquet")
    empty_ext.write_parquet(static / "open_ext_wave2_ms2_hr.parquet")

    seen: dict[str, list[str]] = {}

    class _DummyAnalog:
        n_ext_reps = 1

        def __init__(self, _train, **kw):
            seen["extra"] = [Path(p).name for p in (kw.get("extra_ms2_parquets") or ())]

    import casmi.pipeline.crossfit.analog_engine as an_mod

    monkeypatch.setattr(an_mod, "AnalogIndex", _DummyAnalog)
    cfg = PipelineConfig(
        stage1_kind="crossfit",
        max_scans=4,
        max_peaks=64,
        chunk_size=2,
        use_c1_gate=False,
        use_analog=True,
        use_analog_extlib=True,
        use_c1_open_ext=True,
    )
    InferenceAssets.load(bundle, static, cfg, device_name="cpu", strict=True)
    assert seen["extra"] == ["open_ext_v4_ms2_hr.parquet", "open_ext_wave2_ms2_hr.parquet"]

    empty_ext.write_parquet(bundle / "artifacts/open_ext_netnew_ms2_hr.parquet")
    InferenceAssets.load(bundle, static, cfg, device_name="cpu", strict=True)
    assert seen["extra"] == ["open_ext_netnew_ms2_hr.parquet", "open_ext_wave2_ms2_hr.parquet"]

    cfg_off = PipelineConfig(
        stage1_kind="crossfit",
        max_scans=4,
        max_peaks=64,
        chunk_size=2,
        use_c1_gate=False,
        use_analog=True,
        use_analog_extlib=True,
        use_c1_open_ext=False,
    )
    InferenceAssets.load(bundle, static, cfg_off, device_name="cpu", strict=True)
    assert seen["extra"] == ["open_ext_netnew_ms2_hr.parquet"]
