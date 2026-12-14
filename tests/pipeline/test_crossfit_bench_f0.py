from __future__ import annotations

import importlib.util

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import ROOT, panel


def _load_c3():
    spec = importlib.util.spec_from_file_location("stage_c3_bench_f0", ROOT / "scripts/crossfit/stage_c3_bench_f0.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tanimoto_row_exact_values():
    mod = _load_c3()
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
