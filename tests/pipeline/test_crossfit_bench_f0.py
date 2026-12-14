from __future__ import annotations

import importlib.util

import numpy as np

from casmi.pipeline.crossfit import ROOT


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
