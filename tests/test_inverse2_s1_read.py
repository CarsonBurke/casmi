"""inverse2's S1 wrapper of bench's inverse pack and read: interventions and the pack-shape check."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from casmi.spectra import SpectrumStore

BENCH = Path(__file__).resolve().parents[2] / "bench"
if BENCH.is_dir() and str(BENCH) not in sys.path:
    sys.path.append(str(BENCH))
pytest.importorskip("scripts.bench.refit_inverse_scores")
from scripts.inverse2 import s1_read  # noqa: E402

nan = np.nan


def toy_store() -> SpectrumStore:
    s = SpectrumStore.__new__(SpectrumStore)
    s.ce = np.array([[20, 40, 60, nan], [40, nan, nan, nan], [nan] * 4, [20, 35, nan, nan], [10, nan, nan, nan]],
                    np.float32)
    s.mz = np.arange(40, dtype=np.float64) + 100
    s.intensity = np.r_[np.linspace(1, 100, 36), [0.5, 0.9, 100, 2]].astype(np.float32)
    s.peak_off = np.array([0, 36, 40, 40, 40, 40])
    return s


def test_enveda_sets_are_nonempty_subsets_of_20_40_60():
    assert s1_read.enveda_set(toy_store().ce).tolist() == [True, True, False, False, False]


def test_ce_30_and_ce_enveda_swap_complementary_rows():
    a, b = toy_store(), toy_store()
    assert s1_read.ce_30(a) == {"spectra_changed": 2}
    assert s1_read.ce_enveda(b) == {"spectra_changed": 3}
    np.testing.assert_array_equal(a.ce[:2], [[30, nan, nan, nan]] * 2)
    np.testing.assert_array_equal(a.ce[2:], toy_store().ce[2:])
    np.testing.assert_array_equal(b.ce[2:], [[20, 40, 60, nan]] * 3)
    np.testing.assert_array_equal(b.ce[:2], toy_store().ce[:2])


def test_top30_floor_drops_weak_peaks_then_keeps_the_strongest_in_mz_order():
    s = toy_store()
    s1_read.top30_floor(s)
    m, i = s.peaks(0)
    assert len(m) == 30 and np.all(np.diff(m) > 0) and i.min() == pytest.approx(np.linspace(1, 100, 36)[6])
    m, i = s.peaks(1)  # 0.5 is under 1% of the base peak 100, 0.9 too; nothing else to cut
    assert m.tolist() == [138.0, 139.0] and i.tolist() == [100.0, 2.0]
    assert len(s.peaks(2)[0]) == 0


def test_pack_shape_ignores_conditioning_and_trunk_fields():
    model = {"mol_tower": "graph", "cross_peaks": 64, "fragment_cuts": 2, "fragment_alternatives": 0,
             "cross_layers": 2, "lib_dropout": 0.1, "condition": "domain"}
    physics = model | {"lib_dropout": 0.0, "condition": "physics", "cross_layers": 3}
    assert s1_read.pack_shape(128, model) == s1_read.pack_shape(128, physics)
    assert s1_read.pack_shape(128, model) != s1_read.pack_shape(128, model | {"fragment_cuts": 1})
    assert s1_read.pack_shape(128, model) != s1_read.pack_shape(128, model | {"cross_layers": 0})


@pytest.mark.parametrize("saved", [{}, {"tower_layout": {"sha256": "another source's"}}])
def test_read_refuses_a_pack_collated_in_another_layout(monkeypatch, saved):
    bench = s1_read.bench
    for name in ("SpectrumStore", "prepare", "load_reader", "read"):
        monkeypatch.setattr(bench, name, getattr(bench, name))  # restored after the test
    s1_read.install(None, None)
    with pytest.raises(ValueError, match="pack it under this source"):
        bench.read("pack", None, None, None, (None, None, None), {"intervention": None} | saved)
