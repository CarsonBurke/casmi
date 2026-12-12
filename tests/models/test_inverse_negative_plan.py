"""Fixed inverse negatives keep the normal slot layout and respect audited row masks."""
from types import SimpleNamespace

import numpy as np
import pytest

from casmi.inverse.provenance import file_digest
from casmi.inverse.store import _cached_molecule_chunks
from casmi.inverse.train import (
    DECOY, GENERATED, HARD, OWNER, ContrastiveBatches, InverseTrainConfig,
    canonical_objective_config, load_negative_plan,
)


@pytest.fixture
def inputs():
    hashes = [np.empty(0, dtype=np.int64) for _ in range(GENERATED + 1)]
    hashes[OWNER] = np.array([10, 20, 30])
    hashes[DECOY] = np.array([40, 50, 20])
    hashes[HARD] = np.array([60, 40])
    hashes[GENERATED] = np.array([70, 80])
    formulas = [np.ones((len(keys), 1), dtype=np.int16) for keys in hashes]
    formulas[GENERATED][1] = 2
    ok = {kind: np.ones(len(hashes[kind]), dtype=bool) for kind in (DECOY, HARD, GENERATED)}
    ok[DECOY][1] = False
    mols = SimpleNamespace(hashes=hashes, formulas=formulas, formula=formulas[OWNER], ok=ok)
    groups = {0: np.array([101, 102]), 1: np.array([201, 202])}
    cfg = InverseTrainConfig(batch_mols=2, decoys=3)
    source = np.array([[DECOY, GENERATED, 0], [HARD, 0, 0], [0, 0, 0]], np.uint8)
    rows = np.array([[0, 0, -1], [0, -1, -1], [-1, -1, -1]], np.int32)
    return cfg, mols, groups, source, rows


def save_plan(tmp_path, cfg, source, rows):
    path = tmp_path / "slots.npz"
    np.savez(path, source=source, row=rows)
    cfg.negative_plan = str(path)
    cfg.negative_plan_sha256 = file_digest(path)


def test_fixed_plan_uses_standard_slots(tmp_path, inputs):
    cfg, mols, groups, source, rows = inputs
    save_plan(tmp_path, cfg, source, rows)
    fixed = load_negative_plan(cfg, mols, groups)
    ds = ContrastiveBatches(groups, mols, cfg, seed=0, negative_plan=fixed)
    owners, spectra, kinds, chosen, slots, drop = ds.plan(0)
    for i, (owner, spec) in enumerate(zip(owners, spectra, strict=True)):
        assert spec in groups[owner]
        local = slots // 4 == i
        present = rows[owner] >= 0
        np.testing.assert_array_equal(chosen[local], np.r_[owner, rows[owner, present]])
        np.testing.assert_array_equal(kinds[local], np.r_[OWNER, source[owner, present]])
    assert drop is None


@pytest.mark.parametrize(("owner", "slot", "kind", "row", "error"), [
    (0, 2, DECOY, 1, "unfit, excluded"),
    (0, 2, GENERATED, 1, "off formula"),
    (0, 2, DECOY, 4, "out of bounds"),
    (0, 2, HARD, 1, "repeat a metric key"),
    (1, 2, DECOY, 2, "positive metric key"),
    (2, 0, DECOY, 0, "excluded or unsupported training owner"),
])
def test_fixed_plan_rejects_invalid_slots(tmp_path, inputs, owner, slot, kind, row, error):
    cfg, mols, groups, source, rows = inputs
    source[owner, slot], rows[owner, slot] = kind, row
    save_plan(tmp_path, cfg, source, rows)
    with pytest.raises(ValueError, match=error):
        load_negative_plan(cfg, mols, groups)


def test_historical_configs_default_to_live_negatives():
    config = canonical_objective_config({})
    assert config["negative_plan"] == config["negative_plan_sha256"] == ""


def test_subset_keeps_narrow_and_wide_fragment_records():
    full = {
        "g_off": np.array([0, 1, 3, 4]), "g_data": np.array([11, 21, 22, 31]),
        "atoms": np.array([1, 65, 2]), "bonds": np.array([0, 64, 1]),
        "f_off": np.array([0, 2, 3, 5]), "f_hi_off": np.array([-1, 0, -1]),
        "f_cuts": np.array([0, 1, 0, 0, 2]), "f_lo": np.array([81, 82, 83, 84, 85]),
        "f_hi": np.array([99]),
    }
    narrow, wide = _cached_molecule_chunks(full, np.array([0, 1]), cuts=2, chunk=1)
    np.testing.assert_array_equal(narrow["g_data"], [11])
    np.testing.assert_array_equal(narrow["f_lo"], [81, 82])
    assert narrow["f_hi"].size == 0
    np.testing.assert_array_equal(wide["g_data"], [21, 22])
    np.testing.assert_array_equal(wide["f_lo"], [83])
    np.testing.assert_array_equal(wide["f_hi"], [99])
    np.testing.assert_array_equal(wide["f_wide"], [True])
