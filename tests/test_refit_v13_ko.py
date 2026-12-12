"""No real data. Exercise the exact controls around the archived v13 refit."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from casmi.v8_unify import decision
from scripts.kaggle import refit_v13_ko as ko


def test_knockout_reweights_available_engines_per_slot():
    slots = pl.DataFrame(
        {
            "qid": [4] * 4,
            "fwd45_ll": [-1.0, 0.0, 1.0, None],
            "fwd6_lce_bilat": [2.0, 1.0, None, None],
            **{key: [0.0, -1.0, 2.0, None] for key in ko.DROP},
        }
    )
    out = decision.add_bilat_forward_column(ko.knockout(slots))
    assert "fwd5_eff" not in out.columns
    h = 0.325 / np.sqrt(2)
    expected = [(h - 0.35) / 0.675, -h / 0.675, 1, np.nan]
    np.testing.assert_allclose(out["fwd_v13_family"].to_numpy(), expected)
    with pytest.raises(ValueError, match="already combined"):
        ko.knockout(out)


def test_family_crosswalk_keeps_families_whole_and_checks_integrity():
    owners = pl.DataFrame({"qid": [19, 15, 42, 1, 5, 17], "family": ["A", "B", "A", "C", "D", "E"]})
    slots = pl.DataFrame({"qid": [1, 42, 17, 1, 19, 15, 5]})
    folds, rows = ko.fold_ids(owners, slots)
    assert folds[0] == folds[2]
    np.testing.assert_array_equal(rows, folds[[3, 2, 5, 3, 0, 1, 4]])
    with pytest.raises(ValueError, match="missing"):
        ko.fold_ids(owners, pl.DataFrame({"qid": [999]}))
    with pytest.raises(ValueError, match="unique"):
        ko.fold_ids(owners.vstack(owners.head(1)), slots)


def test_legacy_serialization_is_lossless_and_refuses_policy_drift(tmp_path):
    phys = decision.PurePhysicsModel(("fwd_v13_family",), (1.0,))
    a1 = decision.Arm1WithinFormulaModel(0.1, 0.2, 1.0, 1.0, 0.0, (0.0,) * 4, 0.4, 0.0, (), (), phys)
    a2 = decision.Arm2CrossChannelInterleave(1.0, 0.8, 1.0, 1.0, 0.25, (0.0,) * 6, e2e_only_p_absent=True)
    bundle = decision.UnifiedBundle("test", phys, a1, a2, "slot_fill.json")
    path = tmp_path / "weights.json"
    assert ko.serialize(bundle, path) == bundle
    payload = json.loads(path.read_text())
    assert payload["selected_arm"] == "ko_fwd5"
    assert "first_non_null_p_absent" not in payload["arm2_cross_channel"]
    for flag in ("first_non_null_p_absent", "use_post_slotfill_h1_rel"):
        mutant = replace(bundle, arm2_cross_channel=replace(a2, **{flag: True}))
        with pytest.raises(ValueError, match="absence policy"):
            ko.serialize(mutant, path)
        assert json.loads(path.read_text()) == payload


def test_archive_requires_every_slice_and_both_unfitted_panels():
    ref = {"w1": dict.fromkeys(ko.SLICES, 0.75), "h1": 0.49, "np500": {"all": 0.82}}
    actual = {f"w1.{s}": 0.7500049 for s in ko.SLICES}
    actual.update(h1=0.49, np500=0.82)
    ko.verify(actual, ref)
    for field in actual:
        with pytest.raises(ValueError, match="D1 mismatch"):
            ko.verify({**actual, field: actual[field] - 0.00001}, ref)
        with pytest.raises(ValueError, match="D1 mismatch"):
            ko.verify({k: v for k, v in actual.items() if k != field}, ref)
