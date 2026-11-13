"""Pure probability/readout fixtures; no neural model runs on CPU."""

import numpy as np
import polars as pl
import pytest
import torch
import torch.nn.functional as F

from casmi.forward.data import ITEMS
from casmi.forward.v4 import bin_objectives
from casmi.forward.v4_data import GRID_GEOMETRY_RULE, grid_distribution
from casmi.studies.bidirectional_forward import (
    AUDIT,
    PREFIX,
    PRIMARY,
    RAW128,
    SCORES,
    policy,
    prepare_features,
    raw_top128,
    reduce_parent,
    ungate,
)


def fixture(masses=(100., 150.), probability=(.6, .4), gates=(6., -6.)):
    grids = [grid_distribution(np.array(masses), np.ones(len(masses), bool), np.array([100.]),
                               np.array([1.]), 200., 0., 0., .0005) for _ in range(2)]
    bins = [len(g["width"]) for g in grids]
    batch = {"row_spec": torch.tensor([0, 1]), "e_item": torch.tensor([0, ITEMS]),
             "e_peak": torch.tensor([0, 1]), "peak_w": torch.ones(2),
             "spec_valid": torch.ones(2, dtype=torch.bool), "v4_support_valid": torch.ones(2, dtype=torch.bool),
             "readout_uncapped": torch.tensor([True, False]), "readout_stored_count": torch.tensor([2, 512]),
             "readout_raw_count": torch.tensor([1, 1]),
             "log_range": torch.tensor([np.log(200.), np.log(200.)], dtype=torch.float32),
             "pair_row": torch.tensor([0, 1])}
    batch.update(v4_g_item=torch.from_numpy(np.concatenate([g["item"] + i * ITEMS for i, g in enumerate(grids)])),
                 v4_g_bin=torch.from_numpy(np.concatenate([grids[0]["bin"], grids[1]["bin"] + bins[0]])),
                 v4_g_prob=torch.from_numpy(np.concatenate([g["prob"] for g in grids])),
                 v4_g_valid=torch.ones(sum(len(g["prob"]) for g in grids), dtype=torch.bool),
                 v4_bin_spec=torch.from_numpy(np.repeat([0, 1], bins)),
                 v4_bin_valid=torch.ones(sum(bins), dtype=torch.bool),
                 v4_bin_observed=torch.from_numpy(np.concatenate([g["observed"] for g in grids])),
                 v4_bin_penalize=torch.from_numpy(np.concatenate([grids[0]["penalize"], np.zeros(bins[1], bool)])),
                 v4_bin_width=torch.from_numpy(np.concatenate([g["width"] for g in grids])),
                 v4_bin_weight=torch.from_numpy(np.concatenate([g["weight"] for g in grids])),
                 v4_missing_uniform=torch.tensor([g["missing_uniform"] for g in grids], dtype=torch.float32))
    signal = torch.full((2, ITEMS), -torch.inf)
    signal[:, :len(probability)] = torch.log(torch.tensor(probability))
    gate = torch.tensor(gates)
    out = {"log_item": signal + F.logsigmoid(-gate)[:, None], "noise_gate": gate,
           "spec_ll": torch.tensor([-1., -2.]), "explained": torch.tensor([.3, .4])}
    return batch, out, signal


def test_ungating_recovers_normalized_parent_signal_across_gate_values():
    batch, out, signal = fixture()
    recovered, has = ungate(out["log_item"], out["noise_gate"], batch["row_spec"])
    torch.testing.assert_close(recovered, signal)
    torch.testing.assert_close(torch.exp(recovered).sum(-1), torch.ones(2))
    assert has.tolist() == [True, True]


def test_censor_denominators_and_parent_outputs_remain_distinct():
    batch, out, _ = fixture()
    result = reduce_parent(batch, out, policy())
    assert result["features"].shape == (2, len(SCORES))
    assert result["feature_valid"][0].all()
    assert not result["feature_valid"][1, :4].any()
    assert result["feature_valid"][1, 4:10].all()
    assert not result["feature_valid"][1, 10:14].any()
    assert result["feature_valid"][1, 14]
    torch.testing.assert_close(result["features"][0, 0], torch.tensor(-.4), atol=2e-7, rtol=0)
    torch.testing.assert_close(result["features"][:, -1], torch.tensor([.6, .6]), atol=2e-7, rtol=0)
    torch.testing.assert_close(result["audit"][:, AUDIT.index("parent_ll")], out["spec_ll"])
    torch.testing.assert_close(result["audit"][:, AUDIT.index("parent_explained")], out["explained"])


def test_auxiliary_no_item_case_is_unsupported_not_favorable_zero():
    batch, out, _ = fixture()
    out["log_item"][1] = -torch.inf
    result = reduce_parent(batch, out, policy())
    assert not result["feature_valid"][1].any()
    assert result["features"][1].eq(0).all()
    assert result["audit"][1, AUDIT.index("signal_spectra")] == 0
    assert result["audit"][1, AUDIT.index("parent_ll")] == -2


def test_primary_alias_invariance_and_literal_item_concentration_difference():
    one, out_one, _ = fixture()
    split, out_split, _ = fixture((100., 150., 150.), (.6, .2, .2))
    a, b = reduce_parent(one, out_one, policy()), reduce_parent(split, out_split, policy())
    # Ungating/logging then summing aliases can differ by one FP32 ULP in KL.
    torch.testing.assert_close(a["features"][:, :len(PRIMARY)], b["features"][:, :len(PRIMARY)],
                               atol=3e-7, rtol=4 * torch.finfo(torch.float32).eps)
    raw_l2 = SCORES.index("raw128_neg_l2")
    torch.testing.assert_close(a["features"][:, raw_l2], torch.tensor([-.16, -.16]), atol=1e-7, rtol=0)
    torch.testing.assert_close(b["features"][:, raw_l2], torch.tensor([-.08, -.08]), atol=1e-7, rtol=0)


def test_literal_raw_diagnostic_uses_positive_parent_peak_edges_only():
    batch, _, signal = fixture()
    batch["peak_w"][1] = 0
    raw = raw_top128(batch, signal, torch.ones(2, dtype=torch.bool), policy())
    torch.testing.assert_close(raw["total"], torch.tensor([.4, 1.]))


def raw_table(values):
    return pl.DataFrame({"qid": [0, 0, 0], "ik14": ["a", "b", "c"],
                         **{f"{PREFIX['v2']}_{name}": values for name in SCORES}},
                        schema_overrides={"qid": pl.UInt32})


def test_full_key_extras_center_only_finite_values_then_neutralize_invalid_rows():
    raw = raw_table([1., None, 3.])
    short = raw.select("qid", "ik14")
    frames, coverage = prepare_features(short, raw, "v2")
    assert set(frames) == {"primary", "raw128"}
    assert frames["primary"].height == 3
    for name in PRIMARY:
        assert frames["primary"][f"biv2_{name}"].to_list() == [-1., 0., 1.]
        assert coverage["primary"]["invalid_rows"][f"biv2_{name}"] == 1
    assert len(frames["raw128"].columns) == len(RAW128) + 2
    with pytest.raises(ValueError, match="incomplete"):
        prepare_features(short, raw.head(2), "v2")
    with pytest.raises(ValueError, match="repeat"):
        prepare_features(short, pl.concat([raw.head(2), raw.head(1)]), "v2")


def test_all_unsupported_feature_is_constant_and_nonfinite_rows_are_audited():
    raw = raw_table([float("inf"), None, float("nan")])
    frames, coverage = prepare_features(raw.select("qid", "ik14"), raw, "v2")
    for name in PRIMARY:
        assert frames["primary"][f"biv2_{name}"].to_list() == [0., 0., 0.]
        assert coverage["primary"]["invalid_rows"][f"biv2_{name}"] == 3


def test_gaussian_target_keeps_true_ion_preferred_on_both_sides_of_grid_boundary():
    assert policy().target_rule == "gaussian_observed_v2"

    def js(candidate, observed):
        grid = grid_distribution(np.array([candidate]), np.array([True]), np.array([observed]),
                                 np.array([1.]), 200., 0., 0., .001)
        batch = {"row_spec": torch.tensor([0]), "log_range": torch.tensor([np.log(200.)], dtype=torch.float32),
                 "spec_valid": torch.tensor([True]), "v4_support_valid": torch.tensor([True]),
                 "v4_g_item": torch.from_numpy(grid["item"]), "v4_g_bin": torch.from_numpy(grid["bin"]),
                 "v4_g_prob": torch.from_numpy(grid["prob"]),
                 "v4_g_valid": torch.ones(len(grid["prob"]), dtype=torch.bool),
                 "v4_bin_spec": torch.zeros(len(grid["width"]), dtype=torch.long),
                 "v4_bin_valid": torch.ones(len(grid["width"]), dtype=torch.bool),
                 "v4_bin_observed": torch.from_numpy(grid["observed"]),
                 "v4_bin_penalize": torch.from_numpy(grid["penalize"]),
                 "v4_bin_width": torch.from_numpy(grid["width"]), "v4_bin_weight": torch.from_numpy(grid["weight"]),
                 "v4_missing_uniform": torch.tensor([grid["missing_uniform"]], dtype=torch.float32)}
        signal = torch.full((1, ITEMS), -torch.inf)
        signal[0, 0] = 0.
        return bin_objectives(batch, signal, torch.tensor([True]), policy())["fp_js"].item()

    for measured in (100. - 1e-6, 100. + 1e-6):
        assert js(100., measured) < js(100.002, measured)


def test_zero_width_endpoint_edges_never_reference_removed_bins():
    assert GRID_GEOMETRY_RULE == "positive_width_intersection_v3"
    grid = grid_distribution(np.array([.069, .07]), np.array([True, True]), np.array([.069]),
                             np.array([1.]), .07, 0., 0., .01)
    assert np.all(grid["bin_id"] * .01 < .07)
    assert np.all((grid["bin"] >= 0) & (grid["bin"] < len(grid["width"])))
    assert np.all(grid["width"] > 0)
    np.testing.assert_allclose(np.bincount(grid["item"], weights=grid["prob"]), [1., 1.], atol=1e-7)
    np.testing.assert_allclose(np.sum(grid["weight"]), 1., atol=1e-7)
