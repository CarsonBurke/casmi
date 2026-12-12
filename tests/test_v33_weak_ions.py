"""Absent discovery must agree with an exhaustive, independent grid without dropping weak lanes."""

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33 import bilateral_packer as pack
from casmi.v33 import joint_forward_pairformer as joint
from casmi.v33 import weak_ions as weak
from casmi.v33.bilateral_pairformer import PeakDetectionHead


@pytest.mark.parametrize("config", [joint.JointForwardPairformerConfig, pack.BilateralPackConfig])
def test_absent_floor_is_a_probability_and_zero_is_explicit(config):
    assert config().absent_min_p_pred == 0.02
    for p in [-1.0, np.nan, np.inf, 1.1]:
        with pytest.raises(ValueError, match="absent_min_p_pred"):
            config(absent_min_p_pred=p)
    for width in [0.0, -1.0, np.nan, np.inf]:
        with pytest.raises(ValueError, match="absent_bin_width_da"):
            config(absent_bin_width_da=width)


def _out(probs, mz, spec, z):
    z = torch.as_tensor(z, dtype=torch.float32)
    spec = torch.as_tensor(spec)
    return {
        "row_spec": spec,
        "row_log_p_det": torch.tensor(probs, dtype=torch.float32).log() + z[spec, None],
        "z_s_safe": z,
        "row_item_valid": torch.ones(np.shape(probs), dtype=torch.bool),
        "row_ion_mz": torch.as_tensor(mz, dtype=torch.float64),
    }


def test_lane_floor_hides_a_bin_above_the_bin_floor():
    # Eleven weak channels in two rows sum to p=.022, above the usual .02.
    probs = np.full((2, 6), 0.002)
    probs[1, 5] = 0.039
    masses = np.full((2, 6), 41.001)
    masses[1, 5] = 72.0
    inp = _out(probs, masses, [0, 0], [4.2])
    cfg = joint.JointForwardPairformerConfig()
    sp, mz, p = joint._sparse_discovery_ions(inp, 27, cfg)
    np.testing.assert_array_equal(sp, [27])
    np.testing.assert_array_equal(mz, [72.0])
    np.testing.assert_allclose(p, [0.039], rtol=1e-6)
    new = joint._sparse_discovery_ions(inp, 27, replace(cfg, absent_min_p_pred=0.0))
    for actual in [new, weak.positive_ion_bins(inp, 27, 0.01, lanes_per_tile=6)]:
        ids, vals = actual.by_instance[27]
        np.testing.assert_array_equal(ids, [4100, 7200])
        np.testing.assert_allclose(vals, [0.022, 0.039], rtol=1e-6)
    with pytest.raises(ValueError, match="overlapping"):
        weak.PositiveBins.merge([new, new])


def test_no_predictions_are_created_from_zeros_bad_or_invalid_lanes():
    inp = _out(
        [[0.002, 0.0, 0.0, 0.005, 0.3], [0.0, 0.0, 0.0, 0.0, 0.0]],
        [[-3.0, 30.0, 40.0, 50.0, 60.0], [1, 2, 3, 4, 5]],
        [1, 0],
        [1.0, 2.0],
    )
    inp["row_item_valid"][0, -1] = False
    inp["row_log_p_det"][0, 2] = torch.nan
    pool = weak.positive_ion_bins(inp, 0, 0.01)
    assert list(pool.by_instance) == [1]
    assert pool.by_instance[1][0].tolist() == [5000]
    cfg = joint.JointForwardPairformerConfig(absent_min_p_pred=0)
    ids, vals = weak.select_positive_bins(
        pool,
        np.arange(2),
        np.array([1, 0], bool),
        np.zeros(2),
        np.empty(0),
        100.0,
        cfg,
    )
    assert not ids.size and vals.shape == (2, 0)


@pytest.mark.parametrize("mode", ["max_minus_median", "std", "two_sided_median"])
@pytest.mark.parametrize("capacity", [1, 7, 64])
def test_matches_exhaustive_disagreement_across_tiles_formula_groups_and_permutations(mode, capacity):
    rng = np.random.default_rng(71)
    cfg = joint.JointForwardPairformerConfig(
        absent_min_p_pred=0.0,
        max_absent_peaks=capacity,
        absent_rank_mode=mode,
    )
    n, nrows, lanes = 19, 9, 64
    spec = np.repeat(np.arange(n), nrows)
    rng.shuffle(spec)
    mass_bins = rng.integers(10, 480, (n * nrows, lanes))
    vals = rng.exponential(0.0003, mass_bins.shape)
    vals[:, :6] = 0.00001  # exact ties
    inp = _out(vals, mass_bins * 0.01, spec, np.linspace(-6, 6, n))
    valid = rng.random(size=mass_bins.shape) > 0.21
    inp["row_item_valid"] = torch.from_numpy(valid)
    pool = weak.positive_ion_bins(inp, 0, 0.01, lanes_per_tile=960)
    dense = np.zeros((n, 500), np.float64)
    norm = (inp["row_log_p_det"] - inp["z_s_safe"][inp["row_spec"], None]).exp().numpy()
    np.add.at(dense, (np.broadcast_to(spec[:, None], mass_bins.shape)[valid], mass_bins[valid]), norm[valid])
    dense = np.clip(dense, 0, 1).astype(np.float32)
    eligible = np.ones(n, bool)
    eligible[1::7] = False
    formulas = np.arange(n) % 4
    raw = np.array([0.31, 2.32, 4.0])
    score, maximum, std = pack._exact_perm_invariant_disagreement(
        dense,
        eligible,
        formula_ids=formulas,
        mode=mode,
        use_sf_disagreement=True,
        std_tiebreak=cfg.absent_std_tiebreak,
    )
    mz = np.arange(500) * 0.01
    kept = np.flatnonzero((maximum > 0) & (mz <= 4.5) & ((np.abs(mz[:, None] - raw[None, :]) > 0.015).all(1)))
    expect = np.sort(kept[np.lexsort((kept, -maximum[kept], -std[kept], -score[kept]))[:capacity]])
    for order, cols in [(np.arange(n), 16), (rng.permutation(n), 41), (rng.permutation(n), 257)]:
        ids, grid = weak.select_positive_bins(
            pool, order, eligible[order], formulas[order], raw, 4.0, cfg, cells_per_tile=n * cols
        )
        np.testing.assert_array_equal(ids, expect)
        expected_values = dense[order][:, expect].copy()
        expected_values[~eligible[order]] = 0.0
        np.testing.assert_array_equal(grid, expected_values)


def test_streaming_disagreement_workspace_and_exact_upper_bound_pruning(monkeypatch):
    cfg = joint.JointForwardPairformerConfig(absent_min_p_pred=0.0, max_absent_peaks=8)
    n = 512
    pool = weak.PositiveBins(
        {
            i: (
                np.arange(i * 96 + 1, (i + 1) * 96 + 1, dtype=np.int32),
                np.full(96, 0.001 if i == 0 else 0.00001, np.float32),
            )
            for i in range(n)
        }
    )
    shapes = []
    original = weak._gather

    def traced(*args):
        result = original(*args)
        shapes.append(result.shape)
        return result

    monkeypatch.setattr(weak, "_gather", traced)
    ids, grid = weak.select_positive_bins(
        pool,
        np.arange(n),
        np.ones(n, bool),
        np.zeros(n),
        np.empty(0),
        500.0,
        cfg,
        cells_per_tile=n * 64,
    )
    assert shapes == [(n, 64), (n, 64), (n, 8)]
    assert grid.shape == (512, 8)
    np.testing.assert_array_equal(ids, np.arange(1, 9))


def test_two_scan_union_keeps_weak_ions_suppresses_raw_matches_and_combines_chunks():
    cfg = joint.JointForwardPairformerConfig(absent_min_p_pred=0, max_absent_peaks=3)
    bag = joint.JointBagSpec(
        cand_mc_rows=np.array([0, 1]),
        formula_ids=np.zeros(2),
        scan_ids=np.array([0, 1]),
        scan_raw_mz=[np.array([55.011]), np.array([42.0])],
    )
    spectra = SimpleNamespace(
        off=np.array([0, 1, 2]),
        mz=np.array([66.0, 77.0]),
        precursor_mz=np.array([70.0, 80.0]),
        adduct_id=np.zeros(2),
        ce=np.array([[20.0], [35.0]]),
        domain_id=np.zeros(2),
    )
    # 55 is present in scan zero. m/z 71 is out of range only in scan zero.
    p = np.array([[0.001, 0.001, 0.001], [0.0004, 0.0002, 0.001], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    masses = np.array([[55.0, 60.0, 71.0], [55.0, 42.0, 71.0], [55.0, 60.0, 71.0], [55.0, 42.0, 71.0]])
    cand_to_scan = np.arange(4).reshape(2, 2)
    obs = dict(per_scan_surv=[0.0, 0.0], per_scan_min_obs=[20.0, 20.0])
    inp = _out(p, masses, np.arange(4), np.zeros(4))
    dense = joint._discover_bag_absent_bins(
        bag,
        spectra,
        bag.scan_ids,
        np.ones(2, bool),
        bag.formula_ids,
        cand_to_scan,
        masses,
        inp["row_log_p_det"].numpy(),
        inp["row_item_valid"].numpy(),
        np.arange(4),
        obs,
        cfg,
    )
    assert dense["abs_mz"].tolist() == [60.0, 55.0, 71.0]
    assert dense["abs_scan_idx"].tolist() == [0, 1, 1]
    first = _out(p[:2], masses[:2], np.arange(2), np.zeros(2))
    second = _out(p[2:], masses[2:], np.arange(2), np.zeros(2))
    [actual] = joint.JointForwardPairformerV33._discover_all_bags_absent(
        SimpleNamespace(joint_cfg=cfg),
        [bag],
        spectra,
        [bag.scan_ids],
        [bag.cand_mc_rows],
        [bag.formula_ids],
        [cand_to_scan],
        second,
        [obs],
        True,
        previous_ions=[joint._sparse_discovery_ions(first, 0, cfg)],
        offset=2,
    )
    for k in actual:
        np.testing.assert_array_equal(actual[k], dense[k])


def test_detached_grid_zero_mode_preserves_only_positive_evidence():
    z = np.zeros((2, 1), np.float32)
    sc = pack.ScanPeaks(
        mz=np.array([34.0]),
        intensity=np.array([1.0]),
        precursor_mz=100.0,
        obs_peak_ll=z,
        obs_peak_explained=z,
        obs_peak_llr=z,
        obs_peak_matched=z.astype(bool),
        obs_p_pred=z,
        pred_bin_mz=np.array([35.0, 36.0, 37.0, 38.0, 39.0]),
        pred_p_pred=np.array([[0.0, 0.0001, 0.001, 0.002, 0.0001], [0.0, 0.0, 0.0, 0.0, 0.0]]),
    )

    def chosen(limit):
        grid = pack.build_bilateral_peak_grid(
            [sc],
            ll_fwd=np.zeros(2),
            cfg=pack.BilateralPackConfig(absent_min_p_pred=0.0, max_absent_peaks=limit),
        )
        return grid["peak_mz"][grid["peak_is_absent"]].tolist()

    assert chosen(5) == [36.0, 37.0, 38.0, 39.0]
    assert chosen(2) == [37.0, 38.0]


def test_occupancy_flag_cannot_silently_keep_an_intensity_floor(monkeypatch):
    from scripts.v33 import train_joint_v33 as train

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    parser = train.build_arg_parser()
    args = ["--forward-ckpt", "none", "--spectra-store", "none", "--train-bags", "none", "--out-dir", "none"]
    _, baseline = train.build_configs_from_args(parser.parse_args(args))
    assert baseline.absent_min_p_pred == 0.02 and baseline.absent_rank_mode == "max_minus_median"
    with pytest.raises(ValueError, match="absent_min_p_pred=0"):
        train.build_configs_from_args(parser.parse_args([*args, "--absent-rank-mode", "occupancy_range"]))
    _, rank = train.build_configs_from_args(
        parser.parse_args([*args, "--absent-rank-mode", "occupancy_range", "--absent-min-p-pred", "0"])
    )
    assert rank == replace(baseline, absent_rank_mode="occupancy_range", absent_min_p_pred=0)


def _positive_grid(ids, grid):
    return weak.PositiveBins(
        {i: (ids[row > 0], row[row > 0]) for i, row in enumerate(grid) if (row > 0).any()}
    )


@pytest.mark.parametrize("tile", [7, 1_024])
def test_learned_sparse_range_matches_dense_occupancy_no_weight_or_rng_updates(tile):
    rng = np.random.default_rng(931)
    n, width = 13, 59
    ids = np.sort(rng.choice(np.arange(2_000, 40_000), size=width, replace=False)).astype(np.int32)
    grid = rng.uniform(0.0, 0.02, size=(n, width)).astype(np.float32)
    grid[1:5, :5] = grid[0, :5]  # completely shared peaks must not introduce a spurious zero
    grid[:, 10:][rng.random(size=(n, width - 10)) < 0.64] = 0.0
    grid[0, 10:] = 0.003
    grid[:, :4] = 0.11
    ctx = weak.AbsenceContext(495.0, 0.3, 1.0, 2, 0.4, 0.3, 35.0)
    feats = ctx.features(ids.astype(float) * 0.01, np.zeros(width, bool))
    pool = _positive_grid(ids, grid)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(39)
        head = PeakDetectionHead().train()
    state = {k: t.detach().clone() for k, t in head.state_dict().items()}
    before = torch.random.get_rng_state()
    with torch.no_grad():
        *_, ll = head.forward_with_logits(
            torch.from_numpy(feats)[None],
            torch.full((1, width), 2),
            torch.from_numpy(grid)[None],
            torch.ones((1, n, width), dtype=torch.bool),
        )
    reference = (ll.amax(1) - ll.amin(1))[0].numpy()
    results = []
    for order in [np.arange(n), rng.permutation(n)]:
        span = weak._absence_ranges(
            head, feats, 2, ids, [(i, pool.by_instance[i]) for i in order], n, cells_per_tile=tile
        )
        np.testing.assert_allclose(span, reference, rtol=1e-5, atol=4e-7)
        np.testing.assert_array_equal(span[:4], 0.0)
        results.append(span)
    np.testing.assert_array_equal(results[0], results[1])
    assert torch.equal(torch.random.get_rng_state(), before)
    assert head.training and all(p.grad is None for p in head.parameters())
    assert all(torch.equal(head.state_dict()[k], value) for k, value in state.items())


class _NonMonotoneHead(torch.nn.Module):
    """Synthetic head whose strongest absence penalty can be at intermediate intensity."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(4.0))
        self.calls = []

    def forward_with_logits(self, features, instrument, p, mask):
        self.calls.append((torch.is_grad_enabled(), p.shape, features.clone(), instrument.clone()))
        ll = -self.weight * torch.exp(-(((p - 0.001) / 0.0002) ** 2))
        # A consistently detected ion across every rival is uninformative.
        ll = ll.where(features[:, None, :, 14] == 0, torch.zeros_like(ll))
        return None, None, None, ll


def test_learned_selector_rescues_nonmonotone_weak_witness_and_uses_only_eligible_competitors():
    ids = np.array([700, 1000, 2200, 3100, 3500, 4400, 5200, 10200], np.int32)
    grid = np.array(
        [
            [0.001, 0.5, 0.001, 0.0, 0.001, 0.0, 0.001, 0.001],
            [0.001, 0.0, 0.0, 0.001, 0.0, 0.0, 0.0, 0.0],
            [0.001, 0.0, 0.0, 0.006, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.001, 0.0, 0.0],
        ],
        np.float32,
    )
    pool = _positive_grid(ids, grid)
    valid = np.array([1, 1, 1, 0], bool)
    base = joint.JointForwardPairformerConfig(absent_min_p_pred=0.0, max_absent_peaks=1)
    learned = replace(base, absent_rank_mode="occupancy_range")
    ctx = weak.AbsenceContext(100.0, 0.3, 1.0, 2, 0.4, 0.3, 7.0)
    # 7 is common, 22 and 52 present, 35 suppressed, 44 only on an invalid candidate,
    # 102 beyond the acquisition. The predictive p=.001 at 31 survives an interior contrast.
    raw = np.array([22.0, 52.0])
    suppressed = np.array([35.0])
    head = _NonMonotoneHead()
    for order in [np.arange(4), np.array([2, 3, 1, 0])]:
        control, _ = weak.select_positive_bins(pool, order, valid[order], np.zeros(4), raw, 100.0, base)
        assert control.tolist() == [1000]
        selected, values, scores = weak.select_occupancy_bins(
            pool, order, valid[order], raw, suppressed, learned, ctx, head
        )
        assert selected.tolist() == [3100]
        assert scores.tolist() == [4.0]
        np.testing.assert_array_equal(values[:, 0], grid[order, 3])
    for grad, _, features, inst in head.calls:
        assert not grad and (inst == 2).all()
        assert features[0, :, 14].any()
    with torch.no_grad():
        head.weight.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="nonfinite"):
        weak.select_occupancy_bins(pool, np.arange(4), valid, raw, suppressed, learned, ctx, head)


def test_real_occupancy_selection_preserves_training_gradients_and_no_grad_chunk_parity(
    toy_world, monkeypatch
):
    model = _make_joint_model(len(toy_world["adducts"]), k_grad=1)
    model.joint_cfg = replace(model.joint_cfg, absent_min_p_pred=0.0, absent_rank_mode="occupancy_range")
    bag = joint.take_bag_candidates(toy_world["bags"][0], np.array([0, 1]))
    args = ([bag], toy_world["ms"], toy_world["packed"])
    head = model.pairformer.peak_det_head
    f = head.forward_with_logits
    calls = []

    def trace(*a, **kw):
        calls.append(torch.is_grad_enabled())
        return f(*a, **kw)

    monkeypatch.setattr(head, "forward_with_logits", trace)
    model.train()
    out = model(*args, return_debug=True)
    assert out["peak_is_absent"].any() and calls[-1] and calls[:-1] and not any(calls[:-1])
    out["occ_bce_loss"].backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in head.parameters()
    )
    model.eval()
    with torch.no_grad():
        reference = model(*args, return_debug=True)
        model.joint_cfg = replace(model.joint_cfg, eval_max_pairs=1, eval_reuse_max_bytes=0)
        chunked = model(*args, return_debug=True)
    for key in ("peak_is_absent", "peak_valid", "ll_total", "p_pred"):
        torch.testing.assert_close(reference[key], chunked[key], rtol=1e-5, atol=1e-5)


def test_selection_features_match_the_original_static_edge_formula_bitwise():
    ctx = weak.AbsenceContext(471.3321, 0.251, 1.0, 3, 0.4, 0.0027, 41.945)
    mz = np.arange(0.01, 471.8, 0.73, dtype=np.float64)
    was_sup = (np.arange(len(mz)) % 3) == 0
    expected = np.zeros((len(mz), 15), np.float32)
    for i, value in enumerate(mz.tolist()):
        expected[i, 0] = np.clip(value / ctx.pmz, 0.0, 2.0)
        expected[i, 1] = np.clip((ctx.pmz - value) / ctx.pmz, -1.0, 2.0)
        expected[i, 4:11] = [
            ctx.ce,
            ctx.has_ce,
            1.0,
            ctx.scan_fraction,
            ctx.pmz / 1000.0,
            math.log(ctx.pmz / 300.0),
            ctx.survival,
        ]
        expected[i, 11] = math.log1p(abs(value - ctx.pmz) / ctx.pmz * 1e4) / 10.0
        expected[i, 12] = np.clip((value - ctx.min_observed) / ctx.pmz, -2.0, 2.0)
        expected[i, 14] = was_sup[i]
    np.testing.assert_array_equal(ctx.features(mz, was_sup), expected)
