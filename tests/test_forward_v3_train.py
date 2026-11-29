"""Verify the fused acquisition-only trainer reuses the legacy ion law."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_e2s_kpack import packed, ragged_of, setup  # noqa: F401
from test_forward import _shape

from casmi.e2s.gpumatch import RaggedModel
from casmi.e2s.kpack import PackedSpectra, RaggedCollator
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.model import ForwardConfig, ForwardModel
from scripts.forward_v3.train import (
    AugmentedForward,
    ce_drop_mask,
    load_parent,
    order_for,
    require_fit_features,
    verify_update_counts,
)
from scripts.fwd_gap.fit import fit_weights, frozen_observation


@pytest.mark.parametrize("gate", ["peak", "molecule"])
def test_native_and_fused_gate_share_likelihood(packed, gate):  # noqa: F811
    store, spectra = packed
    spec = PackedSpectra.build(spectra, max_peaks=64, features=gate == "peak")
    items = [(0, [0, 1]), (1, [3]), (2, [6])]
    base = replace(_shape(store, spectra, items), peak_feats=N_PEAK_FEATURES if gate == "peak" else 0)
    shape = ragged_of(base, store, spec, items)
    buf = RaggedCollator(store, spec, shape)(np.array([0, 0, 1, 2]), np.array([0, 1, 3, 6]))["buf"]
    model = ForwardModel(ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16,
                                       library=False, noise_gate=gate, n_adducts=len(spectra.adducts)))
    with torch.no_grad():
        plain = RaggedModel(model, shape).eval()(shape.views(buf))
        fused = AugmentedForward(model, shape).eval()(shape.views(buf))
    assert int(fused["edges"]) > 0
    for name in ("spec_ll", "explained", "noise_gate", "edges", "hit_overflow", "edge_overflow"):
        torch.testing.assert_close(plain[name], fused[name], atol=0., rtol=0.)


def test_continuation_replaces_only_molecule_gate():
    config = ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, noise_gate="peak", library=False)
    original = ForwardModel(config)
    model = ForwardModel(replace(config, noise_gate="molecule"))
    load_parent(model, {"weights": original.state_dict()})
    for key, value in model.state_dict().items():
        if not key.startswith("noise_head."):
            assert torch.equal(value, original.state_dict()[key])
    pred = model.noise_logits({"spec_mol": torch.tensor([0, 1])}, torch.randn(2, 32), torch.randn(2, 32))
    torch.testing.assert_close(pred.sigmoid(), torch.full((2,), .47))


@pytest.mark.parametrize("epoch_id", [0, 12])
def test_warmup_reorders_both_shapes_without_repeating_positive_steps(epoch_id):
    bucket = np.array([0] * 8 + [1] * 8)
    epoch = SimpleNamespace(shapes=[0, 1], steps=SimpleNamespace(bucket=bucket), step_scan_count=np.arange(len(bucket)))
    first = order_for(epoch, epoch_id, prime_shapes=epoch_id > 0)
    np.testing.assert_array_equal(np.sort(first), np.arange(len(bucket)))
    np.testing.assert_array_equal(bucket[first[:6]], [0, 0, 0, 1, 1, 1])
    if epoch_id:
        continued = order_for(epoch, epoch_id)
        np.testing.assert_array_equal(first[6:], continued[~np.isin(continued, first[:6])])


def test_fit_features_bind_both_source_digests():
    audit, epoch = {"sha256": "audit", "bytes": 5}, {"sha256": "epoch", "bytes": 12}
    manifest = {"inputs": {"audit": audit | {"path": "audit.json"}, "epoch": epoch}, "selected_scans": 3}
    require_fit_features(manifest, audit, epoch, 3)
    with pytest.raises(ValueError, match="admitted epoch"):
        require_fit_features(manifest, audit, epoch | {"sha256": "different"}, 3)
    with pytest.raises(ValueError, match="scan count"):
        require_fit_features(manifest, audit, epoch, 4)


def test_optimizer_and_ema_counters_must_agree():
    parameter = torch.nn.Parameter(torch.ones(1))
    opt = SimpleNamespace(state={parameter: {"step": torch.tensor(1.)}})
    ema = SimpleNamespace(n=torch.tensor(1.))
    assert verify_update_counts(opt, ema, [parameter], 1) == {"adamw": 1, "ema": 1, "parameters": 1}
    ema.n.zero_()
    with pytest.raises(RuntimeError, match="EMA=0.0"):
        verify_update_counts(opt, ema, [parameter], 1)
    with pytest.raises(RuntimeError, match="no update counter"):
        verify_update_counts(opt, ema, [torch.nn.Parameter(torch.ones(1))], 1)


def test_fixed_observation_tracks_physical_acquisitions_and_preserves_epoch_mass():
    scans = np.arange(19, 501, 3)
    permuted = scans[::2]
    mask = ce_drop_mask(scans, 0)
    np.testing.assert_array_equal(mask[::2], ce_drop_mask(permuted, 0))
    assert not np.array_equal(mask, ce_drop_mask(scans, 1))
    owners = np.array([20, 10, 30, 20, 30, 30, 30])
    weights = fit_weights(owners, "owner")
    np.testing.assert_allclose([weights[owners == owner].sum() for owner in np.unique(owners)], 7 / 3)
    np.testing.assert_array_equal(fit_weights(owners, "scan"), np.ones_like(owners))


def test_observation_freeze_includes_the_gate_condition_and_kernel():
    weights = {name: torch.zeros(()) for name in ("offset_ppm", "log_sigma_ppm", "log_sigma_abs",
                                                "cond.adduct.weight", "peak_noise.out.bias", "item_out.weight")}
    frozen = frozen_observation(weights)
    weights["item_out.weight"].add_(1)
    assert frozen == frozen_observation(weights)
    weights["cond.adduct.weight"].add_(1)
    assert frozen != frozen_observation(weights)


def test_weighted_forward_uses_fixed_ce_and_live_scan_weights(packed):  # noqa: F811
    store, spectra = packed
    spec = PackedSpectra.build(spectra, max_peaks=64, features=True)
    items = [(0, [0, 1]), (1, [3]), (2, [6])]
    base = replace(_shape(store, spectra, items), peak_feats=N_PEAK_FEATURES)
    shape = ragged_of(base, store, spec, items)
    buf = RaggedCollator(store, spec, shape)(np.array([0, 0, 1, 2]), np.array([0, 1, 3, 6]))["buf"]
    model = ForwardModel(ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, library=False,
                                       noise_gate="peak", n_adducts=len(spectra.adducts)))
    view = shape.views(buf)
    drop = torch.arange(shape.uspectra) % 2 == 0
    weights = torch.arange(shape.spectra, dtype=torch.float32)
    with torch.no_grad():
        actual = AugmentedForward(model, shape).train()(view | {"ce_drop": drop, "fit_weight": weights})
        expected = AugmentedForward(model, shape).eval()(view | {"s_ce": view["s_ce"].masked_fill(drop[:, None], torch.nan)})
    torch.testing.assert_close(actual["spec_ll"], expected["spec_ll"], atol=0., rtol=0.)
    torch.testing.assert_close(actual["weighted_ll"], (weights * expected["spec_ll"]).sum(), atol=0., rtol=0.)
