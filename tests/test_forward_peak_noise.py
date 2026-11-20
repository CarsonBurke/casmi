"""Spectrum-side per-peak noise model: candidate independence, the likelihood it defines, and fine-tuning plumbing."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_forward import _shape, setup  # noqa: F401 -- shared molecule/collator fixture

from casmi.forward.data import ITEMS, N_PEAK_FEATURES, PEAK_FEATURES, Collator, MoleculeSource, peak_features
from casmi.forward.likelihood import mixture_likelihood
from casmi.forward.model import PEAK_NOISE_INIT, ForwardConfig, ForwardModel
from casmi.forward.train import TrainConfig, initialise
from casmi.forward.transfer import gate_free_density

CFG = ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=3, noise_dim=16)


def _peak_batch(store, spectra, items):
    shape = replace(_shape(store, spectra, items), peak_feats=N_PEAK_FEATURES)
    out = Collator(spectra, shape, max_peaks=64)([(MoleculeSource(store, m), specs) for m, specs in items])
    return out["n_spectra"], shape.views(out["buf"])


def test_peak_features_describe_the_spectrum():
    mz = np.array([100.0, 101.0033548, 150.05, 200.1])
    it = np.array([10.0, 2.0, 5.0, 1.0])
    f = peak_features(mz, it, 200.1, 30.0, 0.003)
    col = {name: f[:, i] for i, name in enumerate(PEAK_FEATURES)}
    assert f.shape == (4, N_PEAK_FEATURES) and f.dtype == np.float32
    np.testing.assert_array_equal(col["isotope_of_stronger"], [0, 1, 0, 0])
    np.testing.assert_array_equal(col["has_isotope"], [1, 0, 0, 0])
    np.testing.assert_array_equal(col["precursor"], [0, 0, 0, 1])
    np.testing.assert_array_equal(col["rank"], np.array([0, 2, 1, 3]) / 4)
    np.testing.assert_allclose(col["rel_intensity"], it / 10)
    np.testing.assert_allclose(col["defect_sin"], np.sin(2 * np.pi * mz), atol=1e-6)


def test_noise_is_candidate_independent(setup):  # noqa: F811 -- pytest fixture injection
    """The same spectrum scored against different molecules gets the same per-peak noise logits."""
    store, spectra = setup
    torch.manual_seed(0)
    model = ForwardModel(replace(CFG, noise_gate="peak")).eval()
    with torch.no_grad():  # make the gate depend on its inputs
        model.peak_noise.out.weight.normal_()
        for mlp in model.peak_noise.mlps:
            mlp[-1].weight.normal_(std=0.1)
    spectrum = 0
    noise = []
    for mol in range(len(store)):
        n, batch = _peak_batch(store, spectra, [(mol, [spectrum])])
        with torch.no_grad():
            out = model(batch)
        real = (batch["peak_spec"] == 0).numpy()
        noise.append(out["noise_gate"][real])
    assert noise[0].std() > 0.1
    for other in noise[1:]:
        torch.testing.assert_close(other, noise[0])


@pytest.mark.parametrize("autocast", [False, True])
def test_noise_ignores_batch_position_and_neighbours(setup, autocast):  # noqa: F811 -- pytest fixture injection
    """A spectrum's gate is the same wherever packing puts it and whatever it is packed with (also under BF16
    autocast, where the gate runs in float32), so no batch composition reaches the candidates' scores."""
    store, spectra = setup
    torch.manual_seed(0)
    model = ForwardModel(replace(CFG, noise_gate="peak")).eval()
    with torch.no_grad():
        model.peak_noise.out.weight.normal_()
        for mlp in model.peak_noise.mlps:
            mlp[-1].weight.normal_(std=0.1)
    # (items, index of spectrum 0 among the batch's spectra)
    layouts = [([(0, [0])], 0), ([(1, [3, 4]), (2, [0])], 2), ([(2, [5]), (0, [1, 0]), (1, [6])], 2)]
    gates = []
    for items, position in layouts:
        _, batch = _peak_batch(store, spectra, items)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            out = model(batch)
        mine = (batch["peak_spec"] == position) & (batch["peak_w"] > 0)
        gates.append(out["noise_gate"][mine])
    assert gates[0].dtype == torch.float32 and gates[0].std() > 0.1
    for other in gates[1:]:
        torch.testing.assert_close(other, gates[0], rtol=0, atol=1e-5)


def test_starts_at_constant_gate_and_is_a_proper_mixture(setup):  # noqa: F811 -- pytest fixture injection
    store, spectra = setup
    torch.manual_seed(0)
    model = ForwardModel(replace(CFG, noise_gate="peak"))
    n, batch = _peak_batch(store, spectra, [(0, [0, 1]), (2, [6])])
    with torch.no_grad():
        out = model(batch)
    real = batch["peak_w"] > 0
    torch.testing.assert_close(out["noise_gate"][real], torch.full((int(real.sum()),), PEAK_NOISE_INIT))
    # The item distribution is gate-free and normalised per spectrum.
    valid = ((batch["item_valid"][:, None] >> torch.arange(ITEMS)) & 1) == 1
    per_row = torch.logsumexp(out["log_item"].masked_fill(~valid, -torch.inf), -1)
    mass = torch.zeros(len(batch["spec_valid"])).index_add_(0, batch["row_spec"].long(), per_row.exp())
    torch.testing.assert_close(mass[:n], torch.ones(n))
    # spec_ll = sum_p w_p log(sigmoid(t_p) / range + sigmoid(-t_p) * item density), item density from the export.
    model.eval()
    with torch.no_grad():
        out = model(batch)
        dens = gate_free_density(out, batch, model)  # log(item density * range)
    t = out["noise_gate"]
    log_range = batch["log_range"][batch["peak_spec"].long()]
    peak = torch.logaddexp(torch.nn.functional.logsigmoid(t), torch.nn.functional.logsigmoid(-t) + dens) - log_range
    spec = torch.zeros(len(batch["spec_valid"])).index_add_(0, batch["peak_spec"].long(), batch["peak_w"] * peak)
    torch.testing.assert_close(spec[:n], out["spec_ll"][:n], rtol=1e-5, atol=1e-5)


def test_per_peak_constant_gate_equals_spectrum_gate(setup):  # noqa: F811 -- pytest fixture injection
    """With a constant gate the two likelihood forms agree."""
    store, spectra = setup
    n, batch = _peak_batch(store, spectra, [(1, [3, 4])])
    batch = {k: v.long() if v.dtype in (torch.int32, torch.uint8) else v for k, v in batch.items()}
    torch.manual_seed(0)
    logits = torch.randn(len(batch["row_spec"]), ITEMS)
    params = (torch.zeros(3, 2), torch.full((3,), math.log(4.0)), torch.tensor(math.log(5e-4)))
    spec = mixture_likelihood(batch, logits, torch.full((len(batch["spec_valid"]),), -0.7), *params)
    peak = mixture_likelihood(batch, logits, torch.full((len(batch["peak_w"]),), -0.7), *params, per_peak=True)
    torch.testing.assert_close(peak["spec_ll"], spec["spec_ll"], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(peak["explained"], spec["explained"], rtol=1e-5, atol=1e-5)


def test_initialise_replaces_the_gate(setup, tmp_path, monkeypatch):  # noqa: F811 -- pytest fixture injection
    torch.manual_seed(0)
    base = ForwardModel(CFG)
    cfg = TrainConfig(model=CFG)
    ckpt = tmp_path / "base.pt"
    torch.save({"model": base.state_dict(), "config": {"model": vars(CFG), "architecture": "graph"}}, ckpt)
    monkeypatch.setattr("casmi.forward.train.require_kept_from", lambda *a, **k: None)
    regated = TrainConfig(model=replace(CFG, noise_gate="peak"))
    model = ForwardModel(regated.model)
    fresh = {k: v.clone() for k, v in model.state_dict().items() if k.startswith("peak_noise.")}
    initialise(model, ckpt, regated, {})
    state = model.state_dict()
    for k, v in base.state_dict().items():
        if not k.startswith("noise_head."):
            torch.testing.assert_close(state[k], v)
    for k, v in fresh.items():
        torch.testing.assert_close(state[k], v)
    with pytest.raises(ValueError):  # any other recipe difference still fails
        initialise(ForwardModel(replace(regated.model, d_pair=8)), ckpt,
                   TrainConfig(model=replace(regated.model, d_pair=8)), {})
    initialise(ForwardModel(CFG), ckpt, cfg, {})
