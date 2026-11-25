"""V5 opt-in head and frozen native readout parameter boundaries."""

from dataclasses import replace

import torch

from casmi.forward.model import ForwardConfig
from casmi.omni.model import OmniConfig, OmniModel
from scripts.omni_np.v5_readout import ReadoutModel


def config():
    model = ForwardConfig(d_model=64, n_layers=2, n_heads=4, n_adducts=2,
                          noise_gate="peak", noise_dim=16, noise_ffn=2)
    return OmniConfig(model, emission="kinetics", query=True, readout=True, prior="none",
                      adducts=("[M+H]+", "[M-H]-"))


def test_intensity_extends_the_native_state_without_redrawing_inherited_weights():
    cfg = config()
    torch.manual_seed(0)
    native = OmniModel(cfg)
    torch.manual_seed(0)
    marked = OmniModel(replace(cfg, intensity_scale=1.))
    prior, current = native.state_dict(), marked.state_dict()
    assert set(current) - set(prior) == {f"intensity.{key}" for key in marked.intensity.state_dict()}
    assert all(torch.equal(value, current[key]) for key, value in prior.items())
    assert marked.param_sets()["intensity"].losses == frozenset({"nll"})


def test_readout_freeze_excludes_every_tensor_of_the_native_likelihood():
    native = ReadoutModel(config())
    trainable = native.freeze_except_readout()
    assert trainable
    for name, param in native.named_parameters():
        expected = name.startswith(("readout.", "query.state_out."))
        assert param.requires_grad == expected == (name in trainable)
    expected_ids = {id(p) for p in native.parameters() if p.requires_grad}
    actual_ids = {id(p) for group in native.param_sets().values() for p in group.params}
    assert actual_ids == expected_ids
