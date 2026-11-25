"""The mark-fit projection and native checkpoint publication are exact by named tensor."""

from dataclasses import asdict, replace

import pytest
import torch

from casmi.forward.model import ForwardConfig
from casmi.omni.model import OmniConfig, OmniModel
from casmi.omni.train import _omni_record
from casmi.training import EMA
from scripts.omni_np import v5_intensity as fit


@pytest.fixture
def v4_states():
    model = ForwardConfig(d_model=32, n_layers=1, n_heads=4, n_adducts=2, d_pair=16,
                          noise_gate="peak", noise_dim=16, noise_ffn=2)
    cfg = OmniConfig(model, emission="kinetics", query=True, readout=True, matching="donor", prior="none",
                     neutral_domain=True, adducts=("[M+H]+", "[M-H]-"))
    joint = OmniModel(cfg)
    precursor = OmniModel(replace(cfg, query=False, readout=False))
    source = {"model": joint.state_dict(), "model_config": asdict(cfg.model), "omni": _omni_record(cfg),
              "weights": "ema", "step": 17, "fit_binding": {"corpus": "test"}}
    parent = {"model": {f"f.{name}": tensor for name, tensor in precursor.emission.state_dict().items()}}
    return source, parent


def test_projection_and_published_native_checkpoint(v4_states, tmp_path):
    source, parent = v4_states
    net = fit.projected_model(source, parent, torch.device("cpu"))
    assert net.query is None and net.readout is None
    for name, param in net.named_parameters():
        assert param.requires_grad == name.startswith(fit.MARK)
        if name.startswith(fit.GATE):
            torch.testing.assert_close(param, parent["model"]["f." + name.removeprefix("emission.")], rtol=0, atol=0)
        elif not param.requires_grad:
            torch.testing.assert_close(param, source["model"][name], rtol=0, atol=0)

    ema = EMA(list(net.intensity.parameters()), fit.EMA_DECAY)
    with pytest.raises(ValueError, match="incomplete"):
        fit.export(tmp_path, source, net, ema, {"test": True})
    ema.n.fill_(fit.UPDATES)
    for avg in ema.avg:
        avg.fill_(.125)
    path = fit.export(tmp_path, source, net, ema, {"test": True})
    got = torch.load(path, weights_only=True)
    assert got["step"] == fit.UPDATES and got["parent_step"] == source["step"]
    assert got["format"] == fit.FORMAT and got["omni"] == source["omni"] | {"intensity_scale": 1.0}
    assert got["fit_binding"] == source["fit_binding"]
    assert got["model"].keys() - source["model"].keys() == {f"intensity.{k}" for k in net.intensity.state_dict()}
    for name, expect in source["model"].items():
        assert torch.equal(got["model"][name], expect)
    assert all(torch.all(value == .125) for name, value in got["model"].items() if name.startswith(fit.MARK))


def test_projection_refuses_misspelled_shared_and_cast_tensors(v4_states):
    source, parent = v4_states
    model = source["model"].copy()
    name = next(k for k in model if k.startswith("structure."))
    model[name + ".wrong"] = model.pop(name)
    with pytest.raises(ValueError, match="state projection differs"):
        fit.projected_model(source | {"model": model}, parent, torch.device("cpu"))
    model[name] = model.pop(name + ".wrong").to(torch.float64)
    with pytest.raises(ValueError, match="dtype differs"):
        fit.projected_model(source | {"model": model}, parent, torch.device("cpu"))


@pytest.mark.parametrize("position", ["early", "late"])
def test_pathway_projection_exports_only_the_new_head(v4_states, tmp_path, position):
    source, parent = v4_states
    net = fit.projected_model(source, parent, torch.device("cpu"), pathways=position)
    price = net.emission.price
    assert (price.before_pooling == (position == "early")) and net.intensity is None
    assert {k for k, v in net.named_parameters() if v.requires_grad} == {
        f"emission.price.{k}" for k in price.state_dict()
    }
    ema = EMA(list(price.parameters()), fit.EMA_DECAY)
    ema.n.fill_(fit.UPDATES)
    binding = {"format": "omni-fragment-pathways-v1", "pathways": position}
    got = torch.load(fit.export(tmp_path, source, net, ema, binding), weights_only=True)
    assert got["omni"]["fragment_pathways"] == position
    assert got["pathways_fit"] == binding
    assert all(torch.equal(got["model"][name], weight) for name, weight in source["model"].items())
