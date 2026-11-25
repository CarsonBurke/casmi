from dataclasses import asdict

import pytest
import torch

from casmi.forward.model import ForwardConfig
from casmi.isoformer.backbone import backbone_trainable_parameters
from casmi.isoformer.eval import load_isoformer, load_scoring_models
from casmi.isoformer.model import IsoFormer, IsoFormerConfig
from casmi.omni.model import OmniConfig, OmniModel
from casmi.omni.train import _omni_record
from casmi.receipt import file_digest

CPU = torch.device("cpu")


@pytest.fixture
def weights(tmp_path):
    adducts = ("[M+H]+", "[M-H]-")
    config = OmniConfig(
        ForwardConfig(d_model=32, n_layers=3, n_heads=4, d_pair=16, n_adducts=len(adducts),
                      noise_gate="peak", noise_dim=16),
        emission="kinetics", query=True, readout=True, matching="donor", prior="none", adducts=adducts,
        d_row=24, query_dim=32, query_heads=2, d_q=16, readout_dim=32, readout_heads=4,
    )
    omni = OmniModel(config)
    base = tmp_path / "base.pt"
    torch.save({"config": {"ladder": ""}, "model_config": asdict(config.model), "omni": _omni_record(config),
                "model": omni.state_dict(), "weights": "ema", "step": 0}, base)

    cfg = IsoFormerConfig(d_model=16, n_heads=4, cross_heads=4, d_mol=32, d_row=24, n_adducts=len(adducts),
                          q_layers=1, ax_layers=1, graph_adapter_layers=0)
    overlay = {name: param.detach().clone() + .25 for name, param in backbone_trainable_parameters(omni, "top-gnn")}
    payload = {"model_config": asdict(cfg), "model": IsoFormer(cfg).state_dict(), "backbone_ckpt": str(base),
               "train_config": {"unfreeze_backbone_mode": "top-gnn"}, "backbone_state": overlay,
               "backbone_sha256": file_digest(base)["sha256"]}
    return omni, base, payload


def test_joint_checkpoint_loads_exact_overlay_and_preserves_other_backbone_weights(tmp_path, weights):
    omni, base, payload = weights
    checkpoint = tmp_path / "iso.pt"
    torch.save(payload, checkpoint)
    relocated = tmp_path / "relocated.pt"
    base.rename(relocated)

    model, cfg, backbone = load_scoring_models(checkpoint, CPU, backbone_ckpt=relocated)
    assert cfg == model.cfg
    assert not model.training and not backbone.training
    native = dict(omni.named_parameters())
    overlay = payload["backbone_state"]
    for name, param in backbone.named_parameters():
        torch.testing.assert_close(param, overlay.get(name, native[name]), rtol=0, atol=0)
        assert not param.requires_grad


def test_legacy_frozen_checkpoint_preserves_the_load_interfaces(tmp_path, weights):
    omni, base, payload = weights
    checkpoint = tmp_path / "legacy.pt"
    for name in ("backbone_state", "backbone_sha256", "train_config"):
        del payload[name]
    torch.save(payload, checkpoint)

    model, cfg, path = load_isoformer(checkpoint, CPU)
    assert path == base and model.cfg == cfg
    _, _, backbone = load_scoring_models(checkpoint, CPU)
    for name, param in backbone.named_parameters():
        torch.testing.assert_close(param, omni.state_dict()[name], rtol=0, atol=0)


def test_joint_checkpoint_rejects_changed_base_and_conflicting_override(tmp_path, weights):
    _, base, payload = weights
    checkpoint = tmp_path / "iso.pt"
    torch.save(payload, checkpoint)
    wrong = tmp_path / "other.pt"
    wrong.write_bytes(b"another backbone")
    with pytest.raises(ValueError, match="digest differs"):
        load_scoring_models(checkpoint, CPU, backbone_ckpt=wrong)
    base.write_bytes(b"altered checkpoint")
    with pytest.raises(ValueError, match="digest differs"):
        load_scoring_models(checkpoint, CPU)


@pytest.mark.parametrize("defect", ["missing", "wrong_names", "incompatible", "nonfinite", "frozen"])
def test_joint_checkpoint_rejects_invalid_overlay(tmp_path, weights, defect):
    _, _, payload = weights
    checkpoint = tmp_path / "iso.pt"
    overlay = payload["backbone_state"]
    name = next(iter(overlay))
    match defect:
        case "missing":
            del payload["backbone_state"]
            message = "lacks its backbone overlay"
        case "wrong_names":
            del overlay[name]
            message = "different parameter names"
        case "incompatible":
            overlay[name] = torch.empty((*overlay[name].shape, 2))
            message = "incompatible backbone overlay"
        case "nonfinite":
            overlay[name].fill_(float("nan"))
            message = "nonfinite backbone overlay"
        case "frozen":
            payload["train_config"]["unfreeze_backbone_mode"] = "none"
            message = "unexpectedly contains a backbone overlay"
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match=message):
        load_scoring_models(checkpoint, CPU)
