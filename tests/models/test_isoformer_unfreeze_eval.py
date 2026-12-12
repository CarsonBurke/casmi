from dataclasses import asdict

import polars as pl
import pytest
import torch

from casmi.models.forward.model import ForwardConfig
from casmi.models.isoformer.backbone import backbone_trainable_parameters
from casmi.models.isoformer.eval import (
    _build_full_ctx_selection,
    _select_fixed_context,
    load_isoformer,
    load_scoring_models,
)
from casmi.models.isoformer.model import IsoFormer, IsoFormerConfig
from casmi.models.isoformer.serve import _scoring_models
from casmi.models.omni.model import OmniConfig, OmniModel
from casmi.models.omni.train import _omni_record
from casmi.core.receipt import file_digest

CPU = torch.device("cpu")


def test_formula_fixed_context_keeps_anchors_inside_each_query_formula():
    rows = pl.DataFrame({
        "qid": [1] * 12 + [2],
        "ik14": [f"c{i}" for i in range(6)] + [f"n{i}" for i in range(6)] + ["c0"],
        "formula": ["CH4"] * 6 + ["NH3"] * 6 + ["CH4"],
        "row": range(13),
        "ok": [True] * 7 + [False] + [True] * 5,
    }).with_row_index("orig_idx")
    proposal = rows.select("qid", "ik14").with_columns(
        score=pl.Series([9., 8., 7., 6., 5., 4., 99., 98., 97., 96., 95., 94., 2.]),
    )
    selected = _select_fixed_context(rows, proposal, ctx_k=2, cands=4, by_formula=True)
    selected = selected.join(rows.select("orig_idx", "formula"), on="orig_idx", maintain_order="left")
    anchors = {(1, "CH4"): [0, 1], (1, "NH3"): [6], (2, "CH4"): [12]}
    for chunk in selected.partition_by("unit_q"):
        assert chunk.height <= 4
        assert chunk["qid"].n_unique() == 1 and chunk["formula"].n_unique() == 1
        key = chunk.select("qid", "formula").row(0)
        assert chunk.filter("ctx_anchor")["orig_idx"].to_list() == anchors[key]
    assert sorted(selected.filter("is_primary")["orig_idx"]) == rows.filter("ok")["orig_idx"].to_list()


def test_wide_context_rejects_a_chunk_with_no_tail_slot():
    rows = pl.DataFrame({"qid": [1, 1, 1], "row": range(3), "ok": [True] * 3,
                         "_rk": range(3)}).with_row_index("orig_idx")
    assert _build_full_ctx_selection(rows.head(2), ctx_k=2, cands=2).height == 2
    with pytest.raises(ValueError, match="one slot beyond"):
        _build_full_ctx_selection(rows, ctx_k=2, cands=2)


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


def test_joint_serve_requires_opt_in_and_the_bound_base(tmp_path, weights):
    _, base, payload = weights
    checkpoint = tmp_path / "iso.pt"
    torch.save(payload, checkpoint)
    relocated = tmp_path / "relocated.pt"
    base.rename(relocated)
    sha = payload["backbone_sha256"]

    with pytest.raises(ValueError, match="requires a frozen Omni backbone"):
        _scoring_models(checkpoint, CPU, relocated, sha, False)
    with pytest.raises(ValueError, match="trusted SHA-256"):
        _scoring_models(checkpoint, CPU, relocated, None, True)
    with pytest.raises(ValueError, match="trusted SHA-256"):
        _scoring_models(checkpoint, CPU, relocated, "wrong", True)
    _, _, backbone, resolved = _scoring_models(checkpoint, CPU, relocated, sha, True)
    assert resolved == relocated
    params = dict(backbone.named_parameters())
    for name, expected in payload["backbone_state"].items():
        torch.testing.assert_close(params[name], expected, rtol=0, atol=0)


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


def test_native_physics_overlay_restores_the_added_head_from_exact_v4(tmp_path, weights):
    from casmi.models.isoformer.backbone import attach_energy_pathways

    omni, base, payload = weights
    original = {name: p.detach().clone() for name, p in omni.named_parameters()}
    attach_energy_pathways(omni)
    for name, p in omni.named_parameters():
        if name in original:
            torch.testing.assert_close(p, original[name], rtol=0, atol=0)
    payload["backbone_state"] = {
        name: param.detach().clone() + .25 for name, param in backbone_trainable_parameters(omni, "full")
    }
    payload["train_config"] = {"unfreeze_backbone_mode": "full", "native_gen_physics": True,
                               "fragment_energy_pathways": True}
    checkpoint = tmp_path / "e2e.pt"
    torch.save(payload, checkpoint)
    _, _, restored = load_scoring_models(checkpoint, CPU, backbone_ckpt=base)
    assert restored.cfg.fragment_pathways == "energy"
    names = {name for name, _ in restored.named_parameters() if "energy_pathways" in name}
    assert names and names <= payload["backbone_state"].keys()
    for name, p in restored.named_parameters():
        target = payload["backbone_state"][name] if name in payload["backbone_state"] else original[name]
        torch.testing.assert_close(p, target, rtol=0, atol=0)
