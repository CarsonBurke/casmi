"""modded-nanogpt's optimiser split, default off: parameters marked `scalar` in their own AdamW group, `adam_io`
moving the inverse model's input/output projections from Muon to AdamW, and the inverse trainer's WSD schedule.
Off, every group is as before. CPU only."""

import pytest
import torch

from casmi.inverse.model import InverseConfig, InverseModel, hidden_matrices, io_matrices
from casmi.inverse.train import InverseTrainConfig, validate_objective_config
from casmi.training import lr_at, make_optimizers

SMALL = dict(d_model=32, n_layers=2, n_heads=4, ffn_mult=2, d_embed=16, mol_hidden=64)


def _optimizers(model, **recipe):
    cfg = type("Cfg", (), dict(optimizer="normuon", lr=1e-3, weight_decay=0.05, muon_lr=0.005, muon_wd=0.05) | recipe)
    return make_optimizers(model, hidden_matrices(model, getattr(cfg, "adam_io", False)), cfg)


def _ids(opt):
    return [{id(p) for p in g["params"]} for g in opt.param_groups]


def test_without_marks_or_flags_the_groups_are_as_before():
    torch.manual_seed(0)
    model = InverseModel(InverseConfig(**SMALL))
    muon, adam = _optimizers(model)
    muon1, adam1 = _optimizers(model, scalar_lr_mult=10.0)  # a multiplier with nothing marked changes nothing
    assert _ids(muon) == _ids(muon1) and _ids(adam) == _ids(adam1)
    assert all(g["betas"] == adam.param_groups[0]["betas"] for g in adam.param_groups)


def test_marked_scalars_take_their_own_group():
    torch.manual_seed(0)
    model = InverseModel(InverseConfig(**SMALL))
    gain = torch.nn.Parameter(torch.ones(4))
    gain.scalar = True
    model.register_parameter("gain", gain)
    muon, adam = _optimizers(model, scalar_lr_mult=10.0)
    groups = [g for g in adam.param_groups if any(p is gain for p in g["params"])]
    assert len(groups) == 1 and len(groups[0]["params"]) == 1
    g = groups[0]
    assert g["base_lr"] == pytest.approx(1e-2) and g["betas"] == (0.9, 0.99) and g["weight_decay"] == 0.0
    assert not any(p is gain for grp in muon.param_groups for p in grp["params"])


@pytest.mark.parametrize("mol_tower", ["fp", "graph"])
def test_adam_io_moves_the_projections_from_muon_to_adam(mol_tower):
    torch.manual_seed(0)
    model = InverseModel(InverseConfig(**SMALL, mol_tower=mol_tower, graph_d=32, graph_heads=4, cross_heads=4,
                                       cross_layers=2 if mol_tower == "graph" else 0))
    io = {id(p) for p in io_matrices(model)}
    assert len(io) == (4 if mol_tower == "fp" else 5)  # + the cross head's annotation input
    muon, adam = _optimizers(model)
    assert io <= set().union(*_ids(muon))
    muon, adam = _optimizers(model, adam_io=True)
    assert not io & set().union(*_ids(muon)) and io <= set().union(*_ids(adam))


def test_wsd_holds_then_decays_and_the_trainer_validates_it():
    cfg = type("Cfg", (), dict(lr=1.0, min_lr_frac=0.05, schedule="wsd", decay=40))
    lrs = [lr_at(s, 100, 10, cfg) for s in range(100)]
    assert lrs[9] == 1.0 and all(lr == 1.0 for lr in lrs[10:60])
    assert all(a >= b for a, b in zip(lrs[60:], lrs[61:], strict=False)) and lrs[99] < 0.2
    assert lr_at(100, 100, 10, cfg) == pytest.approx(0.05)
    for bad in (dict(schedule="linear"), dict(schedule="wsd", decay_epochs=0.0),
                dict(schedule="wsd", decay_epochs=6.0, epochs=7.0, warmup_epochs=2.0), dict(scalar_lr_mult=0.0)):
        with pytest.raises(ValueError):
            validate_objective_config(InverseTrainConfig(**bad))
    validate_objective_config(InverseTrainConfig(schedule="wsd", decay_epochs=2.0, epochs=7.0, warmup_epochs=0.5))
