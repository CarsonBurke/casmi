"""Signed physics-v3 checkpoint and shared cut-cascade adapter fixtures."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from casmi import receipt
from casmi.specworld.contracts import SpecWorldConfig
from scripts.specworld import train_physics
from scripts.specworld.train_judge import AUDIT, PERM, open_component


class _Physics(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def encode_fragments(self, state, mass, mask, valid, counts, geometry):
        self.calls.append((state, mass, mask, valid, counts, geometry))
        return object()


class _Component(nn.Module):
    def __init__(self, cfg, width):
        super().__init__()
        self.mol_trunk = nn.Identity()
        self.spec_trunk = nn.Identity()
        self.physics = _Physics()
        self.weight = nn.Parameter(torch.ones(1))
        self.calls = []

    def emit(self, state, batch, *, query, atom_map, fragments):
        self.calls.append((state, batch, query, atom_map, fragments))
        return (batch.peak_features, atom_map)


def test_v3_checkpoint_binds_fit_release_and_reuses_cut_encoding(tmp_path, monkeypatch):
    format_name = "casmi-specworld-physics-v3"
    encoders = "shared-MolTrunk-and-SpecAnalogTrunk"
    monkeypatch.setattr(train_physics, "FORMAT", format_name)
    monkeypatch.setattr(train_physics, "ENCODERS", encoders, raising=False)
    monkeypatch.setattr(train_physics, "PhysicsComponent", _Component)

    cfg = SpecWorldConfig()
    component = _Component(cfg, 8)
    checkpoint = tmp_path / "ema.pt"
    binding = {"members": "fixture", "audit": {"sha256": "example", "bytes": 100}}
    saved = {
        "format": format_name, "encoders": encoders, "fit_binding": binding,
        "physics_width": 8, "config": asdict(cfg), "max_cuts": 3, "steps": 7,
        "primary_acquisitions": 11,
    }
    torch.save(saved | {"model": component.state_dict()}, checkpoint)
    digest = receipt.file_digest(checkpoint)
    fit = tmp_path / "fit.json"
    receipt.write(fit, saved | {"checkpoint": digest, "epoch_owner_visits": 11})
    held = tmp_path / "report.json"
    held_proof = {
        "format": format_name, "encoders": encoders, "checkpoint": digest, "max_cuts": 3,
        "panels": {name: {} for name in ("w1", "h1-k128", "np500-table", PERM)},
        "inputs": {str(fit): receipt.file_digest(fit), str(AUDIT.resolve()): binding["audit"]},
    }
    receipt.write(held, held_proof)

    loaded, adapter, actual_digest = open_component(checkpoint, "cpu", fit_binding=binding, held_report=held)
    assert loaded == cfg and actual_digest == digest and adapter.max_cuts == 3
    assert not adapter.training and not adapter.component.weight.requires_grad
    mol = SimpleNamespace(frag_mass="mass", frag_mask="mask", frag_valid="valid")
    first = SimpleNamespace(mol=mol, spec="first", frag_counts="counts", peak_features="features-a")
    wrong = SimpleNamespace(mol=mol, spec="wrong", frag_counts="counts", peak_features="features-b")
    state, fragments = adapter.encode_molecules(first)
    assert adapter(first, state, fragments=fragments) == (mol, "first", ("features-a", True))
    assert adapter(wrong, state, fragments=fragments) == (mol, "wrong", ("features-b", True))
    assert adapter.component.physics.calls == [(mol, "mass", "mask", "valid", "counts", mol)]
    assert adapter.component.calls[-1] == (mol, wrong, "wrong", True, fragments)

    receipt.write(held, held_proof | {"max_cuts": 2})
    with pytest.raises(ValueError, match="held report"):
        open_component(checkpoint, "cpu", held_report=held)
    receipt.write(fit, saved | {"checkpoint": digest, "epoch_owner_visits": 12})
    with pytest.raises(ValueError, match="signed full-owner"):
        open_component(checkpoint, "cpu")
