"""Inverse-only fingerprint regularization; shared optimizer policy stays unchanged."""

from __future__ import annotations

import torch

from casmi.inverse.model import GraphTower, InverseModel, MoleculeEncoder, hidden_matrices
from casmi.training import make_optimizers


def fingerprint_encoder(model: InverseModel) -> MoleculeEncoder:
    return model.mol.fp if isinstance(model.mol, GraphTower) else model.mol


def override_fingerprint_decay(
    optimizer: torch.optim.Optimizer, parameter: torch.nn.Parameter, weight_decay: float
) -> None:
    """Isolate one existing AdamW parameter, before any optimizer state is loaded or captured.

    Other parameters keep their policy and order. At zero, even the group dictionaries and device
    learning-rate tensors are untouched, so legacy optimizer checkpoints load without migration.
    """
    if not weight_decay:
        return
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError("fingerprint decay requires its existing AdamW optimizer")
    matches = [g for g in optimizer.param_groups if any(p is parameter for p in g["params"])]
    if len(matches) != 1:
        raise ValueError("fingerprint parameter must belong to exactly one AdamW group")
    group = matches[0]
    if len(group["params"]) == 1:
        group["weight_decay"] = weight_decay
        return
    extra = dict(group, params=[parameter], weight_decay=weight_decay)
    if isinstance(extra["lr"], torch.Tensor):
        extra["lr"] = extra["lr"].clone()
    group["params"] = [p for p in group["params"] if p is not parameter]
    optimizer.add_param_group(extra)


def make_inverse_optimizers(model: InverseModel, cfg) -> list[torch.optim.Optimizer]:
    """Keep the raw (input, output) fingerprint table in AdamW, with explicit optional decay."""
    encoder = fingerprint_encoder(model)
    encoder.fp_bit_dropout = cfg.fp_bit_dropout
    opts = make_optimizers(model, hidden_matrices(model), cfg)
    override_fingerprint_decay(opts[1], encoder.fp_weight, cfg.fp_weight_decay)
    return opts
