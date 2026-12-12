"""Inverse-only fingerprint regularization; shared optimizer policy stays unchanged."""

from __future__ import annotations

import torch

from casmi.inverse.model import CrossAttention, GraphTower, InverseModel, MoleculeEncoder, hidden_matrices
from casmi.training import make_optimizers
from casmi.transformer import TransformerBlock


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


def muon_parity(model: torch.nn.Module) -> tuple[dict[int, float], dict[int, int]]:
    """modded-nanogpt's Muon treatment of each transformer block, as (lr_scale, blocks) for `make_optimizers`: the
    fused qkv (and a cross-attention's kv) orthogonalised as separate Q, K, V matrices, and the MLP output projection
    (c_proj) stepped at twice the input projection's (c_fc's) rate, where the shape scale alone gives it half."""
    shape_scale = lambda w: max(1.0, w.shape[0] / w.shape[1]) ** 0.5  # noqa: E731  (casmi.optim.Muon's)
    lr_scale, blocks = {}, {}
    for m in model.modules():
        if isinstance(m, TransformerBlock):
            blocks[id(m.qkv.weight)] = 3
            fc, proj = m.ffn[0].weight, m.ffn[-1].weight
            lr_scale[id(proj)] = 2 * shape_scale(fc) / shape_scale(proj)
        elif isinstance(m, CrossAttention):
            blocks[id(m.kv.weight)] = 2
    return lr_scale, blocks


def make_inverse_optimizers(model: InverseModel, cfg) -> list[torch.optim.Optimizer]:
    """Keep the raw (input, output) fingerprint table in AdamW, with explicit optional decay; with `muon_parity`,
    the hidden matrices as `muon_parity` says."""
    encoder = fingerprint_encoder(model)
    encoder.fp_bit_dropout = cfg.fp_bit_dropout
    lr_scale, blocks = muon_parity(model) if cfg.muon_parity else ({}, {})
    opts = make_optimizers(model, hidden_matrices(model, getattr(cfg, "adam_io", False)), cfg, lr_scale=lr_scale,
                           blocks=blocks)
    override_fingerprint_decay(opts[1], encoder.fp_weight, cfg.fp_weight_decay)
    return opts
