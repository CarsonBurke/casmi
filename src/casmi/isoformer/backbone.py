"""Frozen (or stage-2 unfrozen) omni-kin2 backbone extractor for IsoFormer.

Runs `OmniModel` (`Structure`, `Query`, `Emission`) in a single pass with a lightweight forward hook on
`structure.encoder.mol` so per-atom Graphormer states `atom_h` `(rows * L, d_model)` are captured with zero
duplicate Graphormer compute and bit-exact parity with `omni`.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import torch

from casmi.e2s.gpumatch import expand
from casmi.forward.model import INDEX_FIELDS
from casmi.omni import evaluate as oeval
from casmi.omni.contracts import (
    SPECTRUM_INDEX,
    EdgeTable,
    OmniShape,
    lattice_index,
    structure_index,
)
from casmi.omni.model import OmniModel


class BackboneOut(NamedTuple):
    """Everything IsoFormer reads from one forward pass of the omni backbone."""

    # Per-token Graphormer states (rows * L, d_model) before zeroing global tokens:
    # token `mol_tok[m]` is molecule m's global token, `mol_tok[m] + 1 .. + mol_atoms[m]` its heavy atoms.
    tok_h: torch.Tensor
    glob: torch.Tensor  # (M, d_model)
    pair_code: torch.Tensor  # (rows, L, L) uint8
    mol_tok: torch.Tensor  # (M,) int64
    mol_atoms: torch.Tensor  # (M,) int64
    n_mols: torch.Tensor  # () int64
    row_state: torch.Tensor  # (F, d_row)
    spec_ll: torch.Tensor  # (S,) float32 exact kinetic log-likelihood per (candidate, scan) instance
    gate: torch.Tensor  # (Pu,) float32 per distinct peak noise gate from Q
    log_rho: torch.Tensor  # (Su,) float32 per distinct spectrum slot log_rho from Q
    table: EdgeTable  # matched (row, peak) kinetic edges
    # Expanded batch index mappings needed to gather edges and instances into IsoFormer's (B_q, K, P) grid.
    peak_u: torch.Tensor  # (P_inst,) int64 instance peak -> distinct peak index
    peak_w: torch.Tensor  # (P_inst,) float32
    peak_spec: torch.Tensor  # (P_inst,) int64 instance peak -> instance index
    inst_spec: torch.Tensor  # (S,) int64 instance -> distinct spectrum slot index
    u_valid: torch.Tensor  # (Su,) bool
    up_spec: torch.Tensor  # (Pu,) int64 distinct peak -> distinct spectrum slot index
    up_valid: torch.Tensor  # (Pu,) bool


def load_frozen_omni(ckpt: Path, device: torch.device) -> OmniModel:
    """Load an omni EMA checkpoint frozen in eval mode (no gradients)."""
    _, net, _ = oeval.network(ckpt, None)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@torch.no_grad()
def extract_backbone(
    net: OmniModel,
    v: dict[str, torch.Tensor],
    shape: OmniShape,
    hits: int,
    *,
    read: bool = False,
) -> BackboneOut:
    """Single-pass frozen extraction of Graphormer atom states, row states, kinetic spec_ll and EdgeTable."""
    cfg = net.cfg
    b, x = expand(v, shape)
    batch = {k: t.long() if k in INDEX_FIELDS else t for k, t in (b | x).items()}
    s_index = structure_index(x) | (lattice_index(v, shape) if cfg.lattice else {})
    q_index = {k: x[k] for k in SPECTRUM_INDEX}

    captured: list[torch.Tensor] = []

    def _capture_mol(_mod, _inp, output):
        # MoleculeEncoder.forward returns (x_flat, glob) where x_flat is (rows * L, d_model)
        captured.append(output[0])

    handle = net.structure.encoder.mol.register_forward_hook(_capture_mol)
    try:
        s = net.structure(batch, v, shape, s_index)
    finally:
        handle.remove()

    if len(captured) != 1:
        raise RuntimeError(f"Expected 1 MoleculeEncoder call, captured {len(captured)}")
    tok_h = captured[0]

    q = net.query(v, shape, q_index)
    e = net.emission(s, q, batch, v, shape, s_index, shape.edges, hits, None, read=read)
    if e.table is None or s.row_state is None:
        raise RuntimeError("Backbone omni model must have kinetics emission with edge table and row_state")

    return BackboneOut(
        tok_h=tok_h,
        glob=s.glob,
        pair_code=b["pair_code"],
        mol_tok=batch["mol_tok"],
        mol_atoms=batch["mol_atoms"],
        n_mols=v["n"][0].long(),
        row_state=s.row_state,
        spec_ll=e.spec_ll.float(),
        gate=q.gate.float(),
        log_rho=q.log_rho.float(),
        table=e.table,
        peak_u=batch["peak_u"].long(),
        peak_w=batch["peak_w"].float(),
        peak_spec=batch["peak_spec"].long(),
        inst_spec=batch["inst_spec"].long(),
        u_valid=x["u_valid"],
        up_spec=x["up_spec"].long(),
        up_valid=x["up_valid"],
    )
