"""Single-pass Omni backbone extraction for IsoFormer.

Runs `OmniModel` (`Structure`, `Query`, `Emission`) in a single pass with a lightweight forward hook on
`structure.encoder.mol` so per-atom Graphormer states `atom_h` `(rows * L, d_model)` are captured with zero
duplicate Graphormer compute and bit-exact parity with `omni`.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as rematerialize

from casmi.chem import ELEMENT_MASSES
from casmi.e2s.gpumatch import expand
from casmi.forward.kinetics import adduct_tables
from casmi.forward.model import INDEX_FIELDS
from casmi.omni import evaluate as oeval
from casmi.omni.contracts import (
    SPECTRUM_INDEX,
    EdgeTable,
    OmniShape,
    StructureOut,
    lattice_index,
    structure_index,
)
from casmi.omni.model import OmniModel

# The extractor supplies explicit formula validity, including molecule zero's
# real rows. Keep this checkpoint contract tied to the padding-safe path.
ROW_CONTEXT_FORMAT = 1

BACKBONE_MODES = ("none", "heads", "top-gnn", "full")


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
    # Stage 2 optional structure/fragment metadata (default None for Stage 1 test/checkpoint compatibility)
    formula_mol: torch.Tensor | None = None  # (F,) int64 molecule index of each formula row
    formula_vec: torch.Tensor | None = None  # (F, 16) float32 element counts of each formula row
    mol_formula_vec: torch.Tensor | None = None  # (M, 16) int16 each batch molecule's neutral formula
    slot_formula: torch.Tensor | None = None  # (SL,) int64 formula row index of each fragment slot
    frag_lo: torch.Tensor | None = None  # (SL,) int64 lower 64-bit atom mask per fragment
    frag_hi: torch.Tensor | None = None  # (SL,) int64 upper 64-bit atom mask per fragment
    frag_base: torch.Tensor | None = None  # (SL,) int64 base token offset within row
    chunk_row: torch.Tensor | None = None  # (C_chk,) int64 token row of each fragment chunk
    frag_mol: torch.Tensor | None = None  # (SL,) int64 molecule of each fragment slot
    tok_mol: torch.Tensor | None = None  # (T,) int64 molecule of each token
    tok_kind: torch.Tensor | None = None  # (T,) int64 token kind (0 pad, 1 global, 2 heavy atom)
    edge_overflow: torch.Tensor | None = None  # () int64 edge overflow count
    adduct_carrier: torch.Tensor | None = None  # (n_adducts,) float64 carrier mass (NaN if none)
    formula_valid: torch.Tensor | None = None  # (F,) bool live formula-row mask (padding rows have formula_mol == 0!)


def load_frozen_omni(ckpt: Path, device: torch.device) -> OmniModel:
    """Load an omni EMA checkpoint frozen in eval mode (no gradients)."""
    _, net, _ = oeval.network(ckpt, None)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def backbone_trainable_parameters(net: OmniModel, mode: str) -> list[tuple[str, nn.Parameter]]:
    """Select exactly the reachable native parameters opened by a training mode."""
    if mode not in BACKBONE_MODES:
        raise ValueError(f"backbone mode must be one of {BACKBONE_MODES}, got {mode!r}")
    if mode == "none":
        return []
    if net.cfg.emission != "kinetics" or net.query is None or not net.emission.with_table:
        raise ValueError("unfreezing requires Omni kinetics, query, and the native edge table")
    structure = net.structure
    encoder = structure.encoder
    # Kinetics reads the row heads and acquisition/emission. Directed-cut features in the
    # fragment encoder are the bond-cleavage contribution to each formula row.
    modules = [structure.rows, structure.lattice, encoder.cut_mlp, encoder.bond_feat_emb, net.emission]
    if mode == "top-gnn":
        modules.extend((*encoder.mol.layers[-2:], encoder.mol.ln))
    elif mode == "full":
        modules = [structure, net.query, net.emission]
    opened = {id(p) for module in modules if module is not None for p in module.parameters()}
    # IsoFormer reads Q's gate, reliability and kinetic offsets. The native R-only
    # peak-state projection never enters the extracted output.
    if mode == "full" and net.query.state_out is not None:
        opened.difference_update(id(p) for p in net.query.state_out.parameters())
    return [(name, p) for name, p in net.named_parameters() if id(p) in opened]


def configure_unfreeze(net: OmniModel, mode: str, *, checkpoint: bool = False) -> list[tuple[str, nn.Parameter]]:
    """Open the requested parameter groups while keeping Omni's deterministic inference layers."""
    active = backbone_trainable_parameters(net, mode)
    opened = {id(p) for _, p in active}
    net.eval()
    for p in net.parameters():
        p.requires_grad_(id(p) in opened)
        if not p.requires_grad:
            p.grad = None
    net._iso_unfrozen = bool(active)
    net._iso_rematerialize = checkpoint and bool(active)
    return active


def extract_backbone(
    net: OmniModel,
    v: dict[str, torch.Tensor],
    shape: OmniShape,
    hits: int,
    *,
    read: bool = False,
) -> BackboneOut:
    """Read atom and row states, kinetic likelihood, and matched edges from one native pass."""
    trainable = torch.is_grad_enabled() and getattr(net, "_iso_unfrozen", False)
    with torch.set_grad_enabled(trainable):
        return _extract_backbone(net, v, shape, hits, read, trainable and net._iso_rematerialize)


def _structure_with_atoms(net: OmniModel, batch: dict[str, torch.Tensor], v: dict[str, torch.Tensor],
                          shape: OmniShape, s_index: dict[str, torch.Tensor]) -> tuple[StructureOut, torch.Tensor]:
    captured: list[torch.Tensor] = []

    def capture(_module, _args, output):
        captured.append(output[0])

    # Bind the hook to this call, including when checkpoint runs it again in backward.
    with net.structure.encoder.mol.register_forward_hook(capture):
        structure = net.structure(batch, v, shape, s_index)
    if len(captured) != 1:
        raise RuntimeError(f"Expected 1 MoleculeEncoder call, captured {len(captured)}")
    return structure, captured[0]


def _extract_backbone(net: OmniModel, v: dict[str, torch.Tensor], shape: OmniShape, hits: int, read: bool,
                      recompute: bool) -> BackboneOut:
    cfg = net.cfg
    v = net.spectral_views(v)
    b, x = expand(v, shape)
    batch = {k: t.long() if k in INDEX_FIELDS else t for k, t in (b | x).items()}
    s_index = structure_index(x) | (lattice_index(v, shape) if cfg.lattice else {})
    q_index = {k: x[k] for k in SPECTRUM_INDEX}

    if recompute:
        s, tok_h = rematerialize(_structure_with_atoms, net, batch, v, shape, s_index, use_reentrant=False,
                                 preserve_rng_state=False)
    else:
        s, tok_h = _structure_with_atoms(net, batch, v, shape, s_index)
    q = net.query(v, shape, q_index)
    emission_args = (s, q, batch, v, shape, s_index, shape.edges, hits, None)
    if recompute:
        e = rematerialize(net.emission, *emission_args, read=read, use_reentrant=False, preserve_rng_state=False)
    else:
        e = net.emission(*emission_args, read=read)
    if e.table is None or s.row_state is None:
        raise RuntimeError("Backbone omni model must have kinetics emission with edge table and row_state")

    # Derive each batch molecule's neutral formula vector `(M, 16)` int16 from its 0-cut max over formula rows.
    fmol = s_index["formula_mol"].long()
    fvalid = x["formula_valid"].bool()
    fvec = batch["formula_vec"]
    M = s.glob.shape[0]
    E_el = fvec.shape[1]
    mol_fvec = torch.zeros((M, E_el), dtype=torch.int16, device=fvec.device)
    valid_f = fvalid & (fmol >= 0) & (fmol < M)
    mol_fvec.scatter_reduce_(0, fmol.clamp(0, M - 1)[:, None].expand(-1, E_el),
                             torch.where(valid_f[:, None], fvec.to(torch.int16), 0), reduce="amax")

    # Cache 1D scalar adduct carrier masses on the network instance once (tiny float64 CPU tensor)
    carrier = getattr(net, "_iso_adduct_carrier", None)
    if carrier is None:
        tabs = adduct_tables(cfg.adducts)
        c_arr = (tabs["carrier"].astype("float64") * ELEMENT_MASSES[None, :]).sum(axis=-1)
        c_arr[~tabs["has_carrier"]] = float("nan")
        carrier = torch.as_tensor(c_arr, dtype=torch.float64)
        net._iso_adduct_carrier = carrier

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
        formula_mol=fmol,
        formula_vec=fvec.float(),
        mol_formula_vec=mol_fvec,
        slot_formula=s_index["slot_formula"].long(),
        frag_lo=batch["frag_lo"],
        frag_hi=batch["frag_hi"],
        frag_base=batch["frag_base"].long(),
        chunk_row=batch["chunk_row"].long(),
        frag_mol=batch["frag_mol"].long(),
        tok_mol=batch["tok_mol"].long(),
        tok_kind=batch["tok_kind"].long(),
        edge_overflow=e.edge_overflow,
        adduct_carrier=carrier,
        formula_valid=fvalid,
    )
