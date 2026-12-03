"""Single-pass Omni backbone extraction for IsoFormer.

Runs `OmniModel` (`Structure`, `Query`, `Emission`) in a single pass with a lightweight forward hook on
`structure.encoder.mol` so per-atom Graphormer states `atom_h` `(rows * L, d_model)` are captured with zero
duplicate Graphormer compute and bit-exact parity with `omni`.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as rematerialize

from casmi.chem import ELEMENT_MASSES
from casmi.e2s.gpumatch import expand
from casmi.forward.kinetics import adduct_tables
from casmi.forward.model import INDEX_FIELDS
from casmi.forward.peak_mass import truth_peak_mass_loss
from casmi.isoformer.library_routes import NativeRouteIndex
from casmi.molstore import MAX_K
from casmi.omni import evaluate as oeval
from casmi.omni.contracts import (
    SPECTRUM_INDEX,
    EdgeTable,
    OmniShape,
    StructureOut,
    lattice_index,
    structure_index,
)
from casmi.omni.contracts import (
    units as native_units,
)
from casmi.omni.model import OmniModel
from casmi.omni.pathways import FragmentEnergyPathways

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
    carrier_scan: torch.Tensor | None = None  # (Su, 8) float32; physical scan conditions
    carrier_adduct: torch.Tensor | None = None  # (Su,) int64; actual adduct ID
    carrier_enabled: torch.Tensor | None = None  # (Su,) bool; distinct added-heavy-atom carrier
    cut_counts: torch.Tensor | None = None  # (F, MAX_K + 1) float32; fraction of slots at each cut depth
    peak_evidence_offset: torch.Tensor | None = None  # (Pu,) float32; native signal versus uniform noise offset
    peak_mz: torch.Tensor | None = None  # (P_inst,) float64; exact batch["peak_mz"] (zeroed on padding peaks)
    spec_valid: torch.Tensor | None = None  # (S,) bool; exact batch["spec_valid"] (False on padding instances)
    native_gen_loss: torch.Tensor | None = None  # () averaged exact truth-only native physics loss

    fragment_routes: NativeRouteIndex | None = None  # native instance formula -> drawn fragment slots
    omni_r_cell: torch.Tensor | None = None  # optional (cells,) float32 native Omni Readout R_cell score
    instance_ordered_peaks: bool = False  # native expansion groups peaks by instance and puts padding last


def native_fragment_routes(batch: dict[str, torch.Tensor], views: dict[str, torch.Tensor]) -> NativeRouteIndex:
    """Expose gpumatch's existing expanded routes without a second emission pass."""
    inst = batch["spec_mol"].long()
    live = batch["spec_valid"]
    n_rows = torch.where(live, views["m_formulas"][inst], 0).sum()
    n_pairs = torch.where(live, views["m_frags"][inst], 0).sum()
    stride = batch["formula_vec"].shape[0]
    key = batch["row_spec"].long() * stride + batch["row_formula"].long()
    row_key = torch.where(torch.arange(key.numel(), device=key.device) < n_rows, key, torch.iinfo(torch.int64).max)
    return NativeRouteIndex(row_key, batch["pair_row"], batch["pair_frag"], n_pairs)


def load_frozen_omni(ckpt: Path, device: torch.device, *, fragment_energy_pathways: bool = False) -> OmniModel:
    """Load the signed Omni initializer with optional zero-origin energy pathways."""
    _, net, _ = oeval.network(ckpt, None)
    if fragment_energy_pathways:
        attach_energy_pathways(net)
    net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def attach_energy_pathways(net: OmniModel) -> None:
    """Add only the new stem, preserving the signed V4 base weights and random stream."""
    if net.cfg.fragment_pathways or net.cfg.bilateral_scale or net.cfg.missing_peak_scale:
        raise ValueError("native E2E physics requires an original Omni initializer")
    cfg = replace(net.cfg, fragment_pathways="energy")
    with torch.random.fork_rng(devices=[]):
        pathways = FragmentEnergyPathways(cfg.model.d_model, cfg.adducts)
    net.emission.energy_pathways = pathways
    net.cfg = cfg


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
    # Kinetics reads the row heads and acquisition/emission. Directed-cut features and any
    # cascade fragment blocks in the fragment encoder are the bond-cleavage contribution to each formula row.
    modules = [
        structure.rows, structure.lattice, encoder.cut_mlp, encoder.bond_feat_emb,
        encoder.frag_proj, encoder.frag_set, net.emission,
    ]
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
    net.structure.encoder.cascade_checkpoint = checkpoint and bool(active)
    return active


def extract_backbone(
    net: OmniModel,
    v: dict[str, torch.Tensor],
    shape: OmniShape,
    hits: int,
    *,
    read: bool = False,
    carrier_product: bool = False,
    intensity_physics: bool = False,
    physics_mask: torch.Tensor | None = None,
    gen_lin_weight: float = .5,
    gen_veto_weight: float = .5,
    fragment_routes: bool = False,
    omni_readout: bool = False,
    omni_cell_limits: tuple[int, int] | None = None,
) -> BackboneOut:
    """Read atom and row states, kinetic likelihood, and matched edges from one native pass."""
    trainable = torch.is_grad_enabled() and getattr(net, "_iso_unfrozen", False)
    with torch.set_grad_enabled(trainable):
        return _extract_backbone(
            net, v, shape, hits, read, trainable and net._iso_rematerialize, carrier_product, intensity_physics,
            physics_mask, gen_lin_weight, gen_veto_weight, fragment_routes, omni_readout, omni_cell_limits,
        )


def peak_evidence_offset(net: OmniModel, batch: dict[str, torch.Tensor], gate: torch.Tensor) -> torch.Tensor:
    """Native per-distinct-peak Bayes evidence offset `log_range - 0.5*log(2*pi*var) - gate` `(Pu,)` float32."""
    with torch.autocast(gate.device.type, enabled=False):
        peak_live = batch["up_valid"]
        slot = torch.where(peak_live, batch["up_spec"], 0)
        domain = batch["u_domain"][slot].long()
        mz = batch["up_mz"].float()
        sig_ppm = net.emission.log_sigma_ppm.float().exp()[domain]
        sig_abs = net.emission.log_sigma_abs.float().exp()[domain]
        var = (sig_ppm * mz * 1e-6).square() + sig_abs.square()
        log_range = torch.log(batch["u_pmz"] + 2.0).float()[slot]
        offset = log_range - 0.5 * torch.log((2 * math.pi) * var) - gate.float()
        return torch.where(peak_live, offset, 0.0)


def carrier_product_metadata(
    net: OmniModel, v: dict[str, torch.Tensor], batch: dict[str, torch.Tensor],
    index: dict[str, torch.Tensor], gate: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Native fragment occurrence and ion conditions, computed once per formula/physical scan/peak."""
    adduct_class = net.emission.observe.adduct_cls
    live = batch["u_valid"]
    adduct = batch["u_adduct"].long()
    known_adduct = (adduct >= 0) & (adduct < adduct_class.shape[0])
    adduct = torch.where(live & known_adduct, adduct, 0)
    cls = adduct_class[adduct]
    charge = batch["u_charge"]
    carrier_mass = v["s_carrier_mass"].float()
    # Kinetics classes 1 (metal), 2 (solvent) and 4 (anion) are the added-heavy-atom carriers.
    # The native second item column also allows radical [M]+/- and atom losses, which lack that carrier.
    enabled = live & known_adduct & (charge.abs() == 1) & torch.isfinite(carrier_mass)
    enabled &= (cls == 1) | (cls == 2) | (cls == 4)
    pmz = batch["u_pmz"].float()
    ce = batch["u_ce"].float()
    finite = torch.isfinite(ce) & (ce > 0.0)
    n_ce = finite.sum(-1)
    known_ce = n_ce > 0
    lo = torch.where(known_ce, torch.where(finite, ce, torch.inf).amin(-1), 0.0)
    hi = torch.where(known_ce, torch.where(finite, ce, -torch.inf).amax(-1), 0.0)
    mean = torch.where(finite, ce, 0.0).sum(-1) / n_ce.clamp_min(1)
    scan = torch.stack([torch.where(enabled, carrier_mass / 50, 0.0), charge.float(), torch.log1p(pmz) / 7,
                        lo / 100, mean / 100, hi / 100, known_ce.float(), (n_ce > 1).float()], dim=-1)
    scan = torch.where(live[:, None], scan, 0.0)

    formula_live = batch["formula_valid"]
    n_formulas = formula_live.shape[0]
    formula = index["slot_formula"].long()
    depth = batch["frag_cuts"].long()
    valid = ((formula >= 0) & (formula < n_formulas) & formula_live[formula.clamp(0, n_formulas - 1)]
             & (depth >= 0) & (depth <= MAX_K))
    bins = MAX_K + 1
    bucket = torch.where(valid, formula * bins + depth, n_formulas * bins)
    counts = torch.zeros(n_formulas * bins + 1, dtype=torch.int32, device=bucket.device)
    counts.scatter_add_(0, bucket, valid.to(counts.dtype))
    count = counts[:-1].reshape(n_formulas, bins).float()
    cut_counts = count / count.sum(-1, keepdim=True).clamp_min(1)

    return {"carrier_scan": scan, "carrier_adduct": adduct, "carrier_enabled": enabled, "cut_counts": cut_counts,
            "peak_evidence_offset": peak_evidence_offset(net, batch, gate)}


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
                      recompute: bool, carrier_product: bool, intensity_physics: bool = False,
                     physics_mask: torch.Tensor | None = None,
                     gen_lin_weight: float = .5, gen_veto_weight: float = .5,
                     fragment_routes: bool = False, omni_readout: bool = False,
                     omni_cell_limits: tuple[int, int] | None = None) -> BackboneOut:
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
    physics_kw = {} if physics_mask is None else {"physics_mask": physics_mask}
    if recompute:
        e = rematerialize(net.emission, *emission_args, read=read, use_reentrant=False,
                          preserve_rng_state=False, **physics_kw)
    else:
        e = net.emission(*emission_args, read=read, **physics_kw)
    native_gen_loss = None
    if physics_mask is not None:
        torch._assert_async((e.edge_overflow == 0) & (e.hit_overflow == 0), "native L_gen match overflow")
        if e.bilateral is None or e.bright_absence is None:
            raise RuntimeError("native L_gen requires the exact conserved emission outputs")
        native_gen_loss = truth_peak_mass_loss(e.spec_ll, e.bilateral.divergence, e.bright_absence,
                                               physics_mask & batch["spec_valid"],
                                               linear_weight=gen_lin_weight, veto_weight=gen_veto_weight)
    if e.table is None or s.row_state is None:
        raise RuntimeError("Backbone omni model must have kinetics emission with edge table and row_state")

    omni_r_cell = None
    if omni_readout and net.readout is not None and shape.units > 0 and shape.cells > 0:
        with torch.no_grad():
            t_r = e.table
            rs_det = s._replace(row_state=s.row_state.detach())
            re_det = e._replace(
                table=t_r._replace(
                    dmz=t_r.dmz.detach(),
                    ppm=t_r.ppm.detach(),
                    log_share=t_r.log_share.detach(),
                )
            )
            omni_r_cell, _ = net.readout(
                rs_det, q, re_det, batch, v, shape, native_units(v, shape), read=True, cell_limits=omni_cell_limits
            )
            omni_r_cell = omni_r_cell.detach().float()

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
        native_gen_loss=native_gen_loss,
        fragment_routes=native_fragment_routes(batch, v) if fragment_routes else None,
        omni_r_cell=omni_r_cell,
        instance_ordered_peaks=True,
        **(
            (
                carrier_product_metadata(net, v, batch, s_index, q.gate)
                | (
                    {
                        **({"peak_mz": batch["peak_mz"]} if "peak_mz" in batch else {}),
                        **({"spec_valid": batch["spec_valid"]} if "spec_valid" in batch else {}),
                    }
                    if intensity_physics
                    else {}
                )
            )
            if carrier_product
            else (
                {
                    "peak_evidence_offset": peak_evidence_offset(net, batch, q.gate),
                    **({"peak_mz": batch["peak_mz"]} if "peak_mz" in batch else {}),
                    **({"spec_valid": batch["spec_valid"]} if "spec_valid" in batch else {}),
                }
                if intensity_physics
                else {}
            )
        ),
    )
