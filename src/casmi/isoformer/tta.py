"""Shared-structure Test-Time Adaptation (TTA) for frozen IsoFormer-E2E checkpoints.

Reuses the condition-independent Omni structure trunk (Graphormer + Fragment encoder +
Cascade + RowHead) and IsoFormer molecule projections (mol_tokens, row_h, struct_bias)
ONCE per batch, then evaluates compact physical nuisance views through the lightweight
Query + Emission + Readout + IsoFormer head:

1. Mass calibration (`delta_ppm`, `sigma_scale`): compensates for neutral-domain
   E180 offset (+2.181 ppm pos / -1.019 ppm neg) and tight sigma_ppm (3.018 ppm)
   on QTOF, Orbitrap, and timsTOF NP spectra.
2. Grass-safe peak filtering / reweighting (`soft`, `clip`, `power`): removes or
   downweights <0.5% / <1% / <2% timsTOF noise grass while keeping peak indices
   100% aligned with precomputed subformula annotations, RAG library sidecars, and
   library topology routes, and updating the kinetic detection floor physically.
3. Collision-energy physics (`CE_eff` per-scan EM for CE=NaN on H1/NP500; low-E
   stepped-CE mixture weights, individual stepped views, and CE-drop energy inference
   on stepped [20, 40, 60] timsTOF NPs).
4. Candidate-permutation-invariant dead/ringing scan veto: suppresses scans with
   near-zero subformula/kinetic explanation across ALL K candidates of a bag before
   Q_bag, scan_smin veto pooling, and all-scan likelihood aggregation.

All cross-candidate reductions (EM weights, dead-scan scores, view weights) are
strictly symmetric in candidate order, preserving SwapGuard by construction.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from casmi.chem import ELEMENT_MASSES
from casmi.e2s.gpumatch import expand
from casmi.forward.kinetics import N_ENERGIES, adduct_tables
from casmi.forward.model import INDEX_FIELDS
from casmi.forward.tta import infer_query_shared_em, infer_scan_shared_em, marginalize_lse
from casmi.inverse.annotate import A_MATCHED
from casmi.isoformer.backbone import (
    BackboneOut,
    _structure_with_atoms,
    carrier_product_metadata,
    native_fragment_routes,
    peak_evidence_offset,
)
from casmi.isoformer.data import PrecomputedBagCPU, build_peak_bag
from casmi.isoformer.library import LibraryEvidence, LibraryReadoutOut
from casmi.isoformer.library_route_plan import NativeRoutePlan, assert_route_layout, staged_site_features
from casmi.isoformer.library_topology import JointSiteContext
from casmi.isoformer.model import IsoFormer, IsoFormerOut, PeakBag, compute_peak_atom_membership
from casmi.kernels.gather import gather
from casmi.omni.contracts import (
    SPECTRUM_INDEX,
    EdgeTable,
    EmissionOut,
    OmniShape,
    QueryOut,
    StructureOut,
    lattice_index,
    structure_index,
)
from casmi.omni.contracts import units as native_units
from casmi.omni.model import OmniModel
from casmi.omni.query import Layout as QueryLayout
from casmi.spectra import MAX_CE_VALUES


@dataclass(frozen=True)
class E2EViewSpec:
    """One physical test-time nuisance view for E2E-TTA."""

    name: str
    delta_ppm: float = 0.0
    sigma_scale: float = 1.0
    ce_mode: str = "stock"  # stock | nan | fill_nan | shift | step_idx | step_nan | step_low_pi | step_high_pi
    ce_value: float = 0.0
    grass_mode: str = "none"  # none | soft | clip | power
    grass_param: float = 0.01
    grass_min_peaks: int = 8
    veto_dead_scans: bool = False
    veto_min_expl: float = 0.10
    veto_good_thresh: float = 0.25
    disable_rag: bool = False


class E2EStructureCache(NamedTuple):
    """Condition-independent Omni structure + IsoFormer molecule states cached ONCE per batch."""

    v_base: dict[str, torch.Tensor]
    b_base: dict[str, torch.Tensor]
    x_base: dict[str, torch.Tensor]
    batch_base: dict[str, torch.Tensor]
    s_index: dict[str, torch.Tensor]
    q_index: dict[str, torch.Tensor]
    structure: StructureOut
    tok_h: torch.Tensor
    mol_fvec: torch.Tensor
    adduct_carrier: torch.Tensor
    # IsoFormer molecule-side caches (independent of spectrum view!)
    tok_adapt: torch.Tensor
    mol_tokens: torch.Tensor
    mol_valid: torch.Tensor
    mol_n_tok: torch.Tensor
    row_h_dtype: torch.dtype
    row_h: torch.Tensor
    # Base unit topology
    cand_mol: torch.Tensor
    cand_valid: torch.Tensor
    struct_bias: torch.Tensor | None
    cand_formula_id: torch.Tensor | None


@torch.no_grad()
def encode_e2e_structure(
    net: OmniModel,
    model: IsoFormer,
    v: dict[str, torch.Tensor],
    shape: OmniShape,
    pre: PrecomputedBagCPU | None = None,
    cand_formula_id: torch.Tensor | None = None,
) -> E2EStructureCache:
    """Run the condition-independent Omni structure trunk and IsoFormer molecule unpack ONCE per batch."""
    cfg = net.cfg
    v_base = net.spectral_views(v)
    b_base, x_base = expand(v_base, shape)
    batch_base = {k: t.long() if k in INDEX_FIELDS else t for k, t in (b_base | x_base).items()}
    s_index = structure_index(x_base) | (lattice_index(v_base, shape) if cfg.lattice else {})
    q_index = {k: x_base[k] for k in SPECTRUM_INDEX}

    s, tok_h = _structure_with_atoms(net, batch_base, v_base, shape, s_index)
    if s.row_state is None:
        raise RuntimeError("Backbone omni model must expose row_state for E2E-TTA")

    fmol = s_index["formula_mol"].long()
    fvalid = x_base["formula_valid"].bool()
    fvec = batch_base["formula_vec"]
    M = s.glob.shape[0]
    E_el = fvec.shape[1]
    mol_fvec = torch.zeros((M, E_el), dtype=torch.int16, device=fvec.device)
    valid_f = fvalid & (fmol >= 0) & (fmol < M)
    mol_fvec.scatter_reduce_(
        0,
        fmol.clamp(0, M - 1)[:, None].expand(-1, E_el),
        torch.where(valid_f[:, None], fvec.to(torch.int16), 0),
        reduce="amax",
    )

    carrier = getattr(net, "_iso_adduct_carrier", None)
    if carrier is None:
        tabs = adduct_tables(cfg.adducts)
        c_arr = (tabs["carrier"].astype("float64") * ELEMENT_MASSES[None, :]).sum(axis=-1)
        c_arr[~tabs["has_carrier"]] = float("nan")
        carrier = torch.as_tensor(c_arr, dtype=torch.float64)
        net._iso_adduct_carrier = carrier

    # Minimal dummy BackboneOut for IsoFormer molecule unpack & row states (purely structure-side!)
    max_atoms_hint = pre.max_atoms if pre is not None else None
    dummy_bb = BackboneOut(
        tok_h=tok_h,
        glob=s.glob,
        pair_code=b_base["pair_code"],
        mol_tok=batch_base["mol_tok"],
        mol_atoms=batch_base["mol_atoms"],
        n_mols=v_base["n"][0].long(),
        row_state=s.row_state,
        spec_ll=torch.empty(0, device=tok_h.device),
        gate=torch.empty(0, device=tok_h.device),
        log_rho=torch.empty(0, device=tok_h.device),
        table=None,  # type: ignore[arg-type]
        peak_u=batch_base["peak_u"].long(),
        peak_w=batch_base["peak_w"].float(),
        peak_spec=batch_base["peak_spec"].long(),
        inst_spec=batch_base["inst_spec"].long(),
        u_valid=x_base["u_valid"],
        up_spec=x_base["up_spec"].long(),
        up_valid=x_base["up_valid"],
        formula_mol=fmol,
        formula_vec=fvec.float(),
        mol_formula_vec=mol_fvec,
        slot_formula=s_index["slot_formula"].long(),
        frag_lo=batch_base["frag_lo"],
        frag_hi=batch_base["frag_hi"],
        frag_base=batch_base["frag_base"].long(),
        chunk_row=batch_base["chunk_row"].long(),
        frag_mol=batch_base["frag_mol"].long(),
        tok_mol=batch_base["tok_mol"].long(),
        tok_kind=batch_base["tok_kind"].long(),
        formula_valid=fvalid,
    )
    tok_adapt, mol_tokens, mol_valid, mol_n_tok = model._unpack_molecules(dummy_bb, max_atoms_hint=max_atoms_hint)
    row_dtype = torch.get_autocast_dtype(tok_h.device.type) if torch.is_autocast_enabled(tok_h.device.type) else torch.float32
    row_h = model._build_row_states(dummy_bb, tok_adapt, row_dtype)

    u = native_units(v_base, shape)
    U, K_mem, C = shape.units, shape.members, shape.cands
    B_q = U * K_mem
    cand_mol = u.mol[:, None, :].expand(U, K_mem, C).reshape(B_q, C)
    cand_valid = u.live.reshape(B_q, C)
    struct_bias = model._compute_struct_bias(mol_tokens, cand_mol, cand_formula_id)

    return E2EStructureCache(
        v_base=v_base,
        b_base=b_base,
        x_base=x_base,
        batch_base=batch_base,
        s_index=s_index,
        q_index=q_index,
        structure=s,
        tok_h=tok_h,
        mol_fvec=mol_fvec,
        adduct_carrier=carrier,
        tok_adapt=tok_adapt,
        mol_tokens=mol_tokens,
        mol_valid=mol_valid,
        mol_n_tok=mol_n_tok,
        row_h_dtype=row_dtype,
        row_h=row_h,
        cand_mol=cand_mol,
        cand_valid=cand_valid,
        struct_bias=struct_bias,
        cand_formula_id=cand_formula_id,
    )


def transform_ce_slots(
    s_ce: torch.Tensor,
    u_valid: torch.Tensor,
    *,
    ce_mode: str,
    ce_value: float = 0.0,
    inferred_ce: torch.Tensor | None = None,
) -> torch.Tensor:
    """Transform `(Su, MAX_CE_VALUES)` collision energy tensor according to `ce_mode`."""
    if inferred_ce is not None:
        return inferred_ce.to(device=s_ce.device, dtype=s_ce.dtype)
    if ce_mode == "stock" or ce_mode in ("step_low_pi", "step_high_pi"):
        return s_ce
    ce = s_ce.float().clone()
    Su, M = ce.shape
    finite = torch.isfinite(ce) & (ce > 0.0)
    n_ce = finite.sum(dim=1)
    is_nan = (n_ce == 0) & u_valid
    is_single = (n_ce == 1) & u_valid
    is_stepped = (n_ce >= 2) & u_valid

    if ce_mode == "nan":
        return torch.full_like(ce, math.nan)
    if ce_mode == "fill_nan":
        fill = torch.full_like(ce, math.nan)
        fill[:, 0] = float(ce_value)
        return torch.where(is_nan[:, None], fill, ce)
    if ce_mode == "shift":
        shifted = torch.where(finite, (ce + float(ce_value)).clamp(min=2.0, max=150.0), ce)
        return torch.where(is_single[:, None], shifted, ce)
    if ce_mode == "step_nan":
        nan_row = torch.full_like(ce, math.nan)
        return torch.where(is_stepped[:, None], nan_row, ce)
    if ce_mode == "step_idx":
        j = int(round(ce_value))
        srt = torch.sort(torch.where(finite, ce, torch.inf), dim=1).values
        idx = torch.clamp(torch.full((Su,), j, dtype=torch.long, device=ce.device), max=(n_ce - 1).clamp(min=0))
        picked = srt.gather(1, idx[:, None]).squeeze(1)
        single = torch.full_like(ce, math.nan)
        single[:, 0] = torch.where(torch.isfinite(picked), picked, math.nan)
        return torch.where(is_stepped[:, None], single, ce)
    raise ValueError(f"unknown ce_mode={ce_mode!r}")


def transform_grass_peaks(
    p_w: torch.Tensor,
    up_spec: torch.Tensor,
    up_valid: torch.Tensor,
    n_slots: int,
    *,
    grass_mode: str,
    grass_param: float = 0.01,
    grass_min_peaks: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Candidate-blind grass filtering/reweighting on distinct spectrum peaks `(Pu,)`.

    Returns `(w_new (Pu,) float32, keep_mask (Pu,) bool)`.
    """
    if grass_mode == "none":
        return p_w.float(), up_valid.clone()

    dev = p_w.device
    w = torch.where(up_valid, p_w.float().clamp(min=0.0), 0.0)
    sp = up_spec.long().clamp(0, n_slots - 1)
    w_max = torch.zeros(n_slots, dtype=torch.float32, device=dev)
    w_max.scatter_reduce_(0, sp, w, reduce="amax", include_self=True)
    denom = w_max[sp].clamp(min=1e-12)
    # p_w is proportional to I^0.5 (PEAK_POWER=0.5), so rel_I = (w / w_max)^2.
    rel_i = (w / denom).square()

    if grass_mode == "soft":
        w_new = w * (rel_i / (rel_i + float(grass_param)))
        keep = up_valid.clone()
    elif grass_mode == "power":
        w_new = torch.where(up_valid & (w > 0), (w / denom).clamp(min=0.0).pow(2.0 * float(grass_param)), 0.0)
        keep = up_valid.clone()
    elif grass_mode == "clip":
        # Always retain at least top `grass_min_peaks` peaks per non-empty scan so sparse scans never collapse.
        # Compute per-slot rank by descending weight deterministically.
        key = torch.where(up_valid, sp.double() * 4.0 + (1.0 - (w / denom).double()), 4.0 * n_slots + 4.0)
        order = torch.argsort(key, stable=True)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.shape[0], device=dev)
        slot_counts = torch.zeros(n_slots, dtype=torch.long, device=dev)
        slot_counts.index_add_(0, sp, up_valid.long())
        slot_starts = torch.cumsum(slot_counts, 0) - slot_counts
        rank = inv - slot_starts[sp]
        keep = up_valid & ((rel_i >= float(grass_param)) | (rank < int(grass_min_peaks)))
        w_new = torch.where(keep, w, 0.0)
    else:
        raise ValueError(f"unknown grass_mode={grass_mode!r}")

    w_sum = torch.zeros(n_slots, dtype=torch.float32, device=dev)
    w_sum.index_add_(0, sp, torch.where(keep, w_new, 0.0))
    norm = w_sum[sp]
    w_out = torch.where(keep & (norm > 0), w_new / norm.clamp(min=1e-12), torch.where(keep, w, 0.0))
    return w_out, keep


@torch.no_grad()
def _run_query_with_peak_mask(
    net: OmniModel,
    v_view: dict[str, torch.Tensor],
    shape: OmniShape,
    q_index: dict[str, torch.Tensor],
    keep_mask: torch.Tensor,
) -> QueryOut:
    """Run `net.query` on kept peaks only (compacted layout) and scatter outputs back to full `Pu`."""
    up_valid = q_index["up_valid"]
    if torch.equal(keep_mask, up_valid):
        return net.query(v_view, shape, q_index)

    dev = keep_mask.device
    Su, Pu = shape.uspectra, shape.upeaks
    sp = q_index["up_spec"].long().clamp(0, Su - 1)
    # Compact kept peaks in original order (which is already slot-major, m/z-sorted).
    kept_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
    n_kept = kept_idx.shape[0]
    if n_kept == 0:
        return net.query(v_view, shape, q_index)

    new_s_peaks = torch.zeros(Su, dtype=v_view["s_peaks"].dtype, device=dev)
    new_s_peaks.index_add_(0, sp[kept_idx], torch.ones(n_kept, dtype=v_view["s_peaks"].dtype, device=dev))

    new_p_mz = torch.zeros_like(v_view["p_mz"])
    new_p_w = torch.zeros_like(v_view["p_w"])
    new_p_mz[:n_kept] = v_view["p_mz"][kept_idx]
    new_p_w[:n_kept] = v_view["p_w"][kept_idx]

    new_up_valid = torch.arange(Pu, device=dev) < n_kept
    new_up_spec = torch.full((Pu,), Su, dtype=q_index["up_spec"].dtype, device=dev)
    new_up_spec[:n_kept] = sp[kept_idx].to(q_index["up_spec"].dtype)
    new_u_valid = new_s_peaks > 0

    v_comp = dict(v_view)
    v_comp["p_mz"] = new_p_mz
    v_comp["p_w"] = new_p_w
    v_comp["s_peaks"] = new_s_peaks
    if "s_raw_peaks" in v_comp:
        v_comp["s_raw_peaks"] = torch.minimum(v_comp["s_raw_peaks"], new_s_peaks.to(v_comp["s_raw_peaks"].dtype))

    q_idx_comp = {
        "u_valid": new_u_valid,
        "up_spec": new_up_spec,
        "up_valid": new_up_valid,
    }
    q_comp = net.query(v_comp, shape, q_idx_comp)

    # Scatter per-peak outputs (gate, state, peak_h) back to the original peak positions!
    gate_full = torch.zeros_like(q_comp.gate)
    gate_full[kept_idx] = q_comp.gate[:n_kept]
    state_full = None
    if q_comp.state is not None:
        state_full = torch.zeros_like(q_comp.state)
        state_full[kept_idx] = q_comp.state[:n_kept]
    peak_h_full = None
    if q_comp.peak_h is not None:
        peak_h_full = torch.zeros_like(q_comp.peak_h)
        peak_h_full[kept_idx] = q_comp.peak_h[:n_kept]

    return q_comp._replace(
        gate=gate_full,
        state=state_full,
        peak_h=peak_h_full,
        peak_valid=keep_mask,
    )


def _override_stepped_log_pi(
    spec,
    s_ce: torch.Tensor,
    u_valid: torch.Tensor,
    *,
    mode: str,
):
    """Adjust stepped-CE mixture weights `log_pi` (e.g. low-energy or high-energy tilted)."""
    if mode not in ("step_low_pi", "step_high_pi"):
        return spec
    finite = torch.isfinite(s_ce) & (s_ce > 0.0)
    n_ce = finite.sum(dim=1)
    is_stepped = (n_ce >= 2) & u_valid
    if not bool(is_stepped.any()):
        return spec
    dev = s_ce.device
    Su = s_ce.shape[0]
    k = torch.arange(N_ENERGIES, device=dev)[None, :].expand(Su, N_ENERGIES)
    n_eff = n_ce.clamp(min=1, max=N_ENERGIES)[:, None]
    live = k < n_eff
    # Weights proportional to (n_eff - k) for low-energy tilt (3:2:1 = [0.50, 0.333, 0.167] for n=3),
    # or (k + 1) for high-energy tilt ([0.167, 0.333, 0.50]).
    raw_w = torch.where(live, (n_eff - k).float() if mode == "step_low_pi" else (k + 1).float(), 0.0)
    w = raw_w / raw_w.sum(dim=1, keepdim=True).clamp(min=1.0)
    new_lpi = torch.where(live, torch.log(w.clamp(min=1e-30)), spec.log_pi)
    lpi = torch.where(is_stepped[:, None], new_lpi, spec.log_pi)
    return spec._replace(log_pi=lpi)


@torch.no_grad()
def _run_emission_view(
    net: OmniModel,
    s: StructureOut,
    q: QueryOut,
    batch_view: dict[str, torch.Tensor],
    v_view: dict[str, torch.Tensor],
    shape: OmniShape,
    s_index: dict[str, torch.Tensor],
    hits: int,
    *,
    delta_ppm: float = 0.0,
    sigma_scale: float = 1.0,
    ce_mode: str = "stock",
    need_table: bool = True,
) -> EmissionOut:
    """Run `net.emission` with view-specific `(offset_ppm, log_sigma_ppm)` and optional stepped `log_pi`."""
    em = net.emission
    per_peak, gate_cap = q.gate.float(), q.gate_cap
    gate = gather(per_peak[:, None], batch_view["peak_u"])[:, 0]
    spec = em.spectrum_terms(batch_view, v_view, q)
    spec = _override_stepped_log_pi(spec, batch_view["u_ce"], batch_view["u_valid"], mode=ce_mode)

    offset = em.offset_ppm if delta_ppm == 0.0 else em.offset_ppm + float(delta_ppm)
    log_sig = em.log_sigma_ppm if sigma_scale == 1.0 else em.log_sigma_ppm + math.log(float(sigma_scale))
    measure = (offset, log_sig, em.log_sigma_abs)

    want_table = bool(need_table and em.with_table)
    out = em.observe(
        s.row_terms,
        spec,
        gate,
        measure,
        batch_view,
        shape.edges,
        hits,
        table=want_table,
        norm=s.norm,
        bilateral=bool(need_table and em.bilateral),
        veto=bool(need_table and em.veto),
    )
    table = None
    if want_table:
        t = out["table"] | {"table_row": out["table"]["row"]}
        table = EdgeTable(**{k: t[k] for k in EdgeTable._fields})
    return EmissionOut(
        out["spec_ll"],
        out["noise_gate"],
        out["logit_absmax"],
        out["edges"],
        out["edge_overflow"],
        out["hit_overflow"],
        table,
        out["logit_cap"],
        gate_cap,
        out.get("bilateral"),
        out.get("bright_absence"),
    )


@torch.no_grad()
def _peak_evidence_offset_view(
    net: OmniModel,
    batch_view: dict[str, torch.Tensor],
    gate: torch.Tensor,
    *,
    sigma_scale: float = 1.0,
) -> torch.Tensor:
    """Exact `peak_evidence_offset` with view `sigma_scale`."""
    if sigma_scale == 1.0:
        return peak_evidence_offset(net, batch_view, gate)
    with torch.autocast(gate.device.type, enabled=False):
        peak_live = batch_view["up_valid"]
        slot = torch.where(peak_live, batch_view["up_spec"], 0)
        domain = batch_view["u_domain"][slot].long()
        mz = batch_view["up_mz"].float()
        sig_ppm = net.emission.log_sigma_ppm.float().exp()[domain] * float(sigma_scale)
        sig_abs = net.emission.log_sigma_abs.float().exp()[domain]
        var = (sig_ppm * mz * 1e-6).square() + sig_abs.square()
        log_range = torch.log(batch_view["u_pmz"] + 2.0).float()[slot]
        offset = log_range - 0.5 * torch.log((2 * math.pi) * var) - gate.float()
        return torch.where(peak_live, offset, 0.0)


@torch.no_grad()
def compute_dead_scan_mask(
    bag: PeakBag,
    *,
    min_expl: float = 0.10,
    good_thresh: float = 0.25,
) -> torch.Tensor:
    """Strictly candidate-permutation-invariant dead/ringing scan mask `(B_q, S_bag)` bool (True = keep).

    For every bag `b` and scan `s` in `0..S_bag-1`, computes the maximum across all valid
    candidates `k` of the subformula-explained peak weight fraction on scan `s`.
    A scan is vetoed ONLY if the bag has >=2 valid scans, the bag's best scan reaches
    `>= good_thresh`, and this scan's best candidate explanation is `< min_expl`.
    """
    B_q, K, P = bag.inst_peak.shape
    S_bag = bag.scan_valid.shape[1]
    dev = bag.mz.device
    keep = bag.scan_valid.clone()
    if bag.ann_table is None or bag.cand_ann_idx is None:
        return keep

    with torch.autocast(dev.type, enabled=False):
        ann_m_tbl = (bag.ann_table[:, A_MATCHED : A_MATCHED + 1] > 0).float()
        ann_idx = bag.cand_ann_idx.clamp(0, bag.ann_table.shape[0] - 1)
        matched = F.embedding(ann_idx, ann_m_tbl).squeeze(-1)  # (B_q, K, P)
        w = bag.w.float() * bag.valid.float()  # (B_q, P)
        s_onehot = F.one_hot(bag.scan_idx.clamp(0, S_bag - 1), S_bag).float() * bag.valid[..., None].float()  # (B_q, P, S)
        scan_w_tot = (w[..., None] * s_onehot).sum(dim=1)  # (B_q, S)
        # (B_q, K, P) * (B_q, 1, P) -> matmul with (B_q, P, S) -> (B_q, K, S)
        expl_ks = torch.bmm(matched * w[:, None, :], s_onehot)  # (B_q, K, S)
        expl_frac = expl_ks / scan_w_tot[:, None, :].clamp(min=1e-8)  # (B_q, K, S)
        expl_frac = torch.where(bag.cand_valid[:, :, None], expl_frac, torch.full_like(expl_frac, -1.0))
        # Candidate-permutation-invariant max across K!
        max_expl_s = expl_frac.amax(dim=1)  # (B_q, S)
        max_expl_s = torch.where(bag.scan_valid & (scan_w_tot > 0), max_expl_s, torch.full_like(max_expl_s, -1.0))
        best_in_bag = max_expl_s.amax(dim=1, keepdim=True)  # (B_q, 1)
        n_valid_scans = bag.scan_valid.sum(dim=1, keepdim=True)
        is_dead = bag.scan_valid & (n_valid_scans >= 2) & (best_in_bag >= good_thresh) & (max_expl_s < min_expl)
        # Safety: never drop ALL scans of a bag
        surviving = (bag.scan_valid & ~is_dead).sum(dim=1, keepdim=True)
        keep = torch.where(surviving > 0, bag.scan_valid & ~is_dead, bag.scan_valid)
    return keep


@torch.no_grad()
def _forward_isoformer_cached(
    model: IsoFormer,
    scache: E2EStructureCache,
    bb: BackboneOut,
    bag: PeakBag,
    *,
    library_features: LibraryEvidence | None = None,
    route_plan: NativeRoutePlan | None = None,
    route_peak_valid: torch.Tensor | None = None,
    active_rows: torch.Tensor | None = None,
    edge_limit: int | None = None,
    capture_rho_out: list[torch.Tensor] | None = None,
) -> IsoFormerOut:
    """Run IsoFormer forward reusing `tok_adapt`, `mol_tokens`, `row_h`, and `struct_bias` from `scache`."""
    B_q, K, P = bag.inst_peak.shape
    dev = bag.mz.device

    if route_plan is not None and route_plan.active_count:
        assert_route_layout(
            route_plan,
            bag.inst_peak,
            bag.cand_mol,
            bag.valid if route_peak_valid is None else route_peak_valid,
            bag.cand_valid,
        )

    if active_rows is None:
        active_q = bag.cand_valid.any(dim=1) & bag.valid.any(dim=1)
        if not active_q.all():
            active_rows = torch.nonzero(active_q, as_tuple=False).squeeze(-1)

    if active_rows is not None and active_rows.numel() != B_q:
        idx = active_rows
        if idx.numel() == 0:
            if capture_rho_out is not None:
                capture_rho_out.append(torch.zeros((B_q, bag.all_scan_valid.shape[1]), dtype=torch.float32, device=dev))
            z = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
            w1 = torch.ones((B_q,), dtype=torch.float32, device=dev)
            za = torch.zeros((B_q,), dtype=torch.float32, device=dev) if model.absent_head is not None else None
            return IsoFormerOut(z, z, z, z, w1, None, za)
        sub_fields = []
        for fname, t in zip(PeakBag._fields, bag, strict=True):
            if t is None or not isinstance(t, torch.Tensor) or fname in ("ann_table", "max_atoms", "fp_idx", "fp_val", "fp_off", "ce_dropped"):
                sub_fields.append(t)
            else:
                sub_fields.append(t.index_select(0, idx))
        sub_bag = PeakBag(*sub_fields)
        sub_library = None if library_features is None else LibraryEvidence(
            *(None if field is None else field.index_select(0, idx) for field in library_features)
        )
        sub_sb = None if scache.struct_bias is None else scache.struct_bias.index_select(0, idx)
        sub_rho_box: list[torch.Tensor] | None = [] if capture_rho_out is not None else None
        sub_out = _forward_active_cached(
            model, scache, bb, sub_bag, sub_sb,
            library_features=sub_library, route_plan=route_plan,
            route_rows=idx, route_bags=B_q, edge_limit=edge_limit,
            capture_rho_out=sub_rho_box,
        )
        if capture_rho_out is not None and sub_rho_box:
            full_rho = torch.zeros((B_q, bag.all_scan_valid.shape[1]), dtype=torch.float32, device=dev)
            full_rho[idx] = sub_rho_box[0].float()
            capture_rho_out.append(full_rho)
        score = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
        ll_w = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
        w_eff = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
        r_iso = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
        w_ll = torch.ones((B_q,), dtype=torch.float32, device=dev)
        score[idx] = sub_out.score.float()
        ll_w[idx] = sub_out.ll_weighted.float()
        w_eff[idx] = sub_out.w_eff.float()
        r_iso[idx] = sub_out.r_iso.float()
        w_ll[idx] = sub_out.w_ll.float()
        za = None
        if sub_out.z_absent is not None:
            za = torch.zeros((B_q,), dtype=torch.float32, device=dev)
            za[idx] = sub_out.z_absent.float()
        return IsoFormerOut(score, ll_w, w_eff, r_iso, w_ll, None, za)

    return _forward_active_cached(
        model, scache, bb, bag, scache.struct_bias,
        library_features=library_features, route_plan=route_plan,
        edge_limit=edge_limit,
        capture_rho_out=capture_rho_out,
    )


@torch.no_grad()
def _forward_active_cached(
    model: IsoFormer,
    scache: E2EStructureCache,
    bb: BackboneOut,
    bag: PeakBag,
    struct_bias: torch.Tensor | None,
    *,
    library_features: LibraryEvidence | None = None,
    route_plan: NativeRoutePlan | None = None,
    route_rows: torch.Tensor | None = None,
    route_bags: int | None = None,
    edge_limit: int | None = None,
    capture_rho_out: list[torch.Tensor] | None = None,
) -> IsoFormerOut:
    """Exact replica of `IsoFormer._forward_active` reusing cached molecule states."""
    B_q, K, P = bag.inst_peak.shape
    d, H = model.cfg.d_model, model.cfg.n_heads
    dev = bag.mz.device

    mol_tokens = scache.mol_tokens
    mol_valid = scache.mol_valid
    mol_n_tok = scache.mol_n_tok

    # 2. Candidate-independent multi-scan Q_bag
    q_peak, q_sum, q_peak_q, q_sum_q, cos, sin, scan_bias, rho_all, w_ll = model._encode_query_bag(bag)
    if capture_rho_out is not None:
        capture_rho_out.append(rho_all.float())

    # 3. Dual-grounded (B_q, K, P, d) cell binding (reuse row_h!)
    row_h = scache.row_h if scache.row_h.dtype == q_peak.dtype else scache.row_h.to(q_peak.dtype)
    stream_a, has_grid, lm_grid, ok, carrier_delta, phys_ctx, t_live, rp = model._stream_a_edges(
        bb, bag, q_peak, row_h, edge_limit
    )
    use_topology = model.library_topology is not None and library_features is not None
    use_joint_routes = use_topology and model.cfg.library_route_events != "none"
    frag_prob = (
        compute_peak_atom_membership(bb, t_live, rp, bag.inst_peak, has_grid, ok, mol_tokens.shape[1])
        if model.cfg.frag_atom_mask or (use_topology and not use_joint_routes)
        else None
    )
    stream_b = model.peak_atom(
        q_peak, mol_tokens, mol_valid, mol_n_tok, bag.cand_mol, bag.cand_valid,
        frag_prob=frag_prob, peak_has=has_grid,
    )

    cell = model.cell_q(q_peak)[:, None, :, :] + stream_a + stream_b
    if model.ann_proj is not None and bag.ann_table is not None and bag.cand_ann_idx is not None:
        from casmi.isoformer.model import _ann_table_to_features

        ann_emb = model.ann_proj(_ann_table_to_features(bag.ann_table).to(cell.dtype))
        ann_idx = bag.cand_ann_idx.clamp(0, ann_emb.shape[0] - 1)
        cell = cell + F.embedding(ann_idx, ann_emb) * ok[..., None].to(cell.dtype)
    if model.comp_proj is not None:
        comp = model._hard_ctx_competition(has_grid, lm_grid, bag.ctx_mask, ok)
        cell = cell + model.comp_proj(comp.to(cell.dtype))
    h = F.gelu(model.cell_ln(cell)) * ok[..., None].to(cell.dtype)
    if library_features is not None:
        residual = model.library(h, library_features, bag.valid, bag.cand_valid)
        h = h + residual.to(h.dtype) * ok[..., None]

    ax_scan_bias = scan_bias.detach()
    cos_r = cos.repeat_interleave(K, dim=0)
    sin_r = sin.repeat_interleave(K, dim=0)
    ax_struct_bias = struct_bias.detach() if struct_bias is not None else None
    for layer in model.ax_layers:
        h = layer(
            h,
            model.rope,
            cos_r,
            sin_r,
            bag.valid,
            bag.scan_idx,
            ax_scan_bias,
            bag.cand_valid,
            bag.ctx_mask,
            ax_struct_bias,
            mol_tokens=mol_tokens if layer.atom_cross is not None else None,
            mol_valid=mol_valid if layer.atom_cross is not None else None,
            mol_n_tok=mol_n_tok if layer.atom_cross is not None else None,
            cand_mol=bag.cand_mol if layer.atom_cross is not None else None,
        )
    h = model.ax_ln(h)

    with torch.autocast(dev.type, enabled=False):
        hf = h.float()
        log_w = torch.log(bag.w.clamp(min=1e-8))[:, None, :]
        a_logits = model.pool_attn(hf) + model.pool_attn_w[None, None, None, :] * log_w[..., None]
        a_logits = a_logits.masked_fill(~ok[..., None], -1e9)
        a_w = torch.softmax(a_logits, dim=2) * ok[..., None].float()
        val = model.pool_val(hf).view(B_q, K, P, H, d // H)
        peak_pool = (a_w[..., None] * val).sum(dim=2).reshape(B_q, K, d)

        S_bag = bag.scan_valid.shape[1]
        s_emb = model.scan_score(hf)
        s_idx = bag.scan_idx[:, None, :, None].expand(B_q, K, P, 1)
        s_onehot = F.one_hot(s_idx.squeeze(-1).clamp(0, S_bag - 1), S_bag).float() * ok[..., None].float()
        s_cnt = s_onehot.sum(dim=2).clamp(min=1.0)
        s_has = (s_onehot.sum(dim=2) > 0) & bag.cand_valid[:, :, None]
        s_mean_emb = torch.matmul(s_onehot.transpose(-1, -2), s_emb) / s_cnt[..., None]

        n_s = s_has.sum(dim=2, keepdim=True).clamp(min=1).float()
        scan_mean = (s_mean_emb * s_has[..., None].float()).sum(dim=2) / n_s
        s_for_min = torch.where(s_has[..., None], s_mean_emb, torch.full_like(s_mean_emb, 1e4))
        s_for_max = torch.where(s_has[..., None], s_mean_emb, torch.full_like(s_mean_emb, -1e4))
        has_any_s = s_has.any(dim=2, keepdim=True).float()
        scan_smin = -torch.logsumexp(-s_for_min, dim=2) * has_any_s
        scan_smax = torch.logsumexp(s_for_max, dim=2) * has_any_s

        pooled = model.post_pool_proj(torch.cat([peak_pool, scan_mean, scan_smin, scan_smax], dim=-1))
        fit_summary = (
            model._compute_fit_summary(bag, has_grid, ok)
            if (model.fit_summary_proj is not None or model.absent_head is not None)
            else None
        )
        if model.fit_summary_proj is not None and fit_summary is not None:
            pooled = pooled + model.fit_summary_proj(fit_summary) * bag.cand_valid[..., None].float()
        core_for_absent = None
        s_int = None
        r_int = None
        if model.intensity_physics is not None and phys_ctx is not None:
            peak_readout_core, inst_arrays = phys_ctx
            pooled_phys, core_for_absent, s_int, r_int = model.intensity_physics.readout_features(
                bb, inst_arrays, peak_readout_core, bag.inst_for_all, bag.all_scan_valid,
                bag.all_scan_ll, rho_all, bag.cand_valid, bag.ctx_mask,
            )
            pooled = pooled + pooled_phys
        con_out = None
        if model.mol_contrastive is not None:
            con_out = model.mol_contrastive(
                q_peak_q, q_sum_q, bag.valid, mol_tokens, mol_valid,
                bag.cand_mol, bag.cand_valid, bag.ctx_mask, bag.cand_formula_id,
                fp_idx=bag.fp_idx, fp_val=bag.fp_val, fp_off=bag.fp_off,
            )
            pooled = pooled + con_out.pooled_delta
        r_omni = None
        if model.omni_r_scale is not None and model.omni_r_proj is not None and bb.omni_r_cell is not None:
            n_full_q = route_bags if route_bags is not None else B_q
            ro_full = bb.omni_r_cell.float().reshape(n_full_q, K)
            ro = ro_full.index_select(0, route_rows) if route_rows is not None else ro_full
            cv_f = bag.cand_valid.float()
            ro = ro * cv_f
            ctx_ok = bag.ctx_mask & bag.cand_valid
            has_ctx = ctx_ok.any(dim=1, keepdim=True)
            ro_best = torch.where(ctx_ok, ro, torch.full_like(ro, -1e9)).amax(dim=1, keepdim=True)
            ro_gap = torch.where(bag.cand_valid & has_ctx, ro - ro_best, 0.0)
            if bag.cand_formula_id is not None:
                vf = bag.cand_formula_id >= 0
                same_f = (bag.cand_formula_id[:, :, None] == bag.cand_formula_id[:, None, :]) & vf[:, :, None] & vf[:, None, :]
                sf_ctx = same_f & ctx_ok[:, None, :]
                has_sf = sf_ctx.any(dim=2)
                sf_best = torch.where(sf_ctx, ro[:, None, :], torch.full((1, 1, 1), -1e9, device=dev)).amax(dim=2)
                ro_fgap = torch.where(bag.cand_valid & has_sf, ro - sf_best, 0.0)
            else:
                ro_fgap = ro_gap
            ro_feat = torch.stack(
                [ro.clamp(-25.0, 25.0) / 5.0, ro_gap.clamp(-25.0, 25.0) / 5.0, ro_fgap.clamp(-25.0, 25.0) / 5.0],
                dim=-1,
            ) * cv_f[..., None]
            r_omni = (model.omni_r_scale.float() * ro) * cv_f
            pooled = pooled + model.omni_r_proj(ro_feat) * cv_f[..., None]
        ev_emb = model._compute_ev_embed(bag)
        if ev_emb is not None:
            pooled = pooled + ev_emb
        lib_out = None
        if model.library_donor is not None and library_features is not None:
            lib_out = model.library_donor.forward_detailed(
                library_features, bag.valid, bag.cand_valid, bag.ctx_mask, bag.w, bag.cand_formula_id,
            )
            pooled = pooled + lib_out.pooled
        if model.post_cand is not None:
            pooled = model.post_cand(pooled, bag.cand_valid, bag.ctx_mask, struct_bias=struct_bias)
        r_iso = model.readout_head(pooled).squeeze(-1)
        if carrier_delta is not None:
            r_iso = r_iso + carrier_delta
        if r_int is not None:
            r_iso = r_iso + r_int
        if con_out is not None:
            r_iso = r_iso + con_out.r_con
        if r_omni is not None:
            r_iso = r_iso + r_omni
        if lib_out is not None and lib_out.r_lib is not None:
            r_iso = r_iso + lib_out.r_lib
        r_iso = r_iso * bag.cand_valid.float()

        s_tot = bag.n_scans_total.clamp(min=0.0)
        eff_n = s_tot / (1.0 + s_tot / model.cfg.scan_sat)
        w_eff_q = w_ll * eff_n
        ll_avg = (bag.all_scan_ll * rho_all[:, None, :]).sum(dim=-1)
        ll_weighted = (w_eff_q[:, None] * ll_avg) * bag.cand_valid.float()
        w_eff = w_eff_q[:, None].expand(B_q, K) * bag.cand_valid.float()
        score = ll_weighted + r_iso
        z_absent = (
            model._compute_absent_logit(
                q_sum, pooled, fit_summary, score, r_iso, ll_avg, w_eff_q, bag,
                core_for_absent=core_for_absent, lib_out=lib_out,
            )
            if (model.absent_head is not None and fit_summary is not None)
            else None
        )
        if z_absent is not None and con_out is not None and con_out.absent_delta is not None:
            z_absent = z_absent + con_out.absent_delta

        if use_topology:
            routes = staged = None
            if use_joint_routes and route_plan is not None:
                live = model.cfg.library_route_events == "live"
                if route_plan.active_count:
                    staged = staged_site_features(
                        rp.dead, t_live.table_row, rp.pi, route_plan,
                        bags=route_bags or B_q, candidates=K, peaks=P, live_pi=live,
                    )
                    if route_rows is not None:
                        staged = staged.index_select(0, route_rows)
                else:
                    staged = r_iso.new_zeros((B_q, K, 4))
            elif use_joint_routes:
                routes = JointSiteContext(
                    bb.fragment_routes, bb.frag_lo, bb.frag_hi, bb.peak_spec, t_live, rp,
                    bag.inst_peak, has_grid & ok, bb.formula_vec.shape[0],
                )
            r_iso = r_iso + model.library_topology(
                frag_prob, library_features, bag.valid, bag.cand_valid, routes=routes,
                live_pi=model.cfg.library_route_events == "live", staged_features=staged,
            )
            score = ll_weighted + r_iso

    return IsoFormerOut(
        score=score,
        ll_weighted=ll_weighted,
        w_eff=w_eff,
        r_iso=r_iso,
        w_ll=w_ll,
        peak_grounding=None,
        z_absent=z_absent,
        lib_out=lib_out if (lib_out is not None and lib_out.s_analog is not None) else None,
        s_int=s_int,
        gen_loss=None,
        s_con=con_out.s_con if con_out is not None else None,
    )


@torch.no_grad()
def evaluate_e2e_view(
    net: OmniModel,
    model: IsoFormer,
    scache: E2EStructureCache,
    shape: OmniShape,
    hits: int,
    pre: PrecomputedBagCPU | None,
    view: E2EViewSpec,
    *,
    p_max: int | None = None,
    library_features: LibraryEvidence | None = None,
    route_plan: NativeRoutePlan | None = None,
    ctx_mask_override: torch.Tensor | None = None,
    inferred_ce: torch.Tensor | None = None,
    return_backbone_ll: bool = False,
    capture_stock_out: dict | None = None,
) -> tuple[IsoFormerOut, BackboneOut | None]:
    """Evaluate one `E2EViewSpec` reusing the cached Omni structure and IsoFormer molecule states."""
    mcfg = model.cfg
    v_view = dict(scache.v_base)
    batch_view = dict(scache.batch_base)
    q_index_view = dict(scache.q_index)

    # 1. Collision energy transform
    new_s_ce = transform_ce_slots(
        scache.v_base["s_ce"],
        scache.q_index["u_valid"],
        ce_mode=view.ce_mode,
        ce_value=view.ce_value,
        inferred_ce=inferred_ce,
    )
    if new_s_ce is not scache.v_base["s_ce"]:
        v_view["s_ce"] = new_s_ce
        batch_view["u_ce"] = new_s_ce
        batch_view["ce"] = new_s_ce[batch_view["inst_spec"]]

    # 2. Grass peak reweighting / clipping (preserves peak indices for 100% RAG/topology alignment!)
    w_new, keep_up = transform_grass_peaks(
        scache.v_base["p_w"],
        scache.q_index["up_spec"],
        scache.q_index["up_valid"],
        shape.uspectra,
        grass_mode=view.grass_mode,
        grass_param=view.grass_param,
        grass_min_peaks=view.grass_min_peaks,
    )
    is_grass_modified = view.grass_mode != "none"
    if is_grass_modified:
        v_view["p_w"] = w_new
        batch_view["up_w"] = w_new
        batch_view["up_valid"] = keep_up
        batch_view["peak_w"] = w_new[batch_view["peak_u"]]

    # 3. Lightweight Query + Emission + Readout (Structure trunk NOT re-run!)
    q = _run_query_with_peak_mask(net, v_view, shape, q_index_view, keep_up)
    e = _run_emission_view(
        net,
        scache.structure,
        q,
        batch_view,
        v_view,
        shape,
        scache.s_index,
        hits,
        delta_ppm=view.delta_ppm,
        sigma_scale=view.sigma_scale,
        ce_mode=view.ce_mode,
    )

    omni_r_cell = None
    if mcfg.use_omni_readout and net.readout is not None and shape.units > 0 and shape.cells > 0:
        t_r = e.table
        assert t_r is not None
        rs_det = scache.structure._replace(row_state=scache.structure.row_state.detach())
        re_det = e._replace(
            table=t_r._replace(
                dmz=t_r.dmz.detach(),
                ppm=t_r.ppm.detach(),
                log_share=t_r.log_share.detach(),
            )
        )
        b_ro = batch_view
        if is_grass_modified and view.grass_mode == "clip":
            # Mask clipped grass peaks out of OmniReadout's softmax via padding instance index
            keep_inst_pk = keep_up[batch_view["peak_u"]]
            b_ro = dict(batch_view)
            b_ro["peak_spec"] = torch.where(keep_inst_pk, batch_view["peak_spec"], v_view["n"][1].to(batch_view["peak_spec"].dtype))
        omni_r_cell, _ = net.readout(
            rs_det, q, re_det, b_ro, v_view, shape, native_units(v_view, shape), read=True
        )
        omni_r_cell = omni_r_cell.detach().float()

    extra_bb: dict[str, torch.Tensor] = {}
    if mcfg.use_carrier_product:
        extra_bb.update(carrier_product_metadata(net, v_view, batch_view, scache.s_index, q.gate))
        if view.sigma_scale != 1.0:
            extra_bb["peak_evidence_offset"] = _peak_evidence_offset_view(net, batch_view, q.gate, sigma_scale=view.sigma_scale)
    elif mcfg.intensity_physics:
        extra_bb["peak_evidence_offset"] = _peak_evidence_offset_view(net, batch_view, q.gate, sigma_scale=view.sigma_scale)
    if mcfg.intensity_physics:
        if "peak_mz" in batch_view:
            extra_bb["peak_mz"] = batch_view["peak_mz"]
        if "spec_valid" in batch_view:
            extra_bb["spec_valid"] = batch_view["spec_valid"]

    bb = BackboneOut(
        tok_h=scache.tok_h,
        glob=scache.structure.glob,
        pair_code=scache.b_base["pair_code"],
        mol_tok=batch_view["mol_tok"],
        mol_atoms=batch_view["mol_atoms"],
        n_mols=v_view["n"][0].long(),
        row_state=scache.structure.row_state,
        spec_ll=e.spec_ll.float(),
        gate=q.gate.float(),
        log_rho=q.log_rho.float(),
        table=e.table,
        peak_u=batch_view["peak_u"].long(),
        peak_w=batch_view["peak_w"].float(),
        peak_spec=batch_view["peak_spec"].long(),
        inst_spec=batch_view["inst_spec"].long(),
        u_valid=scache.x_base["u_valid"],
        up_spec=scache.x_base["up_spec"].long(),
        up_valid=keep_up,
        formula_mol=scache.s_index["formula_mol"].long(),
        formula_vec=batch_view["formula_vec"].float(),
        mol_formula_vec=scache.mol_fvec,
        slot_formula=scache.s_index["slot_formula"].long(),
        frag_lo=batch_view["frag_lo"],
        frag_hi=batch_view["frag_hi"],
        frag_base=batch_view["frag_base"].long(),
        chunk_row=batch_view["chunk_row"].long(),
        frag_mol=batch_view["frag_mol"].long(),
        tok_mol=batch_view["tok_mol"].long(),
        tok_kind=batch_view["tok_kind"].long(),
        edge_overflow=e.edge_overflow,
        adduct_carrier=scache.adduct_carrier,
        formula_valid=scache.x_base["formula_valid"].bool(),
        omni_r_cell=omni_r_cell,
        instance_ordered_peaks=True,
        **extra_bb,
    )

    eff_p_max = mcfg.p_max if p_max is None else p_max
    bag, _u = build_peak_bag(
        v_view,
        bb,
        shape,
        p_max=eff_p_max,
        s_max=mcfg.s_max,
        ctx_k=mcfg.ctx_k,
        peak_dropout=0.0,
        compute_ann=mcfg.use_subformula_ann,
        pre=pre,
    )
    if scache.cand_formula_id is not None:
        bag = bag._replace(cand_formula_id=scache.cand_formula_id)
    if ctx_mask_override is not None:
        bag = bag._replace(ctx_mask=ctx_mask_override)

    # Mask clipped grass peaks out of PeakBag while keeping indices aligned with ann/RAG/topology!
    if is_grass_modified and view.grass_mode == "clip" and pre is not None:
        bag_keep = keep_up[pre.bag_up] & bag.valid
        # Never zero out an entire active bag
        any_kept = bag_keep.any(dim=1, keepdim=True)
        bag_keep = torch.where(any_kept, bag_keep, bag.valid)
        bag = bag._replace(valid=bag_keep, w=torch.where(bag_keep, bag.w, 0.0))

    # Candidate-permutation-invariant dead/ringing scan veto
    if view.veto_dead_scans and pre is not None:
        keep_scan = compute_dead_scan_mask(bag, min_expl=view.veto_min_expl, good_thresh=view.veto_good_thresh)
        if not bool(torch.equal(keep_scan, bag.scan_valid)):
            pk_scan_ok = keep_scan.gather(1, bag.scan_idx.clamp(0, keep_scan.shape[1] - 1))
            new_valid = bag.valid & pk_scan_ok
            any_v = new_valid.any(dim=1, keepdim=True)
            new_valid = torch.where(any_v, new_valid, bag.valid)
            # Also drop those dead slots from `all_scan_valid`!
            # Map scan_slot -> dead flag per bag
            dead_bag_slots = bag.scan_valid & ~keep_scan  # (B_q, S_bag)
            all_valid = bag.all_scan_valid.clone()
            for b_i in range(bag.all_scan_valid.shape[0]):
                if dead_bag_slots[b_i].any():
                    dead_sids = pre.scan_slot[b_i][dead_bag_slots[b_i]]
                    is_dead_all = (pre.all_slot[b_i][:, None] == dead_sids[None, :]).any(dim=1)
                    cand_av = all_valid[b_i] & ~is_dead_all
                    if cand_av.any():
                        all_valid[b_i] = cand_av
            new_n_scans = all_valid.float().sum(dim=1)
            bag = bag._replace(
                valid=new_valid,
                w=torch.where(new_valid, bag.w, 0.0),
                scan_valid=keep_scan,
                all_scan_valid=all_valid,
                n_scans_total=new_n_scans,
            )

    lib_use = None if view.disable_rag else library_features
    rp_use = None if view.disable_rag else route_plan
    rho_box: list[torch.Tensor] | None = [] if capture_stock_out is not None else None
    res = _forward_isoformer_cached(
        model, scache, bb, bag,
        library_features=lib_use,
        route_plan=rp_use,
        route_peak_valid=pre.bag_valid if pre is not None else None,
        capture_rho_out=rho_box,
    )
    if capture_stock_out is not None and rho_box:
        B_q_c, K_c = bag.cand_valid.shape
        S_all_c = bag.all_scan_valid.shape[1]
        inst_for_all_c = bag.inst_for_all
        if inst_for_all_c is None and pre is not None and pre.cell_slot_inst is not None:
            cell_grid_c = torch.arange(B_q_c * K_c, device=bag.cand_valid.device).view(B_q_c, K_c)
            inst_for_all_c = pre.cell_slot_inst[
                cell_grid_c[:, :, None], pre.all_slot[:, None, :].expand(B_q_c, K_c, S_all_c)
            ]
        if inst_for_all_c is not None:
            has_all_c = (inst_for_all_c >= 0) & bag.all_scan_valid[:, None, :] & bag.cand_valid[:, :, None]
            capture_stock_out["q_stock"] = q
            capture_stock_out["anchor"] = E2EStockAnchor(
                w_eff=res.w_eff.float(),
                rho_all=rho_box[0].float(),
                r_iso=res.r_iso.float(),
                inst_for_all=inst_for_all_c,
                has_all=has_all_c,
                cand_valid=bag.cand_valid,
                z_absent=res.z_absent,
            )
    return res, (bb if return_backbone_ll else None)


class E2EStockAnchor(NamedTuple):
    """Cached stock IsoFormer residual & scan-aggregation weights for ultra-fast LL-only TTA views.

    Because `IsoFormerOut.score == ll_weighted + r_iso` with `ll_weighted = w_eff * sum_s rho_all[s] * spec_ll[s]`,
    evaluating decoupled physical likelihood views via lightweight `Query + Emission` ONLY (zero Structure trunk,
    zero OmniReadout, zero IsoFormer!) keeps `r_iso` 100% in-distribution while running at ~5% the cost of a stock pass.
    """

    w_eff: torch.Tensor          # (B_q, K) float32
    rho_all: torch.Tensor        # (B_q, S_all) float32
    r_iso: torch.Tensor          # (B_q, K) float32
    inst_for_all: torch.Tensor   # (B_q, K, S_all) int64
    has_all: torch.Tensor        # (B_q, K, S_all) bool
    cand_valid: torch.Tensor     # (B_q, K) bool
    z_absent: torch.Tensor | None


@torch.no_grad()
def evaluate_e2e_ll_only_view(
    net: OmniModel,
    scache: E2EStructureCache,
    anchor: E2EStockAnchor,
    shape: OmniShape,
    hits: int,
    view: E2EViewSpec,
    *,
    inferred_ce: torch.Tensor | None = None,
    q_precomputed: QueryOut | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ultra-fast decoupled-LL TTA view: runs ONLY `Query + Emission` (zero Structure/Readout/IsoFormer!).

    Returns `(score (B_q, K), ll_weighted (B_q, K))` where `score = anchor.r_iso + ll_weighted`.
    """
    v_view = dict(scache.v_base)
    batch_view = dict(scache.batch_base)
    q_index_view = dict(scache.q_index)

    new_s_ce = transform_ce_slots(
        scache.v_base["s_ce"],
        scache.q_index["u_valid"],
        ce_mode=view.ce_mode,
        ce_value=view.ce_value,
        inferred_ce=inferred_ce,
    )
    if new_s_ce is not scache.v_base["s_ce"]:
        v_view["s_ce"] = new_s_ce
        batch_view["u_ce"] = new_s_ce
        batch_view["ce"] = new_s_ce[batch_view["inst_spec"]]

    w_new, keep_up = transform_grass_peaks(
        scache.v_base["p_w"],
        scache.q_index["up_spec"],
        scache.q_index["up_valid"],
        shape.uspectra,
        grass_mode=view.grass_mode,
        grass_param=view.grass_param,
        grass_min_peaks=view.grass_min_peaks,
    )
    if view.grass_mode != "none":
        v_view["p_w"] = w_new
        batch_view["up_w"] = w_new
        batch_view["up_valid"] = keep_up
        batch_view["peak_w"] = w_new[batch_view["peak_u"]]

    if q_precomputed is not None and view.ce_mode == "stock" and view.grass_mode == "none" and inferred_ce is None:
        q = q_precomputed
    else:
        q = _run_query_with_peak_mask(net, v_view, shape, q_index_view, keep_up)
    e = _run_emission_view(
        net,
        scache.structure,
        q,
        batch_view,
        v_view,
        shape,
        scache.s_index,
        hits,
        delta_ppm=view.delta_ppm,
        sigma_scale=view.sigma_scale,
        ce_mode=view.ce_mode,
        need_table=False,
    )
    with torch.autocast(anchor.w_eff.device.type, enabled=False):
        ll_inst = e.spec_ll.float()
        ll_src = torch.where(anchor.has_all, ll_inst[anchor.inst_for_all.clamp(min=0)], 0.0)
        ll_avg = (ll_src * anchor.rho_all[:, None, :]).sum(dim=-1)
        ll_weighted = (anchor.w_eff * ll_avg) * anchor.cand_valid.float()
        score = ll_weighted + anchor.r_iso
    return score, ll_weighted


@torch.no_grad()
def capture_stock_anchor(
    model: IsoFormer,
    scache: E2EStructureCache,
    bb_stock: BackboneOut,
    res_stock: IsoFormerOut,
    shape: OmniShape,
    pre: PrecomputedBagCPU | None,
    *,
    p_max: int | None = None,
    ctx_mask_override: torch.Tensor | None = None,
) -> E2EStockAnchor:
    """Capture `E2EStockAnchor` (`w_eff, rho_all, r_iso, inst_for_all`) from the stock pass."""
    mcfg = model.cfg
    eff_p_max = mcfg.p_max if p_max is None else p_max
    bag, _ = build_peak_bag(
        scache.v_base,
        bb_stock,
        shape,
        p_max=eff_p_max,
        s_max=mcfg.s_max,
        ctx_k=mcfg.ctx_k,
        peak_dropout=0.0,
        compute_ann=mcfg.use_subformula_ann,
        pre=pre,
    )
    if scache.cand_formula_id is not None:
        bag = bag._replace(cand_formula_id=scache.cand_formula_id)
    if ctx_mask_override is not None:
        bag = bag._replace(ctx_mask=ctx_mask_override)
    B_q, K = bag.cand_valid.shape
    S_all = bag.all_scan_valid.shape[1]
    dev = bag.cand_valid.device
    # Recompute exact rho_all via _encode_query_bag (only active rows if padded!)
    active_rows = pre.active_rows if (pre is not None and pre.active_rows is not None) else None
    if active_rows is not None and active_rows.numel() < B_q:
        rho_all = torch.zeros((B_q, S_all), dtype=torch.float32, device=dev)
        if active_rows.numel() > 0:
            sub_bag = PeakBag(
                *(
                    field.index_select(0, active_rows)
                    if (isinstance(field, torch.Tensor) and field.dim() >= 1 and field.shape[0] == B_q)
                    else field
                    for field in bag
                )
            )
            _, _, _, _, _, _, _, sub_rho, _ = model._encode_query_bag(sub_bag)
            rho_all[active_rows] = sub_rho.float()
    else:
        _, _, _, _, _, _, _, rho_all, _ = model._encode_query_bag(bag)
        rho_all = rho_all.float()

    inst_for_all = bag.inst_for_all
    if inst_for_all is None:
        cell_grid = torch.arange(B_q * K, device=dev).view(B_q, K)
        if pre is not None and pre.cell_slot_inst is not None:
            inst_for_all = pre.cell_slot_inst[cell_grid[:, :, None], pre.all_slot[:, None, :].expand(B_q, K, S_all)]
        else:
            raise RuntimeError("capture_stock_anchor requires bag.inst_for_all or pre.cell_slot_inst")
    has_all = (inst_for_all >= 0) & bag.all_scan_valid[:, None, :] & bag.cand_valid[:, :, None]
    return E2EStockAnchor(
        w_eff=res_stock.w_eff.float(),
        rho_all=rho_all,
        r_iso=res_stock.r_iso.float(),
        inst_for_all=inst_for_all,
        has_all=has_all,
        cand_valid=bag.cand_valid,
        z_absent=res_stock.z_absent,
    )


def default_ll_only_tta_views() -> tuple[E2EViewSpec, ...]:
    """Ultra-fast decoupled-LL views (`Query + Emission` only, ~5% of stock cost each)."""
    return (
        E2EViewSpec(name="llonly_sig_2p0", sigma_scale=2.0),
        E2EViewSpec(name="llonly_sig_3p0", sigma_scale=3.0),
        E2EViewSpec(name="llonly_sig_4p0", sigma_scale=4.0),
        E2EViewSpec(name="llonly_sig2_ppmm2", delta_ppm=-2.0, sigma_scale=2.0),
        E2EViewSpec(name="llonly_sig3_ppmm2", delta_ppm=-2.0, sigma_scale=3.0),
        E2EViewSpec(name="llonly_sig4_ppmm2", delta_ppm=-2.0, sigma_scale=4.0),
        E2EViewSpec(name="llonly_ppm_m2", delta_ppm=-2.0),
        E2EViewSpec(name="llonly_ppm_m4", delta_ppm=-4.0),
        E2EViewSpec(name="llonly_grass_soft_01", grass_mode="soft", grass_param=0.01),
        E2EViewSpec(name="llonly_grass_soft_01_sig2_ppmm2", delta_ppm=-2.0, sigma_scale=2.0, grass_mode="soft", grass_param=0.01),
        E2EViewSpec(name="llonly_grass_soft_01_sig3_ppmm2", delta_ppm=-2.0, sigma_scale=3.0, grass_mode="soft", grass_param=0.01),
        E2EViewSpec(name="llonly_step_low_pi", ce_mode="step_low_pi"),
        E2EViewSpec(name="llonly_step_nan", ce_mode="step_nan"),
        E2EViewSpec(name="llonly_step_e0", ce_mode="step_idx", ce_value=0.0),
        E2EViewSpec(name="llonly_step_e1", ce_mode="step_idx", ce_value=1.0),
        E2EViewSpec(name="llonly_step_e2", ce_mode="step_idx", ce_value=2.0),
    )


@torch.no_grad()
def infer_per_scan_ce_em_e2e(
    net: OmniModel,
    scache: E2EStructureCache,
    shape: OmniShape,
    hits: int,
    pre: PrecomputedBagCPU,
    *,
    ce_grid: Sequence[float] = (15.0, 30.0, 50.0),
    beta: float = 6.0,
    prior_alpha: float = 0.5,
    n_iters: int = 3,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Candidate-permutation-invariant per-scan latent CE_eff inference for CE=NaN scans.

    Runs ONLY lightweight `net.query + net.emission` (zero Structure trunk, zero Readout,
    zero IsoFormer!) at each `ce in ce_grid` for bags that contain at least one `CE=NaN` scan,
    infers the strictly candidate-order-invariant posterior `pi_s(c)` per scan, and returns
    `inferred_ce (Su, MAX_CE_VALUES)` with `CE_eff*(s) = sum_c pi_s(c) * ce_grid[c]` filled
    into every `CE=NaN` scan slot (leaving known-CE scans unchanged!).
    """
    s_ce = scache.v_base["s_ce"]
    u_valid = scache.q_index["u_valid"]
    n_ce = (torch.isfinite(s_ce) & (s_ce > 0.0)).sum(dim=1)
    is_nan = (n_ce == 0) & u_valid
    if not bool(is_nan.any()):
        return s_ce, None

    dev = s_ce.device
    G = len(ce_grid)
    u = native_units(scache.v_base, shape)
    U, K_mem, C = shape.units, shape.members, shape.cands
    B_q = U * K_mem
    cand_valid = u.live.reshape(B_q, C)
    cell_grid = torch.arange(B_q * C, device=dev).view(B_q, C)

    # Map (cell, slot) -> instance index once
    n_inst = pre.n_inst
    cell_slot_inst = pre.cell_slot_inst
    if cell_slot_inst is None:
        i_cell = scache.v_base["i_cell"][:n_inst].long()
        i_spec = scache.v_base["i_spec"][:n_inst].long()
        live_inst = i_cell < shape.cells
        cell_slot_inst = torch.full((shape.cells, shape.uspectra), -1, dtype=torch.int64, device=dev)
        inst_ids = torch.arange(n_inst, device=dev)
        cell_slot_inst[i_cell[live_inst], i_spec[live_inst]] = inst_ids[live_inst]

    S_all = pre.all_slot.shape[1]
    inst_for_all = cell_slot_inst[
        cell_grid[:, :, None], pre.all_slot[:, None, :].expand(B_q, C, S_all)
    ]  # (B_q, C, S_all)
    has_all = (inst_for_all >= 0) & pre.all_valid[:, None, :] & cand_valid[:, :, None]

    # Collect per-grid-point spec_ll (B_q, C, S_all, G)
    ll_grid = torch.zeros((B_q, C, S_all, G), dtype=torch.float32, device=dev)
    for g_idx, ce_val in enumerate(ce_grid):
        v_g = dict(scache.v_base)
        b_g = dict(scache.batch_base)
        ce_g = transform_ce_slots(s_ce, u_valid, ce_mode="fill_nan", ce_value=float(ce_val))
        v_g["s_ce"] = ce_g
        b_g["u_ce"] = ce_g
        b_g["ce"] = ce_g[b_g["inst_spec"]]
        q_g = net.query(v_g, shape, scache.q_index)
        e_g = _run_emission_view(net, scache.structure, q_g, b_g, v_g, shape, scache.s_index, hits)
        ll_grid[..., g_idx] = torch.where(has_all, e_g.spec_ll.float()[inst_for_all.clamp(min=0)], 0.0)

    # Candidate-permutation-invariant EM per bag on CPU (float64)
    ll_np = ll_grid.cpu().numpy()
    cv_np = cand_valid.cpu().numpy()
    av_np = pre.all_valid.cpu().numpy()
    slots_np = pre.all_slot.cpu().numpy()
    is_nan_np = is_nan.cpu().numpy()
    ce_arr = np.asarray(ce_grid, dtype=np.float64)

    out_ce = s_ce.float().clone().cpu().numpy()
    for b_i in range(B_q):
        vc = np.flatnonzero(cv_np[b_i])
        vs = np.flatnonzero(av_np[b_i])
        if len(vc) == 0 or len(vs) == 0:
            continue
        nan_vs = [si for si in vs if is_nan_np[int(slots_np[b_i, si])]]
        if not nan_vs:
            continue
        sub = ll_np[b_i][np.ix_(vc, nan_vs, np.arange(G))]  # (K_live, S_nan, G)
        _, pi = infer_scan_shared_em(
            sub,
            beta=beta,
            prior_alpha=prior_alpha,
            n_iters=n_iters,
            score_mode="expected",
        )
        ce_star = pi @ ce_arr  # (S_nan,)
        for idx_s, si in enumerate(nan_vs):
            slot = int(slots_np[b_i, si])
            out_ce[slot, :] = np.nan
            out_ce[slot, 0] = float(ce_star[idx_s])

    return torch.from_numpy(out_ce).to(device=dev, dtype=s_ce.dtype), ll_grid


# ---------------------------------------------------------------------------
# Candidate-permutation-invariant view pooling (FP64 NumPy)
# ---------------------------------------------------------------------------


def z_standardize_bag(scores: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Strictly candidate-permutation-invariant per-bag z-standardization."""
    x = np.asarray(scores, dtype=np.float64)
    m = np.isfinite(x) if valid is None else (np.asarray(valid, dtype=bool) & np.isfinite(x))
    if m.sum() < 2:
        return np.where(m, x, np.nan)
    vals = x[m]
    mu = float(np.mean(vals))
    sd = float(np.std(vals))
    if sd < 1e-8:
        return np.where(m, 0.0, np.nan)
    return np.where(m, (x - mu) / sd, np.nan)


def pool_views_em(
    view_scores: np.ndarray,
    *,
    prior: np.ndarray | None = None,
    beta: float = 0.5,
    prior_alpha: float = 1.0,
    n_iters: int = 3,
    score_mode: str = "expected",
) -> tuple[np.ndarray, np.ndarray]:
    """Candidate-permutation-invariant query-shared EM across V views of one bag.

    Args:
        view_scores: (K, V) scores for K candidates across V views.
    Returns:
        (pooled_scores (K,), view_weights (V,)).
    """
    arr = np.asarray(view_scores, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected (K, V) array, got {arr.shape}")
    cand, pi = infer_query_shared_em(
        arr[:, None, :],
        prior=prior,
        beta=beta,
        prior_alpha=prior_alpha,
        n_iters=n_iters,
        score_mode=score_mode,
    )
    return cand, pi


def pool_views_weighted(
    view_scores: np.ndarray,
    weights: Sequence[float],
    *,
    z_norm: bool = False,
) -> np.ndarray:
    """Strictly candidate-permutation-invariant weighted average across views `(K, V)`."""
    arr = np.asarray(view_scores, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if arr.shape[1] != len(w):
        raise ValueError("weights length must match number of views")
    w = w / max(float(np.sum(w)), 1e-30)
    if z_norm:
        arr = np.column_stack([z_standardize_bag(arr[:, j]) for j in range(arr.shape[1])])
    return arr @ w


def default_e2e_tta_views() -> tuple[E2EViewSpec, ...]:
    """Comprehensive diagnostic + production view grid for E2E-TTA evaluation."""
    return (
        E2EViewSpec(name="stock"),
        # Axis 1: Mass calibration (neutral_domain E180 offset/sigma correction)
        E2EViewSpec(name="ppm_m2", delta_ppm=-2.0),
        E2EViewSpec(name="ppm_m4", delta_ppm=-4.0),
        E2EViewSpec(name="ppm_p2", delta_ppm=2.0),
        E2EViewSpec(name="sig_1p5", sigma_scale=1.5),
        E2EViewSpec(name="sig_2p0", sigma_scale=2.0),
        E2EViewSpec(name="sig2_ppmm2", delta_ppm=-2.0, sigma_scale=2.0),
        # Axis 2: Grass filtering / intensity reweighting
        E2EViewSpec(name="grass_soft_01", grass_mode="soft", grass_param=0.01),
        E2EViewSpec(name="grass_clip_005", grass_mode="clip", grass_param=0.005, grass_min_peaks=8),
        E2EViewSpec(name="grass_clip_01", grass_mode="clip", grass_param=0.01, grass_min_peaks=8),
        E2EViewSpec(name="grass_clip_02", grass_mode="clip", grass_param=0.02, grass_min_peaks=8),
        E2EViewSpec(name="grass_pow_075", grass_mode="power", grass_param=0.75),
        # Axis 3: Collision energy (NaN CE grid + stepped-CE decomposition & low-E tilt + CE-drop)
        E2EViewSpec(name="ce_15", ce_mode="fill_nan", ce_value=15.0),
        E2EViewSpec(name="ce_30", ce_mode="fill_nan", ce_value=30.0),
        E2EViewSpec(name="ce_50", ce_mode="fill_nan", ce_value=50.0),
        E2EViewSpec(name="step_low_pi", ce_mode="step_low_pi"),
        E2EViewSpec(name="step_nan", ce_mode="step_nan"),
        E2EViewSpec(name="step_e0", ce_mode="step_idx", ce_value=0.0),
        E2EViewSpec(name="step_e1", ce_mode="step_idx", ce_value=1.0),
        E2EViewSpec(name="step_e2", ce_mode="step_idx", ce_value=2.0),
        E2EViewSpec(name="ce_nan_all", ce_mode="nan"),
        # Axis 4: Dead / ringing scan veto
        E2EViewSpec(name="veto_dead", veto_dead_scans=True),
        # Combined physical candidates
        E2EViewSpec(name="grass_clip_01_step_low", ce_mode="step_low_pi", grass_mode="clip", grass_param=0.01, grass_min_peaks=8),
        E2EViewSpec(name="grass_soft_01_sig2_ppmm2", delta_ppm=-2.0, sigma_scale=2.0, grass_mode="soft", grass_param=0.01),
    )


E2E_TTA_MODES: tuple[str, ...] = ("prod_v1", "fast_v1", "fast_v2_step_e3", "fast_v2_step_e3_nan")


@torch.no_grad()
def score_e2e_tta_prod_v1(
    net: OmniModel,
    model: IsoFormer,
    v: dict[str, torch.Tensor],
    shape: OmniShape,
    hits: int,
    pre: PrecomputedBagCPU | None,
    *,
    enabled: bool = True,
    mode: str = "prod_v1",  # prod_v1 | fast_v1 | fast_v2_step_e3 | fast_v2_step_e3_nan
    p_max: int | None = None,
    library_features: LibraryEvidence | None = None,
    route_plan: NativeRoutePlan | None = None,
    cand_formula_id: torch.Tensor | None = None,
    ctx_mask_override: torch.Tensor | None = None,
) -> IsoFormerOut:
    """Production shared-structure E2E-TTA (`prod_v1` / `fast_v1` / `fast_v2_step_e3` / `fast_v2_step_e3_nan`).

    Runs `OmniModel.structure` + IsoFormer molecule unpack ONCE per batch, computes stock `IsoFormer`
    (preserving `r_iso` in-distribution and exact `z_absent` C3 calibration), and applies strictly
    candidate-permutation-invariant, query-only CE-regime physical nuisance marginalization:
      - `stepped-CE` (`>=2` finite CEs on any scan):
        - `prod_v1` / `fast_v1`: `0.40 * llonly_sig3_ppmm2 + 0.30 * step_low_pi + 0.30 * step_nan`
        - `fast_v2_step_e3`: `(step_e0 + step_e1 + step_e2) / 3` (uniform 3-energy readout over stepped components)
        - `fast_v2_step_e3_nan`: `0.25 * (step_e0 + step_e1 + step_e2 + step_nan)` (3-energy + NaN hedge)
      - `single-CE`:
        - `prod_v1`: `0.50 * llonly_sig3_ppmm2 + 0.50 * grass_soft_01`
        - `fast_v1` / `fast_v2_*`: `0.50 * llonly_sig3_ppmm2 + 0.50 * llonly_grass_soft_01_sig3_ppmm2`
      - `CE=NaN`:
        `0.50 * llonly_sig3_ppmm2 + 0.50 * llonly_grass_soft_01_sig3_ppmm2`

    When `enabled=False`, executes exact stock scoring with zero overhead.
    """
    if enabled and mode not in E2E_TTA_MODES:
        raise ValueError(f"unknown E2E-TTA mode={mode!r}; expected one of {E2E_TTA_MODES}")
    scache = encode_e2e_structure(net, model, v, shape, pre=pre, cand_formula_id=cand_formula_id)
    stock_cap: dict = {}
    res_stock, bb_stock = evaluate_e2e_view(
        net,
        model,
        scache,
        shape,
        hits,
        pre,
        E2EViewSpec(name="stock"),
        p_max=p_max,
        library_features=library_features,
        route_plan=route_plan,
        ctx_mask_override=ctx_mask_override,
        return_backbone_ll=enabled,
        capture_stock_out=(stock_cap if enabled else None),
    )
    if not enabled:
        return res_stock
    q_stock = stock_cap.get("q_stock")
    if "anchor" in stock_cap:
        anchor = stock_cap["anchor"]
    else:
        assert bb_stock is not None
        anchor = capture_stock_anchor(
            model, scache, bb_stock, res_stock, shape, pre, p_max=p_max, ctx_mask_override=ctx_mask_override
        )
    del bb_stock

    # Determine per-query CE regime strictly from query-only `s_ce` (zero candidate dependence!)
    s_ce = scache.v_base["s_ce"]
    n_ce_slot = (torch.isfinite(s_ce) & (s_ce > 0.0)).sum(dim=1)  # (Su,)
    B_q, K = res_stock.score.shape
    dev = res_stock.score.device
    active_rows = getattr(pre, "active_rows", None) if pre is not None else None
    if active_rows is not None:
        active_q = torch.zeros((B_q,), dtype=torch.bool, device=dev)
        active_q[active_rows] = True
    else:
        active_q = anchor.cand_valid.any(dim=1)

    if pre is not None:
        all_slot = pre.all_slot.clamp(0, n_ce_slot.shape[0] - 1)
        all_valid = pre.all_valid
        slot_nce = n_ce_slot[all_slot]
        is_step_q = ((slot_nce >= 2) & all_valid).any(dim=1) & active_q
        has_e2_q = ((slot_nce >= 3) & all_valid).any(dim=1) & active_q
        has_any_ce_q = ((slot_nce >= 1) & all_valid).any(dim=1) & active_q
    elif (
        hasattr(anchor, "inst_for_all")
        and hasattr(anchor, "has_all")
        and hasattr(scache, "batch_base")
        and "inst_spec" in scache.batch_base
    ):
        inst_spec = scache.batch_base["inst_spec"]
        slot_idx = inst_spec[anchor.inst_for_all.clamp(min=0)].clamp(0, n_ce_slot.shape[0] - 1)
        slot_nce = n_ce_slot[slot_idx]
        is_step_q = ((slot_nce >= 2) & anchor.has_all).any(dim=(1, 2)) & active_q
        has_e2_q = ((slot_nce >= 3) & anchor.has_all).any(dim=(1, 2)) & active_q
        has_any_ce_q = ((slot_nce >= 1) & anchor.has_all).any(dim=(1, 2)) & active_q
    else:
        u_valid = scache.q_index["u_valid"]
        is_step_q = torch.full((B_q,), bool(((n_ce_slot >= 2) & u_valid).any().item()), dtype=torch.bool, device=dev) & active_q
        has_e2_q = torch.full((B_q,), bool(((n_ce_slot >= 3) & u_valid).any().item()), dtype=torch.bool, device=dev) & active_q
        has_any_ce_q = torch.full((B_q,), bool(((n_ce_slot >= 1) & u_valid).any().item()), dtype=torch.bool, device=dev) & active_q
    is_single_q = has_any_ce_q & ~is_step_q & active_q
    is_nan_q = (~has_any_ce_q) & active_q

    is_fast_family = mode in ("fast_v1", "fast_v2_step_e3", "fast_v2_step_e3_nan")
    is_step_e3_mode = mode in ("fast_v2_step_e3", "fast_v2_step_e3_nan")

    # Run decoupled-LL mass calibration whenever needed (always for prod_v1/fast_v1, or any non-stepped query in v2)
    need_sig3 = (not is_step_e3_mode) or bool((is_single_q | is_nan_q).any().item())
    if need_sig3:
        s_sig3, ll_sig3 = evaluate_e2e_ll_only_view(
            net,
            scache,
            anchor,
            shape,
            hits,
            E2EViewSpec(name="llonly_sig3_ppmm2", delta_ppm=-2.0, sigma_scale=3.0),
            q_precomputed=q_stock,
        )
    else:
        s_sig3 = res_stock.score
        ll_sig3 = res_stock.ll_weighted

    need_ll_gs = bool(is_nan_q.any().item()) or (is_fast_family and bool(is_single_q.any().item()))
    s_ll_gs = ll_ll_gs = None
    if need_ll_gs:
        s_ll_gs, ll_ll_gs = evaluate_e2e_ll_only_view(
            net,
            scache,
            anchor,
            shape,
            hits,
            E2EViewSpec(name="llonly_grass_soft_01_sig3_ppmm2", delta_ppm=-2.0, sigma_scale=3.0, grass_mode="soft", grass_param=0.01),
        )

    res_gs = None
    if mode == "prod_v1" and bool(is_single_q.any().item()):
        res_gs, _ = evaluate_e2e_view(
            net,
            model,
            scache,
            shape,
            hits,
            pre,
            E2EViewSpec(name="grass_soft_01", grass_mode="soft", grass_param=0.01),
            p_max=p_max,
            library_features=library_features,
            route_plan=route_plan,
            ctx_mask_override=ctx_mask_override,
        )

    res_slow = res_snan = None
    res_step_e: list[IsoFormerOut] = []
    if bool(is_step_q.any().item()):
        if is_step_e3_mode:
            n_step_views = 3 if bool(has_e2_q.any().item()) else 2
            for e_idx in range(n_step_views):
                res_ei, _ = evaluate_e2e_view(
                    net,
                    model,
                    scache,
                    shape,
                    hits,
                    pre,
                    E2EViewSpec(name=f"step_e{e_idx}", ce_mode="step_idx", ce_value=float(e_idx)),
                    p_max=p_max,
                    library_features=library_features,
                    route_plan=route_plan,
                    ctx_mask_override=ctx_mask_override,
                )
                res_step_e.append(res_ei)
            if mode == "fast_v2_step_e3_nan":
                res_snan, _ = evaluate_e2e_view(
                    net,
                    model,
                    scache,
                    shape,
                    hits,
                    pre,
                    E2EViewSpec(name="step_nan", ce_mode="step_nan"),
                    p_max=p_max,
                    library_features=library_features,
                    route_plan=route_plan,
                    ctx_mask_override=ctx_mask_override,
                )
        else:
            res_slow, _ = evaluate_e2e_view(
                net,
                model,
                scache,
                shape,
                hits,
                pre,
                E2EViewSpec(name="step_low_pi", ce_mode="step_low_pi"),
                p_max=p_max,
                library_features=library_features,
                route_plan=route_plan,
                ctx_mask_override=ctx_mask_override,
            )
            res_snan, _ = evaluate_e2e_view(
                net,
                model,
                scache,
                shape,
                hits,
                pre,
                E2EViewSpec(name="step_nan", ce_mode="step_nan"),
                p_max=p_max,
                library_features=library_features,
                route_plan=route_plan,
                ctx_mask_override=ctx_mask_override,
            )

    with torch.autocast(dev.type, enabled=False):
        score_out = s_sig3.float().clone()
        ll_out = ll_sig3.float().clone()
        r_out = res_stock.r_iso.float().clone()

        if is_nan_q.any() and s_ll_gs is not None and ll_ll_gs is not None:
            m = is_nan_q[:, None]
            score_out = torch.where(m, 0.5 * s_sig3.float() + 0.5 * s_ll_gs.float(), score_out)
            ll_out = torch.where(m, 0.5 * ll_sig3.float() + 0.5 * ll_ll_gs.float(), ll_out)

        if is_single_q.any():
            m = is_single_q[:, None]
            if mode == "prod_v1" and res_gs is not None:
                score_out = torch.where(m, 0.5 * s_sig3.float() + 0.5 * res_gs.score.float(), score_out)
                ll_out = torch.where(m, 0.5 * ll_sig3.float() + 0.5 * res_gs.ll_weighted.float(), ll_out)
                r_out = torch.where(m, 0.5 * res_stock.r_iso.float() + 0.5 * res_gs.r_iso.float(), r_out)
            elif s_ll_gs is not None and ll_ll_gs is not None:
                score_out = torch.where(m, 0.5 * s_sig3.float() + 0.5 * s_ll_gs.float(), score_out)
                ll_out = torch.where(m, 0.5 * ll_sig3.float() + 0.5 * ll_ll_gs.float(), ll_out)

        if is_step_q.any():
            m = is_step_q[:, None]
            if is_step_e3_mode and len(res_step_e) >= 2:
                # 2-energy stepped queries ([e0, e1]) average only distinct energies (never double e1!);
                # >=3-energy stepped queries ([e0, e1, e2]) average all 3 (+ step_nan if fast_v2_step_e3_nan).
                views_2 = res_step_e[:2] + ([res_snan] if (mode == "fast_v2_step_e3_nan" and res_snan is not None) else [])
                inv_2 = 1.0 / float(len(views_2))
                s_step = sum(rv.score.float() for rv in views_2) * inv_2
                ll_step = sum(rv.ll_weighted.float() for rv in views_2) * inv_2
                r_step = sum(rv.r_iso.float() for rv in views_2) * inv_2
                if len(res_step_e) >= 3 and bool(has_e2_q.any().item()):
                    views_3 = res_step_e[:3] + ([res_snan] if (mode == "fast_v2_step_e3_nan" and res_snan is not None) else [])
                    inv_3 = 1.0 / float(len(views_3))
                    m3 = has_e2_q[:, None]
                    s_step = torch.where(m3, sum(rv.score.float() for rv in views_3) * inv_3, s_step)
                    ll_step = torch.where(m3, sum(rv.ll_weighted.float() for rv in views_3) * inv_3, ll_step)
                    r_step = torch.where(m3, sum(rv.r_iso.float() for rv in views_3) * inv_3, r_step)
                score_out = torch.where(m, s_step, score_out)
                ll_out = torch.where(m, ll_step, ll_out)
                r_out = torch.where(m, r_step, r_out)
            elif res_slow is not None and res_snan is not None:
                score_out = torch.where(
                    m, 0.4 * s_sig3.float() + 0.3 * res_slow.score.float() + 0.3 * res_snan.score.float(), score_out
                )
                ll_out = torch.where(
                    m, 0.4 * ll_sig3.float() + 0.3 * res_slow.ll_weighted.float() + 0.3 * res_snan.ll_weighted.float(), ll_out
                )
                r_out = torch.where(
                    m, 0.4 * res_stock.r_iso.float() + 0.3 * res_slow.r_iso.float() + 0.3 * res_snan.r_iso.float(), r_out
                )

        cv_f = anchor.cand_valid.float()
        return res_stock._replace(score=score_out * cv_f, ll_weighted=ll_out * cv_f, r_iso=r_out * cv_f)

