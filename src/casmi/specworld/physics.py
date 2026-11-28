"""Exact ion evidence, residual peak compatibility, and atom-level discrepancy."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELECTRON, ELEMENT_INDEX, ELEMENT_MASSES
from casmi.forward.data import MATCH_ABS, MATCH_PPM
from casmi.neuralms.isotopes import IsotopeEnvelope
from casmi.specworld.contracts import MolState, PhysicsOut, SpecAnalogState, SpecWorldConfig

N_ELEMENTS = len(ELEMENT_MASSES)
H = ELEMENT_INDEX["H"]
SCAN_STRIDE = 65_536


@dataclass(frozen=True)
class PhysicsChemistry:
    """Exact physical metadata alongside the frozen latent-state contracts.

    Fragment counts describe neutral formulas (B,K,F,E). Acquisition values
    are indexed by peak_scan_id (B,P): signed charge and precursor m/z (B,S)
    and the signed neutral-element adduct delta (B,S,E).
    """

    frag_counts: torch.Tensor
    peak_scan_id: torch.Tensor
    scan_charge: torch.Tensor
    scan_pmz: torch.Tensor
    scan_delta: torch.Tensor

    def validate(self, b, k, f, p) -> None:
        if self.scan_charge.ndim != 2 or self.scan_charge.shape[0] != b or self.scan_charge.shape[1] < 1:
            raise ValueError("charge must address at least one scan per bag")
        s = self.scan_charge.shape[1]
        fields = (
            (self.frag_counts, (b, k, f, N_ELEMENTS), "fragment counts"),
            (self.peak_scan_id, (b, p), "peak scan IDs"),
            (self.scan_pmz, (b, s), "scan precursor m/z"),
            (self.scan_delta, (b, s, N_ELEMENTS), "adduct counts"),
        )
        for tensor, shape, name in fields:
            if tensor.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {tensor.shape}")
        for tensor in (self.frag_counts, self.peak_scan_id, self.scan_charge, self.scan_delta):
            if tensor.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                raise ValueError("element counts, scan IDs, and charge require integer tensors")
        if not self.scan_pmz.is_floating_point():
            raise ValueError("scan precursor m/z requires a floating tensor")


def nearest_centroids(peak_mz, peak_scan, peak_valid, ion_mz):
    """Assign a physical ion to its closest observed centroid within its own scan."""
    b, k, s = ion_mz.shape[:3]
    scan_offsets = torch.arange(s, device=ion_mz.device, dtype=torch.float64) * SCAN_STRIDE
    peaks = (peak_mz.double() + peak_scan * SCAN_STRIDE).masked_fill(~peak_valid, torch.inf)
    keys, order = peaks.sort(-1)
    expanded = scan_offsets.view(1, 1, s, 1, 1, 1)
    ions = (ion_mz + expanded).reshape(b, -1).contiguous()
    right = torch.searchsorted(keys, ions, out_int32=True)
    left = (right - 1).clamp_min(0).long()
    right = right.clamp_max(keys.shape[-1] - 1).long()
    lo, hi = keys.gather(-1, left), keys.gather(-1, right)
    delta_left, delta_right = (ions - lo).abs(), (ions - hi).abs()
    left = order.gather(-1, left)
    right = order.gather(-1, right)
    tolerance = (peak_mz * (MATCH_PPM * 1e-6)).clamp_min(MATCH_ABS)
    ion_scan = torch.arange(s, device=ion_mz.device)[None, None, :, None]

    def in_window(index, delta):
        scanned = peak_scan.gather(-1, index).view(b, k, s, -1)
        return ((scanned == ion_scan).flatten(1) & peak_valid.gather(-1, index)
                & (delta <= tolerance.gather(-1, index)))

    left_ok = in_window(left, delta_left)
    right_ok = in_window(right, delta_right)
    use_left = left_ok & (~right_ok | (delta_left <= delta_right))
    indexes = torch.where(use_left, left, right)
    return indexes.view_as(ion_mz), (left_ok | right_ok).view_as(ion_mz)



class HybridFragPhysics(nn.Module):
    """Standalone Module 2 operating on the shared MolState and SpecAnalogState."""

    def __init__(self, cfg: SpecWorldConfig, width=64):
        super().__init__()
        if width < 4 or width % 2:
            raise ValueError("physics width must be even and at least four")
        self.cfg = cfg
        self.width = width
        self.frag_key = nn.Linear(cfg.d_model, width, bias=False)
        self.scan_query = nn.Linear(cfg.d_model, width, bias=False)
        self.fragment_bias = nn.Linear(width, 1)
        self.carrier_query = nn.Linear(N_ELEMENTS + 1, width, bias=False)
        self.carrier_bias = nn.Parameter(torch.tensor(0.))
        self.noise_logit = nn.Parameter(torch.tensor(-1.5))
        self.atom_key = nn.Linear(cfg.d_model, width, bias=False)
        self.peak_query = nn.Linear(cfg.d_model, width, bias=False)
        self.atom_value = nn.Linear(cfg.d_model, width, bias=False)
        self.register_buffer("mass_table", torch.tensor(ELEMENT_MASSES), persistent=False)
        self.register_buffer("proton", F.one_hot(torch.tensor(H), N_ELEMENTS), persistent=False)
        self.register_buffer("frequencies", torch.logspace(-2.7, -.6, width // 2), persistent=False)
        self.isotopes = IsotopeEnvelope()

    def validate_inputs(self, mol, spec, frag_mass, frag_mask, frag_valid, chemistry):
        mol.validate(self.cfg)
        spec.validate(self.cfg)
        b, k, a = mol.atom_mask.shape
        p = spec.h_peak.shape[1]
        if spec.h_peak.shape[0] != b or p < 1:
            raise ValueError("spectrum batch must cover all molecular bags with at least one peak slot")
        for tensor in (spec.peak_mz, spec.peak_intensity, spec.peak_valid):
            if tensor.shape != (b, p):
                raise ValueError("spectrum peak array does not match its latent tokens")
        if spec.precursor_mz.shape != (b,):
            raise ValueError("precursor m/z must have one entry per bag")
        if frag_mass.ndim != 3 or frag_mass.shape[:2] != (b, k) or frag_mass.shape[-1] < 1:
            raise ValueError("fragment mass requires shape (B,K,F) with at least one fragment slot")
        f = frag_mass.shape[-1]
        if frag_mask.shape != (b, k, f, a) or frag_valid.shape != (b, k, f):
            raise ValueError("fragment geometry does not match atom and fragment shapes")
        if mol.h_frag is not None and mol.h_frag.shape != (b, k, f, self.cfg.d_model):
            raise ValueError("fragment states do not match fragment geometry")
        if mol.frag_valid is not None and mol.frag_valid.shape != (b, k, f):
            raise ValueError("fragment state mask does not match fragment geometry")
        if (mol.formula_id.shape != (b, k)
                or mol.wl_hash.shape != (b, k, a, self.cfg.wl_radii)):
            raise ValueError("candidate formula IDs or atom WL hashes do not match graph geometry")
        if not frag_mass.is_floating_point() or not spec.peak_mz.is_floating_point():
            raise ValueError("exact m/z and fragment masses require floating tensors")
        for mask in (frag_mask, frag_valid, mol.atom_mask, mol.cand_valid, spec.peak_valid):
            if mask.dtype != torch.bool:
                raise ValueError("validity and fragment membership masks must be Boolean")
        if chemistry is not None:
            chemistry.validate(b, k, f, p)

    def spectrum_context(self, spec, chemistry):
        if chemistry is None:
            peak_scan = torch.zeros_like(spec.peak_mz, dtype=torch.long)
            scan_pmz = spec.precursor_mz[:, None]
        else:
            peak_scan = chemistry.peak_scan_id.long()
            scan_pmz = chemistry.scan_pmz
        s = scan_pmz.shape[1]
        peak_scan = peak_scan.clamp(0, s - 1)
        w = spec.peak_intensity.float().clamp_min(0).masked_fill(~spec.peak_valid, 0.)
        totals = w.new_zeros((len(w), s)).scatter_add(1, peak_scan, w)
        w = w / totals.gather(1, peak_scan).clamp_min(1e-12)
        weighted = (spec.h_peak.float() * w[..., None]).masked_fill(~spec.peak_valid[..., None], 0.)
        context = weighted.new_zeros((len(w), s, weighted.shape[-1])).scatter_add(
            1, peak_scan[..., None].expand_as(weighted), weighted,
        )
        active = totals > 0
        return peak_scan, scan_pmz, w, context, active

    def ions(self, frag_mass, frag_key, context, frag_valid, active, chemistry):
        # Condition-specific logits over neutral-fragment pathways, before carrier and isotope splitting.
        logits = self.fragment_bias(frag_key).squeeze(-1)[:, :, None].float()
        q = self.scan_query(context)
        logits = logits + torch.einsum("bsd,bkfd->bksf", q, frag_key).float() / self.width**.5
        valid = frag_valid[:, :, None, :] & active[:, None, :, None]
        if chemistry is None:
            mass = frag_mass.double()[:, :, None, :, None, None]
            isotope_p = torch.ones_like(mass, dtype=torch.float32)
            lex = logits[..., None]
            item_valid = valid[..., None]
        else:
            charge = chemistry.scan_charge
            z = charge.abs().clamp_min(1)
            default = charge[..., None] * self.proton
            distinct = (default != chemistry.scan_delta).any(-1)
            delta = torch.stack((default, chemistry.scan_delta), -2)
            counts = chemistry.frag_counts[:, :, None, :, None] + delta[:, None, :, None]
            item_valid = (counts >= 0).all(-1) & valid[..., None] & (charge != 0)[:, None, :, None, None]
            retained = torch.stack((torch.ones_like(distinct), distinct), -1)
            item_valid = item_valid & retained[:, None, :, None]
            carrier = torch.cat((chemistry.scan_delta.float(), charge[..., None].float()), -1)
            carrier = torch.einsum("bsd,bkfd->bksf", self.carrier_query(carrier), frag_key).float()
            retain = carrier / self.width**.5 + self.carrier_bias
            lex = logits[..., None] + torch.stack((torch.zeros_like(retain), retain), -1)
            mass = frag_mass.double()[:, :, None, :, None] + (delta.double() * self.mass_table).sum(-1)[:, None, :, None]
            mass = (mass - charge[:, None, :, None, None] * ELECTRON) / z[:, None, :, None, None]
            mass = mass[..., None] + self.isotopes.shift.double() / z[:, None, :, None, None, None]
            isotope_p = self.isotopes(counts.clamp_min(0))
        item_valid = item_valid & (mass[..., 0] > 0)
        b, k, s = lex.shape[:3]
        logits = lex.masked_fill(~item_valid, -torch.inf).flatten(-2)
        background = self.noise_logit.expand(b, k, s, 1)
        normalized = torch.cat((logits, background), dim=-1).softmax(-1)
        intensity = normalized[..., :-1].view_as(lex)
        return mass, intensity[..., None] * isotope_p, intensity.sum(-1), normalized[..., -1]

    def rope(self, x, mass):
        phase = mass.float()[..., None] * self.frequencies
        cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
        left, right = x.chunk(2, -1)
        return torch.cat((left * cos - right * sin, right * cos + left * sin), -1)

    def continuous(self, mol, spec, frag_mass, membership, peak_scan, scan_pmz, residual, active):
        # Fragment incidence provides a mass coordinate per atom without learned candidate metadata.
        # Compute fragment->atom mass sum strictly outside FP16 autocast (sum of ~500 Da x 500 frags overflows FP16 max 65504!).
        with torch.amp.autocast(device_type=frag_mass.device.type, enabled=False):
            incidence = membership.float()
            atom_mass = (frag_mass.float().unsqueeze(-2) @ incidence).squeeze(-2)
            atom_mass = atom_mass / incidence.sum(-2).clamp_min(1.)
        atom = mol.h_atom.masked_fill(~mol.atom_mask[..., None], 0.)
        key = self.rope(self.atom_key(atom), -atom_mass)
        pmz = scan_pmz.gather(1, peak_scan).float()
        loss_mass = (pmz - spec.peak_mz.float()).masked_fill(~spec.peak_valid, 0.)
        peak = spec.h_peak.masked_fill(~spec.peak_valid[..., None], 0.)
        read = self.peak_query(peak)
        query = self.rope(read, loss_mass)
        query = query[:, None].expand(-1, atom.shape[1], -1, -1)
        any_atom = mol.atom_mask.any(-1, keepdim=True)
        first_atom = torch.arange(atom.shape[-2], device=atom.device) == 0
        safe_atom_mask = mol.atom_mask | (~any_atom & first_atom)
        attended = F.scaled_dot_product_attention(
            query, key, self.atom_value(atom), attn_mask=safe_atom_mask[:, :, None],
        )
        # A normalized cross-read prevents larger molecules getting credit merely for more atom slots.
        affinity = (attended.float() * read[:, None].float()).sum(-1) / self.width**.5
        value = 2 * affinity.tanh() * residual.clamp_min(0)
        return value.sum(-1) / active.sum(-1, keepdim=True).clamp_min(1)

    def forward(
        self, mol: MolState, spec: SpecAnalogState, frag_mass: torch.Tensor,
        frag_mask: torch.Tensor, frag_valid: torch.Tensor, *, chemistry: PhysicsChemistry | None = None,
    ) -> PhysicsOut:
        self.validate_inputs(mol, spec, frag_mass, frag_mask, frag_valid, chemistry)
        membership = frag_mask & mol.atom_mask[:, :, None]
        valid = frag_valid & mol.cand_valid[..., None] & membership.any(-1) & (frag_mass > 0)
        if mol.frag_valid is not None:
            valid = valid & mol.frag_valid
        membership = membership & valid[..., None]
        frag_mass = frag_mass.masked_fill(~valid, 0.)
        if mol.h_frag is None:
            with torch.amp.autocast(device_type=mol.h_atom.device.type, enabled=False):
                mask = membership.float()
                h = (mask @ mol.h_atom.float()) / mask.sum(-1, keepdim=True).clamp_min(1.)
            h = h.to(mol.h_atom.dtype)
        else:
            h = mol.h_frag
        h = h.masked_fill(~valid[..., None], 0.)
        key = self.frag_key(h)
        peak_scan, scan_pmz, w, context, active = self.spectrum_context(spec, chemistry)
        ion_mz, ion_p, frag_p, noise_p = self.ions(frag_mass, key, context, valid, active, chemistry)
        indexes, hits = nearest_centroids(spec.peak_mz, peak_scan, spec.peak_valid, ion_mz)
        peak_p = ion_p.new_zeros((*mol.cand_valid.shape, w.shape[-1])).scatter_add(
            -1, indexes.flatten(2), (ion_p * hits).flatten(2),
        )
        w = w[:, None].expand_as(peak_p)
        residual = w - peak_p
        exposure = active.sum(-1, keepdim=True).clamp_min(1)
        matched = (ion_p * hits).sum((-1, -2))
        missing_frag = (frag_p - matched).clamp_min(0.)
        missing = missing_frag.sum((-1, -2)) / exposure

        # Credit an atom only for the observed part of a matched ion's prediction.
        credit = (w / peak_p.clamp_min(1e-12)).clamp_max(1.)
        credit = credit.gather(-1, indexes.flatten(2)).view_as(ion_p)
        explained = (ion_p * hits * credit).sum((-1, -2))
        with torch.amp.autocast(device_type=mol.h_atom.device.type, enabled=False):
            atom_share = membership.float() / membership.sum(-1, keepdim=True).clamp_min(1.)
            fragment_error = (missing_frag.float() - explained.float()).sum(2) / exposure[..., None].float()
            atom_error = (fragment_error.unsqueeze(-2) @ atom_share).squeeze(-2).float()

        pmz = scan_pmz.gather(1, peak_scan).float()
        tolerance = (spec.peak_mz.float() * (MATCH_PPM * 1e-6)).clamp_min(MATCH_ABS)
        noise_width = (2 * tolerance / pmz.clamp_min(1.)).clamp_max(1.).masked_fill(~spec.peak_valid, 0.)
        noise = noise_p.gather(-1, peak_scan[:, None].expand_as(peak_p)) * noise_width[:, None]
        ll_2cut = ((peak_p + noise).clamp_min(1e-20).log() * w).sum(-1) / exposure
        ll_unexplained = self.continuous(mol, spec, frag_mass, membership, peak_scan, scan_pmz, residual, active)
        valid_cand = mol.cand_valid
        ll_2cut = ll_2cut.masked_fill(~valid_cand, 0.)
        ll_unexplained = ll_unexplained.masked_fill(~valid_cand, 0.)
        return PhysicsOut(ll_2cut, ll_unexplained, ll_2cut + ll_unexplained, peak_p,
                          residual.masked_fill(~valid_cand[..., None], 0.), atom_error, missing)


def physics_loss(
    real: PhysicsOut, wrong: PhysicsOut | None, cand_valid: torch.Tensor, target: torch.Tensor,
    *, wrong_valid: torch.Tensor | None = None, swap_weight: float = .5,
) -> dict[str, torch.Tensor]:
    """Joint physical NLL, same-formula discrimination, and a wrong-spectrum null."""
    l_gen = -real.ll_2cut.gather(1, target[:, None]).mean()
    l_contrast = F.cross_entropy(real.ll_total.masked_fill(~cand_valid, -torch.inf), target)
    l_swap = l_contrast.new_zeros(())
    if wrong is not None:
        valid = cand_valid if wrong_valid is None else cand_valid & wrong_valid

        def variance(values):
            count = valid.sum(-1).clamp_min(1)
            mean = values.masked_fill(~valid, 0.).sum(-1) / count
            return (values - mean[:, None]).square().masked_fill(~valid, 0.).sum(-1) / count

        eligible = valid.sum(-1) > 1
        ratio = variance(wrong.ll_total) / variance(real.ll_total.detach()).clamp_min(.25)
        l_swap = (ratio.log1p() * eligible).sum() / eligible.sum().clamp_min(1)
    return {"loss": l_gen + l_contrast + swap_weight * l_swap, "l_gen": l_gen,
            "l_contrast": l_contrast, "l_swap": l_swap}
