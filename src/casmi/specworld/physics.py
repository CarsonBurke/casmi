"""Exact ion evidence, residual peak compatibility, and atom-level discrepancy."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELECTRON, ELEMENT_INDEX, ELEMENT_MASSES
from casmi.data.domains import DOMAIN_INDEX, DOMAINS
from casmi.forward.data import ITEMS, MATCH_ABS, MATCH_PPM, N_CARRIER, N_H, N_LOSS, N_PEAK_FEATURES
from casmi.forward.model import LOGIT_CAP, NOISE_GATE_BOUND, ForwardConfig, PeakNoise
from casmi.neuralms.isotopes import IsotopeEnvelope
from casmi.specworld.contracts import MolBatch, MolState, PhysicsOut, SpecAnalogState, SpecWorldConfig
from casmi.specworld.fragment_cascade import CutCascadeEncoder
from casmi.specworld.ion_match import aggregate_ions, grouped_ion_evidence, project_peak_credit

N_ELEMENTS = len(ELEMENT_MASSES)
HYDROGEN = ELEMENT_INDEX["H"]
OXYGEN = ELEMENT_INDEX["O"]
V3_H_SHIFTS = 5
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
    scan_ce: torch.Tensor | None = None
    peak_features: torch.Tensor | None = None
    scan_domain: torch.Tensor | None = None
    formula_groups: torch.Tensor | None = None
    formula_representatives: torch.Tensor | None = None

    def select_candidates(self, batch, candidates):
        groups = self.formula_groups
        representatives = self.formula_representatives
        return replace(
            self, frag_counts=self.frag_counts[batch, candidates],
            formula_groups=None if groups is None else groups[batch, candidates],
            formula_representatives=None if representatives is None else representatives[batch, candidates],
        )

    def with_fragment_counts(self, counts):
        return replace(self, frag_counts=counts, formula_groups=None, formula_representatives=None)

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
        if self.scan_ce is not None and (
            self.scan_ce.ndim != 3 or self.scan_ce.shape[:2] != (b, s) or not self.scan_ce.is_floating_point()
        ):
            raise ValueError("collision energies must have shape (B,S,C)")
        if self.peak_features is not None and (
            self.peak_features.shape != (b, p, N_PEAK_FEATURES) or not self.peak_features.is_floating_point()
        ):
            raise ValueError("peak noise features must have shape (B,P,N_PEAK_FEATURES)")
        if self.scan_domain is not None and (
            self.scan_domain.shape != (b, s) or self.scan_domain.is_floating_point() or self.scan_domain.dtype == torch.bool
        ):
            raise ValueError("scan domain requires integer shape (B,S)")
        if (self.formula_groups is None) != (self.formula_representatives is None):
            raise ValueError("formula matching requires both groups and representative slots")
        if self.formula_groups is not None:
            rep = self.formula_representatives
            if (self.formula_groups.shape != (b, k, f) or self.formula_groups.dtype != torch.int32
                    or rep.ndim != 3 or rep.shape[:2] != (b, k) or not 1 <= rep.size(-1) <= f
                    or rep.dtype != torch.int32):
                raise ValueError("formula matching requires int32 groups (B,K,F) and representatives (B,K,U)")
        if not self.scan_pmz.is_floating_point():
            raise ValueError("scan precursor m/z requires a floating tensor")


class EncodedFragments(NamedTuple):
    mass: torch.Tensor
    membership: torch.Tensor
    valid: torch.Tensor
    key: torch.Tensor

    def select(self, rows: torch.Tensor) -> EncodedFragments:
        return EncodedFragments(*(value.index_select(0, rows) for value in self))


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



class PaddedPeakNoise(PeakNoise):
    """V4 noise head over padded physical scans, excluding masked centroids from pooling."""

    def forward(self, features, scan, condition, valid):
        with torch.autocast(features.device.type, enabled=False):
            dim = self.peak_in.out_features
            index = scan[..., None].expand(-1, -1, dim)
            h = self.peak_in(features.float()) + self.cond_in(condition.float()).gather(1, index)
            count = h.new_zeros(condition.shape[:2]).scatter_add(1, scan, valid.float()).clamp_min(1.)
            for norm, mlp in zip(self.norms, self.mlps, strict=True):
                x = norm(h)
                pool_shape = (*condition.shape[:2], dim)
                mean = x.new_zeros(pool_shape).scatter_add(1, index, x.masked_fill(~valid[..., None], 0.))
                mean = mean / count[..., None]
                top = x.new_full(pool_shape, -torch.inf).scatter_reduce(
                    1, index, x.masked_fill(~valid[..., None], -torch.inf), "amax",
                )
                top = top.masked_fill(~top.isfinite(), 0.)
                h = h + mlp(torch.cat((x, mean.gather(1, index), top.gather(1, index)), -1))
            return self.out(self.ln(h)).squeeze(-1)


class HybridFragPhysics(nn.Module):
    """Standalone Module 2 operating on the shared MolState and SpecAnalogState."""

    def __init__(self, cfg: SpecWorldConfig, width=64, *, head_version: int = 3):
        super().__init__()
        if width < 4 or width % 2:
            raise ValueError("physics width must be even and at least four")
        if head_version not in (3, 4):
            raise ValueError("physics head version must be 3 or 4")
        self.cfg = cfg
        self.width = width
        self.head_version = head_version
        self.frag_key = nn.Linear(cfg.d_model, width, bias=False)
        self.cut_cascade = CutCascadeEncoder(cfg.d_model, width)
        self.acquisition = nn.Sequential(nn.Linear(N_ELEMENTS + 8, width), nn.SiLU(), nn.Linear(width, width))
        self.acq_domain = nn.Embedding(len(DOMAINS), width)
        nn.init.zeros_(self.acq_domain.weight)
        self.offset_ppm = nn.Parameter(torch.zeros(len(DOMAINS), 2))
        self.log_sigma_ppm = nn.Parameter(torch.full((len(DOMAINS),), math.log(4.)))
        self.log_sigma_abs = nn.Parameter(torch.tensor(math.log(5e-4)))
        if head_version == 3:
            self.fragment_bias = nn.Linear(width, 1)
            self.variant = nn.Linear(width, V3_H_SHIFTS * N_LOSS * N_CARRIER)
            self.modulate = nn.Linear(width, width)
            self.peak_noise = PaddedPeakNoise(ForwardConfig(d_model=width, noise_dim=24, noise_layers=1))
            self.atom_key = nn.Linear(cfg.d_model, width, bias=False)
            self.peak_query = nn.Linear(cfg.d_model, width, bias=False)
            self.atom_value = nn.Linear(cfg.d_model, width, bias=False)
            self.register_buffer("frequencies", torch.logspace(-2.7, -.6, width // 2), persistent=False)
        else:
            self.modulate = nn.Linear(width, 2 * width)
            nn.init.zeros_(self.modulate.weight)
            nn.init.zeros_(self.modulate.bias)
            self.item_hidden = nn.Sequential(nn.GELU(), nn.Linear(width, width), nn.LayerNorm(width), nn.GELU())
            self.variant = nn.Linear(width, ITEMS)
            self.peak_noise = PaddedPeakNoise(ForwardConfig(d_model=width))
        n_h = V3_H_SHIFTS if head_version == 3 else N_H
        items = torch.arange(n_h * N_LOSS * N_CARRIER)
        self.register_buffer("carrier_ix", items.remainder(N_CARRIER), persistent=False)
        self.register_buffer("h_shift", items // (N_LOSS * N_CARRIER) - n_h // 2, persistent=False)
        self.register_buffer("water_loss", items // N_CARRIER % N_LOSS, persistent=False)
        self.register_buffer("mass_table", torch.tensor(ELEMENT_MASSES), persistent=False)
        self.register_buffer("proton", F.one_hot(torch.tensor(HYDROGEN), N_ELEMENTS), persistent=False)
        self.isotopes = IsotopeEnvelope()

    def validate_inputs(self, mol, spec, frag_mass, frag_mask, frag_valid, chemistry, geometry):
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

        if geometry is not None:
            fields = (geometry.frag_formula, geometry.frag_cut_edges, geometry.frag_parent, geometry.frag_complement)
            if geometry.frag_cuts is None:
                if any(value is not None for value in fields):
                    raise ValueError("partial fragment cascade geometry")
            elif (geometry.frag_cuts.shape != (b, k, f)
                  or any(value is None or value.shape[:3] != (b, k, f) for value in fields)):
                raise ValueError("fragment cascade geometry must align with fragment slots")

    @staticmethod
    def domain(chemistry):
        if chemistry.scan_domain is None:
            return torch.full_like(chemistry.scan_charge, DOMAIN_INDEX["unknown"], dtype=torch.long)
        domain = chemistry.scan_domain.long()
        return torch.where((domain >= 0) & (domain < len(DOMAINS)), domain, DOMAIN_INDEX["unknown"])

    def measurement(self, chemistry):
        if chemistry is None:
            return None
        domain = self.domain(chemistry)
        mode = (chemistry.scan_charge > 0).long()
        offset = self.offset_ppm[domain, mode].clamp(-25., 25.)
        sigma_ppm = self.log_sigma_ppm[domain].clamp(math.log(.25), math.log(40.))
        sigma_abs = self.log_sigma_abs.clamp(math.log(5e-5), math.log(.01)).expand_as(offset)
        return offset, sigma_ppm, sigma_abs

    def acquisition_context(self, charge, pmz, delta, ce=None):
        """Candidate- and observation-independent physical acquisition features."""
        pmz = pmz.float().clamp_min(0.)
        charge = charge.float()
        if ce is None:
            energy = pmz.new_zeros((*pmz.shape, 4))
        else:
            known = ce.isfinite()
            count = known.sum(-1).float()
            x = ce.float().masked_fill(~known, 0.) / 100
            mean = x.sum(-1) / count.clamp_min(1.)
            square = x.square().sum(-1) / count.clamp_min(1.)
            energy = torch.stack((mean, (square - mean.square()).clamp_min(0.), count / 6, count > 0), -1)
        features = torch.stack((charge / 2, charge.sign(), pmz / 500, pmz.log1p() / 8), -1)
        return self.acquisition(torch.cat((delta.float(), features, energy), -1))

    def spectrum_context(self, spec, chemistry):
        if chemistry is None:
            peak_scan = torch.zeros_like(spec.peak_mz, dtype=torch.long)
            scan_pmz = spec.precursor_mz[:, None]
            charge = torch.ones_like(scan_pmz, dtype=torch.long)
            delta = torch.zeros((*scan_pmz.shape, N_ELEMENTS), device=scan_pmz.device)
            acq = self.acquisition_context(charge, scan_pmz, delta)
        else:
            peak_scan = chemistry.peak_scan_id.long()
            scan_pmz = chemistry.scan_pmz
            acq = self.acquisition_context(chemistry.scan_charge, scan_pmz, chemistry.scan_delta, chemistry.scan_ce)
            acq = acq + self.acq_domain(self.domain(chemistry)).to(acq.dtype)
        s = scan_pmz.shape[1]
        peak_scan = peak_scan.clamp(0, s - 1)
        # Collators already apply a square root to the raw peak intensities.
        w = spec.peak_intensity.float().clamp_min(0).masked_fill(~spec.peak_valid, 0.)
        totals = w.new_zeros((len(w), s)).scatter_add(1, peak_scan, w)
        w = w / totals.gather(1, peak_scan).clamp_min(1e-12)
        active = totals > 0
        return peak_scan, scan_pmz, w, acq, active

    def ion_logits(self, frag_key, acquisition, exact_items):
        if self.head_version == 3:
            gate = self.modulate(acquisition).tanh()
            state = frag_key[:, :, None] * (1 + gate[:, None, :, None])
            logits = self.fragment_bias(state).float()
            return logits + self.variant(state).float() if exact_items else logits

        # As in Forward-v4, keep the acquisition perturbation and output logits in FP32.
        with torch.autocast(frag_key.device.type, enabled=False):
            scale, shift = self.modulate(acquisition.float()).chunk(2, -1)
            state = frag_key[:, :, None].float() * (1 + scale[:, None, :, None].tanh()) + shift[:, None, :, None]
        hidden = self.item_hidden(state)
        with torch.autocast(frag_key.device.type, enabled=False):
            logits = self.variant(hidden.float())
        return logits if exact_items else logits.mean(-1, keepdim=True)

    def ions(self, frag_mass, frag_key, acquisition, frag_valid, chemistry):
        """Monoisotopic item geometry plus a factorized fixed isotope envelope."""
        logits = self.ion_logits(frag_key, acquisition, chemistry is not None)
        if chemistry is None:
            mass = frag_mass.double()[:, :, None, :, None]
            valid = frag_valid[:, :, None, :, None]
            isotope = logits.new_ones((*mass.shape[:-1], 2, 1))
            shifts = frag_mass.new_zeros((mass.shape[0], 1, 1))
        else:
            counts = chemistry.frag_counts
            groups = chemistry.formula_groups
            if groups is not None:
                representative = chemistry.formula_representatives.clamp_min(0).long()
                frag_mass = frag_mass.gather(-1, representative)
                counts = counts.gather(-2, representative[..., None].expand(-1, -1, -1, counts.shape[-1]))
            charge = chemistry.scan_charge
            z = charge.abs().clamp_min(1)
            proton = charge[..., None] * self.proton
            delta = torch.stack((proton, chemistry.scan_delta), -2)
            distinct = (proton != chemistry.scan_delta).any(-1)
            carrier_ok = torch.stack((torch.ones_like(distinct), distinct), -1)
            carrier_counts = counts[:, :, None, :, None] + delta[:, None, :, None]
            carrier_h = carrier_counts[..., HYDROGEN].index_select(-1, self.carrier_ix)
            carrier_o = carrier_counts[..., OXYGEN].index_select(-1, self.carrier_ix)
            item_h = carrier_h + self.h_shift - 2 * self.water_loss
            item_o = carrier_o - self.water_loss
            other_ok = ((carrier_counts[..., :HYDROGEN] >= 0).all(-1)
                        & (carrier_counts[..., HYDROGEN + 1:OXYGEN] >= 0).all(-1)
                        & (carrier_counts[..., OXYGEN + 1:] >= 0).all(-1))
            valid = ((item_h >= 0) & (item_o >= 0) & other_ok.index_select(-1, self.carrier_ix)
                     & carrier_ok.index_select(-1, self.carrier_ix)[:, None, :, None]
                     & (charge != 0)[:, None, :, None, None])
            carrier_mass = (delta.double() * self.mass_table).sum(-1).index_select(-1, self.carrier_ix)
            neutral_loss = self.water_loss * (2 * self.mass_table[HYDROGEN] + self.mass_table[OXYGEN])
            offset = carrier_mass + self.h_shift * self.mass_table[HYDROGEN] - neutral_loss
            mass = (frag_mass.double()[:, :, None, :, None] + offset[:, None, :, None]
                    - charge[:, None, :, None, None] * ELECTRON) / z[:, None, :, None, None]
            pmz = chemistry.scan_pmz[:, None, :, None, None]
            limit = pmz + (MATCH_PPM * 1e-6 * pmz).clamp_min(MATCH_ABS)
            valid = valid & (mass > 1.) & (mass <= limit)
            if groups is not None:
                group = groups.clamp_min(0).long()[:, :, None, :, None].expand_as(logits)
                valid = valid.gather(-2, group) & (groups[:, :, None, :, None] >= 0)
            valid = valid & frag_valid[:, :, None, :, None]
            # H transfer and water loss preserve exactly the modeled C/S/Cl/Br counts.
            isotope = self.isotopes(carrier_counts.clamp_min(0))
            shifts = self.isotopes.shift.double() / z[..., None]
        logits = LOGIT_CAP * (logits / LOGIT_CAP).tanh()
        flat_valid = valid.flatten(-2)
        soft_logits = logits.flatten(-2).masked_fill(~flat_valid, -torch.inf)
        soft_logits = torch.where(flat_valid.any(-1, keepdim=True), soft_logits, 0.)
        probs = soft_logits.softmax(-1).masked_fill(~flat_valid, 0.).view_as(logits)
        return mass, probs, isotope, shifts

    def noise_features(self, spec, pmz, w, scan, s):
        """Contract-only fallback when the canonical registered peak sidecar is unavailable."""
        peak = spec.peak_mz.float().masked_fill(~spec.peak_valid, 0.)
        mass = pmz.gather(1, scan).float().clamp_min(1.)
        loss = mass - peak
        top = w.new_zeros((len(w), s)).scatter_reduce(1, scan, w, "amax").gather(1, scan).clamp_min(1e-8)
        rel = (w / top).square()
        count = w.new_zeros((len(w), s)).scatter_add(1, scan, spec.peak_valid.float()).gather(1, scan).clamp_min(1)
        phase, loss_phase = (peak * (2 * torch.pi)), (loss * (2 * torch.pi))
        tol = (mass * (MATCH_PPM * 1e-6)).clamp_min(MATCH_ABS)
        zero = torch.zeros_like(peak)
        return torch.stack((
            peak / mass, loss / 100, (peak.clamp_min(1.) / 100).log(), rel, rel.clamp_min(1e-6).log() / 5,
            1 - rel, count.log() / 5, zero, zero, phase.sin(), phase.cos(), loss_phase.sin(), loss_phase.cos(),
            loss.abs() <= tol,
        ), -1)

    def calibrated_likelihood(self, spec, peak_density, scan, pmz, w, acq, active, chemistry):
        s = pmz.shape[1]
        features = None if chemistry is None else chemistry.peak_features
        if features is None:
            features = self.noise_features(spec, pmz, w, scan, s)
        features = features.masked_fill(~spec.peak_valid[..., None], 0.)
        gate = self.peak_noise(features, scan, acq, spec.peak_valid)
        gate = NOISE_GATE_BOUND * (gate / NOISE_GATE_BOUND).tanh()
        log_range = (pmz.gather(1, scan).float() + 2).clamp_min(2).log()
        signal = peak_density.clamp_min(1e-30).log() + log_range[:, None]
        log_bf = torch.logaddexp(signal + F.logsigmoid(-gate[:, None]), F.logsigmoid(gate[:, None]))
        return (log_bf * w[:, None]).sum(-1) / active.sum(-1, keepdim=True).clamp_min(1.)

    def rope(self, x, mass):
        phase = mass.float()[..., None] * self.frequencies
        cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
        left, right = x.chunk(2, -1)
        return torch.cat((left * cos - right * sin, right * cos + left * sin), -1)

    def continuous(self, mol, spec, frag_mass, membership, peak_scan, scan_pmz, residual, w, active):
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
        affinity = ((attended.float() * read[:, None].float()).sum(-1) / self.width**.5).tanh()
        peak_valid = spec.peak_valid[:, None]
        scan = peak_scan[:, None].expand_as(affinity)
        # TIC weighting makes an entirely unexplained scan neutral for each candidate.
        mean = affinity.new_zeros((*affinity.shape[:2], scan_pmz.shape[1])).scatter_add(
            -1, scan, affinity * w[:, None],
        )
        centered = (affinity - mean.gather(-1, scan)).masked_fill(~peak_valid, 0.)
        value = 2 * centered * residual.clamp_min(0)
        return value.sum(-1) / active.sum(-1, keepdim=True).clamp_min(1)

    def encode_fragments(self, mol, frag_mass, frag_mask, frag_valid, counts=None, geometry=None):
        """All candidate-side fragment computation shared by real and null acquisitions."""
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
        if geometry is not None and geometry.frag_cuts is not None:
            key = self.cut_cascade(key, mol, membership, valid, counts, geometry)
        return EncodedFragments(frag_mass, membership, valid, key)

    def forward(
        self, mol: MolState, spec: SpecAnalogState, frag_mass: torch.Tensor,
        frag_mask: torch.Tensor, frag_valid: torch.Tensor, *, chemistry: PhysicsChemistry | None = None,
        atom_map: bool = True, geometry: MolBatch | None = None, fragments: EncodedFragments | None = None,
    ) -> PhysicsOut:
        self.validate_inputs(mol, spec, frag_mass, frag_mask, frag_valid, chemistry, geometry)
        if fragments is None:
            counts = None if chemistry is None else chemistry.frag_counts
            fragments = self.encode_fragments(mol, frag_mass, frag_mask, frag_valid, counts, geometry)
        raw_frag_mass = frag_mass
        frag_mass, membership, valid, key = fragments

        peak_scan, scan_pmz, w, acquisition, active = self.spectrum_context(spec, chemistry)
        grouped = chemistry is not None and chemistry.formula_groups is not None
        # A representative can be masked out by the molecular state while
        # another fragment with the same formula remains live.
        ion_mass = raw_frag_mass if grouped else frag_mass
        ion_mz, ion_p, isotope, isotope_shift = self.ions(ion_mass, key, acquisition, valid, chemistry)
        ion_inputs = (ion_mz, ion_p, isotope, isotope_shift, spec.peak_mz, peak_scan, spec.peak_valid)
        measurement = self.measurement(chemistry)
        if grouped:
            peak_p, matched, density, explained = grouped_ion_evidence(
                *ion_inputs, groups=chemistry.formula_groups,
                measurement=measurement, peak_weight=w if atom_map else None,
            )
        else:
            peak_p, matched, density = aggregate_ions(*ion_inputs, measurement=measurement)
        residual = w[:, None] - peak_p
        exposure = active.sum(-1, keepdim=True).clamp_min(1.)
        frag_p = ion_p.sum(-1)
        missing_frag = (frag_p - matched.sum(-1)).clamp_min(0.) * active[:, None, :, None]
        missing = missing_frag.sum((-1, -2)) / exposure
        if atom_map:
            if not grouped:
                supported = peak_p > 0
                credit = (w[:, None] / torch.where(supported, peak_p, 1.)).clamp_max(1.).masked_fill(~supported, 0.)
                explained = project_peak_credit(*ion_inputs, credit).sum(-1)
            with torch.amp.autocast(device_type=mol.h_atom.device.type, enabled=False):
                atom_share = membership.float() / membership.sum(-1, keepdim=True).clamp_min(1.)
                fragment_error = (missing_frag.float() - explained.float()).sum(2) / exposure[..., None].float()
                atom_error = (fragment_error.unsqueeze(-2) @ atom_share).squeeze(-2).float()
        else:
            atom_error = torch.zeros_like(mol.atom_mask, dtype=torch.float32)
        ll_2cut = self.calibrated_likelihood(spec, density, peak_scan, scan_pmz, w, acquisition, active, chemistry)
        ll_unexplained = torch.zeros_like(ll_2cut)
        if self.head_version == 3:
            ll_unexplained = self.continuous(mol, spec, frag_mass, membership, peak_scan, scan_pmz, residual, w, active)
        valid_cand = mol.cand_valid
        ll_2cut = ll_2cut.masked_fill(~valid_cand, 0.)
        ll_unexplained = ll_unexplained.masked_fill(~valid_cand, 0.)
        return PhysicsOut(ll_2cut, ll_unexplained, ll_2cut + ll_unexplained, peak_p,
                          residual.masked_fill(~valid_cand[..., None], 0.), atom_error, missing)


def physics_loss(
    real: PhysicsOut, wrong: PhysicsOut | None, cand_valid: torch.Tensor, target: torch.Tensor,
    *, wrong_valid: torch.Tensor | None = None, wrong_rows: torch.Tensor | None = None, swap_weight: float = 1.5,
) -> dict[str, torch.Tensor]:
    """Joint exact NLL, same-formula discrimination, and signed wrong-spectrum control."""
    l_gen = -real.ll_2cut.gather(1, target[:, None]).mean()
    l_contrast = F.cross_entropy(real.ll_total.masked_fill(~cand_valid, -torch.inf), target)
    l_swap = l_contrast.new_zeros(())
    if wrong is not None:
        true_scores, true_residual = real.ll_total.detach(), real.ll_unexplained.detach()
        if wrong_rows is not None:
            cand_valid = cand_valid[wrong_rows]
            true_scores, true_residual = true_scores[wrong_rows], true_residual[wrong_rows]
        valid = cand_valid if wrong_valid is None else cand_valid & wrong_valid
        count = valid.sum(-1).clamp_min(1)

        def variance(values):
            mean = values.masked_fill(~valid, 0.).sum(-1) / count
            return (values - mean[:, None]).square().masked_fill(~valid, 0.).sum(-1) / count

        eligible = valid.sum(-1) > 1
        total = (variance(wrong.ll_total) / variance(true_scores).clamp_min(.25)).log1p()
        residual = (variance(wrong.ll_unexplained) / variance(true_residual).clamp_min(.05)).log1p()
        l_swap = ((total + residual) * eligible).sum() / eligible.sum().clamp_min(1)
    return {"loss": l_gen + l_contrast + swap_weight * l_swap, "l_gen": l_gen,
            "l_contrast": l_contrast, "l_swap": l_swap}
