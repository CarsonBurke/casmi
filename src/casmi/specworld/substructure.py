"""Bernoulli substructure readout on the shared SpecWorld spectrum trunk."""

from __future__ import annotations

import torch
from torch import nn

from casmi.chem import ELEMENTS, MORGAN_BITS
from casmi.spec2fp.odds import bit_loss
from casmi.specworld.contracts import SpecAnalogBatch, SpecWorldConfig
from casmi.specworld.trunk import SpecAnalogTrunk


def unpack_bits(packed: torch.Tensor) -> torch.Tensor:
    """Read MSB-first bytes from the shared r2/2048 Morgan store."""
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.uint8)
    return ((packed.unsqueeze(-1) >> shifts) & 1).flatten(-2)


def acquisition_features(formula, spec, n_adducts):
    """Fit-only calibration covariates with no peak identities or donor fingerprints."""
    pmz = spec.scan_pmz.float()
    live = pmz > 0
    count = live.sum(-1, keepdim=True).clamp_min(1)
    mass = (pmz * live).sum(-1, keepdim=True) / count / 500
    knots = torch.arange(1, 8, device=mass.device, dtype=mass.dtype) / 4
    adduct_by_scan = spec.scan_adduct + 1 == torch.arange(n_adducts + 1, device=pmz.device)[:, None, None]
    adduct = (adduct_by_scan & live).float().sum(-1).T / count
    ce_ok = torch.isfinite(spec.scan_ce) & live[..., None]
    ce = torch.where(ce_ok, spec.scan_ce, 0).sum(1) / ce_ok.sum(1).clamp_min(1) / 100
    missing_ce = (~ce_ok.any(1)).float()
    donors = spec.analog_valid.sum(-1, keepdim=True).float() / 8
    return torch.cat((torch.ones_like(mass), formula, mass, (mass - knots).relu(), adduct, ce,
                      missing_ce, count.float() / 3, donors, mass * adduct), dim=-1)


class SubstructureTrunk(SpecAnalogTrunk):
    """Predict bit logits alongside the normal SpecAnalogState.

    A formula-only BCE head supplies the prior. The posterior has a residual
    from measured peaks and masked-mean transfer of guarded donor structures.
    """

    def __init__(self, cfg: SpecWorldConfig, *, n_adducts: int, bits: int = MORGAN_BITS, aligned_donors=False):
        super().__init__(cfg, n_adducts=n_adducts)
        self.n_adducts = n_adducts
        self.donor_support = aligned_donors
        self.prior = nn.Sequential(nn.Linear(len(ELEMENTS), cfg.d_model), nn.SiLU(),
                                   nn.Linear(cfg.d_model, bits))
        self.chemistry = nn.Linear(len(ELEMENTS), cfg.d_model, bias=False)
        self.donor_structure = nn.Linear(bits, cfg.d_model, bias=False)
        self.transfer = nn.Linear(cfg.d_model, bits)
        self.bit_predictor = nn.Sequential(nn.LayerNorm(cfg.d_model), nn.Linear(cfg.d_model, 2 * cfg.d_model),
                                           nn.SiLU(), nn.Linear(2 * cfg.d_model, bits))

    def bit_logits(self, state, spec, formula, donor_bits):
        return self.bit_logits_from_query(state.h_query, state.analog_support, spec.analog_valid, formula, donor_bits)

    def bit_logits_from_query(self, query, support, valid, formula, donor_bits):
        prior = self.prior(formula)
        live = valid.any(-1, keepdim=True)
        mass = valid.float()
        if support is not None:
            aligned = support.square() * mass
            mass = torch.where(aligned.sum(-1, keepdim=True) > 0, aligned, mass)
        donor = (donor_bits.float() * mass[..., None]).sum(1) / mass.sum(1, keepdim=True).clamp_min(1e-8)
        context = query + self.chemistry(formula) + self.donor_structure(donor)
        transfer = self.transfer(query).float().sigmoid() * (donor - prior.detach().float().sigmoid())
        residual = self.bit_predictor(context).float() + transfer * live
        return prior.float(), residual

    def forward(self, spec: SpecAnalogBatch, formula=None, donor_bits=None):
        state = super().forward(spec)
        if formula is None:
            return state
        prior, residual = self.bit_logits(state, spec, formula, donor_bits)
        return state, prior, residual

    def objective(self, formula, target, donor_packed, *arrays):
        *spectra, adduct = arrays
        spec = SpecAnalogBatch(*spectra, analog_adduct=adduct)
        _, prior, residual = self(spec, formula, unpack_bits(donor_packed))
        prior_loss, posterior_loss = bit_loss(prior, residual, unpack_bits(target))
        return prior_loss, posterior_loss
