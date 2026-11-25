"""Conditional product-ion evidence on IsoFormer's exact matched-edge geometry."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from casmi.chem import ELEMENTS
from casmi.forward.data import N_CARRIER, N_H, N_LOSS
from casmi.kernels.gather import gather, segment_amax, segment_pool
from casmi.molstore import MAX_K
from casmi.omni.contracts import EdgeTable
from casmi.omni.readout import Responsibilities

if TYPE_CHECKING:
    from casmi.isoformer.backbone import BackboneOut
    from casmi.isoformer.model import PeakBag

SCAN_FEATURES = 8
POSTERIOR_FEATURES = 4  # log-evidence change, signal, retained carrier, transferred charge
LATENT_WIDTH = 16


def retention_correction(odds: torch.Tensor, retains: torch.Tensor, enabled: torch.Tensor) -> torch.Tensor:
    """Log probability relative to a neutral 50:50 odds adjustment, applied only for external carriers."""
    signed = torch.where(retains, odds, -odds).float()
    # log(2 sigmoid(x)), arranged to yield exactly zero at the neutral odds on
    # every backend while remaining finite and differentiable at large logits.
    removed = -torch.expm1(-signed.abs())
    relative = torch.minimum(signed, torch.zeros_like(signed)) + torch.log1p(removed / (2.0 - removed))
    return torch.where(enabled, relative, 0.0)


def product_posterior(
    native: torch.Tensor,
    correction: torch.Tensor,
    peak: torch.Tensor,
    real: torch.Tensor,
    retains: torch.Tensor,
    transfers: torch.Tensor,
    n_peaks: int,
) -> torch.Tensor:
    """Competing explanations of an observed peak, with a uniform-noise alternative.

    Native scores are log density ratios against noise, so the null has logit zero. The branch
    adjusts probabilities of the already matched hypotheses. It leaves the forward emission's
    unconditional product spectrum and its normalizer to kinetics.
    """
    grids = torch.stack((native, native + correction), dim=-1).masked_fill(~real[:, None], -torch.inf)
    # All native real edges precede the sentinel and are grouped in instance-peak order.
    # Other masks leave those indices in their original groups, with zero weight.
    top = segment_amax(grids, peak, n_peaks + 1)[:n_peaks].clamp_min(0.0)
    safe = peak.clamp(max=n_peaks - 1)
    w = torch.exp(grids - top[safe])
    current = w[:, 1]
    pieces = torch.cat((w, (current * retains)[:, None], (current * transfers)[:, None]), dim=-1)
    sums = segment_pool(pieces, peak, n_peaks, presorted=True)
    den = sums[:, :2] + torch.exp(-top)
    log_z = torch.log(den) + top
    return torch.stack((log_z[:, 1] - log_z[:, 0], sums[:, 1] / den[:, 1],
                        sums[:, 2] / den[:, 1], sums[:, 3] / den[:, 1]), dim=-1)


def peer_contrast(
    evidence: torch.Tensor,
    formula: torch.Tensor,
    cand_valid: torch.Tensor,
    ctx_mask: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compare against other same-formula candidates in the native hard context.

    Element counts are packed losslessly, four int16 counts into each int64 word. Arithmetic
    on (batch, candidate, candidate) masks avoids a peak-by-candidate-pair intermediate.
    """
    b, k, p, d = evidence.shape
    fields = formula.long().reshape(b, k, len(ELEMENTS) // 4, 4)
    shift = torch.arange(4, device=formula.device) * 16
    words = ((fields & 0xFFFF) << shift).sum(dim=-1)
    same = (words[:, :, None, :] == words[:, None, :, :]).all(-1)
    other = ~torch.eye(k, dtype=torch.bool, device=words.device)
    peers = same & other & cand_valid[:, :, None] & (cand_valid & ctx_mask)[:, None, :]
    with torch.autocast(evidence.device.type, enabled=False):
        peers = peers.float()
        masked = torch.where(valid[..., None], evidence, 0.0)
        count = torch.bmm(peers, valid.float())
        avg = torch.bmm(peers, masked.view(b, k, p * d)).view(b, k, p, d)
        has_peer = valid & (count > 0)
        contrast = masked - avg / count.clamp_min(1.0)[..., None]
        return torch.where(has_peer[..., None], contrast, 0.0), has_peer


class CarrierProduct(nn.Module):
    """Read product and complement rows, cut depth, acquisition and explicit ion mechanism.

    The cut head weights (fragment, H shift, water loss, isotope order) hypotheses. A separate
    binary carrier head predicts retention/transfer from the same fragment and acquisition.
    Both corrections start at zero. The total evidence adjustment gives the two heads a direct
    learning signal even on a singleton edge and while the comparative projection is zero.
    """

    def __init__(self, d_row: int, d_model: int, n_adducts: int):
        super().__init__()
        h = LATENT_WIDTH
        self.product = nn.Linear(d_row, h, bias=False)
        self.chemistry = nn.Linear(2 * len(ELEMENTS) + MAX_K + 1, h)
        self.acquisition = nn.Linear(SCAN_FEATURES, h)
        self.adduct = nn.Embedding(n_adducts + 1, h)
        self.item = nn.Linear(3, h, bias=False)
        self.cut = nn.Linear(h, 1)
        self.retention = nn.Linear(h, 1)
        self.out = nn.Linear(2 * POSTERIOR_FEATURES, d_model, bias=False)
        for module in (self.cut, self.retention, self.out):
            nn.init.zeros_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        bb: BackboneOut,
        bag: PeakBag,
        row_state: torch.Tensor,
        edge: EdgeTable,
        resp: Responsibilities,
        inst_peak: torch.Tensor,
        ok: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        formula, valid_rows = bb.formula_vec, bb.formula_valid
        mol_formula, formula_mol = bb.mol_formula_vec, bb.formula_mol
        scan, adduct = bb.carrier_scan, bb.carrier_adduct
        cut_counts, carrier_enabled = bb.cut_counts, bb.carrier_enabled
        if (formula is None or valid_rows is None or mol_formula is None or formula_mol is None
                or scan is None or adduct is None or cut_counts is None or carrier_enabled is None
                or bb.peak_evidence_offset is None):
            raise ValueError("carrier product readout requires native carrier and cut metadata")
        parent_formula = mol_formula[formula_mol.clamp(0, mol_formula.shape[0] - 1)]
        cand_formula = mol_formula[bag.cand_mol.clamp(0, mol_formula.shape[0] - 1)]
        n_peaks = bb.peak_u.shape[0]
        # Lattice normalizer rows can follow the fragment table in row_state.
        # They have no exact cut hypothesis and do not enter this branch.
        n_rows = formula.shape[0]
        formula_edge = (edge.table_row >= 0) & (edge.table_row < n_rows)
        row = torch.where(resp.real & formula_edge, edge.table_row, 0)
        up = bb.peak_u[resp.peak].clamp(0, bb.up_valid.shape[0] - 1)
        acq = bb.up_spec[up].clamp(0, scan.shape[0] - 1)
        real = resp.real & formula_edge & bb.up_valid[up] & bb.u_valid[acq] & valid_rows[row]
        carrier = carrier_enabled[acq] & real
        col = torch.where(real, edge.col, 0)
        retain = (col % N_CARRIER) == 1
        shift = col // (N_LOSS * N_CARRIER) - N_H // 2
        water = col // N_CARRIER % N_LOSS
        isotopes = torch.where(real, edge.iso, 0)

        row_features = torch.where(valid_rows[:, None], row_state[:n_rows], 0.0)
        composition = torch.cat((torch.log1p(formula.float().clamp_min(0.0)),
                                 torch.log1p((parent_formula.float() - formula.float()).clamp_min(0.0)),
                                 cut_counts), dim=-1)
        composition = torch.where(valid_rows[:, None], composition, 0.0).to(row_state.dtype)
        row_h = self.product(row_features) + self.chemistry(composition)
        adduct = torch.where((adduct >= 0) & (adduct < self.adduct.num_embeddings - 1), adduct,
                             self.adduct.num_embeddings - 1)
        scan_features = torch.where(bb.u_valid[:, None], scan, 0.0).to(row_state.dtype)
        scan_h = self.acquisition(scan_features) + self.adduct(adduct).to(row_h.dtype)
        drive = gather(row_h, row) + gather(scan_h, acq)
        ion = torch.stack((shift / (N_H // 2), water / (N_LOSS - 1), isotopes / 2.0), dim=-1)
        cut = self.cut(F.silu(drive + self.item(ion.to(drive.dtype)))).squeeze(-1).float()
        odds = self.retention(F.silu(drive)).squeeze(-1).float()
        correction = cut + retention_correction(odds, retain, carrier)
        post = product_posterior(resp.lam + bb.peak_evidence_offset[up], correction, resp.dead, real,
                                 carrier & retain, carrier & ~retain, n_peaks)

        # Readout only sees the peaks chosen by the shared native selector.
        evidence = torch.where(ok[..., None], F.embedding(inst_peak, post), 0.0)
        contrast, has_peer = peer_contrast(evidence, cand_formula, bag.cand_valid, bag.ctx_mask, ok)
        cell = self.out(torch.cat((evidence, contrast), dim=-1).to(row_state.dtype))
        delta = torch.where(has_peer, contrast[..., 0], evidence[..., 0])
        w = torch.where(ok, bag.w[:, None, :].float(), 0.0)
        read = (delta * w).sum(-1) / w.sum(-1).clamp_min(1e-8)
        return cell, read
