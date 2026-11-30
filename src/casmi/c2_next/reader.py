"""An observation-conditioned correction to the incumbent's same-formula order."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from casmi.e2s.gpumatch import expand
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.model import INDEX_FIELDS, ForwardModel
from casmi.kernels.match_lik import match_likelihood
from casmi.spectra import MAX_CE_VALUES
from casmi.specworld.fragment_reader import sum_rows


class PathwayEvidence(nn.Module):
    """Run the signed Forward fragment law on all peaks of each physical scan.

    In addition to observed support, the gate-free density carries disproof:
    unobserved predicted ions consume mass in the full fragment partition.
    """

    def __init__(self, forward: ForwardModel):
        super().__init__()
        if forward.cfg.library or not forward.per_peak_noise or forward.residual is not None:
            raise ValueError("expected the library-blind monoisotopic Forward peak-noise model")
        self.forward_model = forward.eval().requires_grad_(False)

    def forward(self, raw, shape, hits):
        features, overflow = self.measure(raw, shape, hits)
        torch._assert_async(overflow == 0, "final-order fragment matching overflow")
        return features

    @torch.no_grad()
    def measure(self, raw, shape, hits):
        batch, physical = expand(raw, shape)
        indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in batch.items()}
        model = self.forward_model
        row_logits, glob, condition, _ = model._ion_logits(indexed)
        noise = model.noise_logits(indexed, glob, condition).contiguous()
        measured = match_likelihood(
            batch | physical, row_logits, noise, model.offset_ppm, model.log_sigma_ppm, model.log_sigma_abs,
            edges=shape.edges, hits=hits, per_peak=True, peak_signal=True,
        )
        acquisition = indexed["peak_spec"]
        weight = batch["peak_w"]
        peak = physical["peak_u"]
        mz = physical["peak_mz"].float()
        precursor = batch["precursor_mz"][acquisition]
        signal = measured["peak_signal"]
        supported = signal.isfinite()
        # Relative to a uniform background over this acquisition's mass range.
        log_ratio = signal + batch["log_range"][acquisition]
        relative_support = torch.where(supported, log_ratio, 0.)
        responsibility = (log_ratio - noise).sigmoid()
        peak_features = torch.cat((
            raw["p_feat"][peak],
            torch.stack((mz / 500., mz / precursor.clamp_min(1.), weight, supported,
                         relative_support.asinh(), responsibility), dim=-1),
        ), -1)
        ce = batch["ce"]
        known = ce.isfinite()
        scan_features = torch.cat((
            ce.masked_fill(~known, 0.).float() / 100.,
            known.float(),
            physical["spec_charge"][:, None].float(),
            batch["precursor_mz"][:, None] / 500.,
            measured["spec_ll"][:, None].asinh(),
            measured["explained"][:, None],
        ), -1)
        valid = batch["spec_valid"]
        peak_features = peak_features.masked_fill(~valid[acquisition, None], 0.)
        scan_features = scan_features.masked_fill(~valid[:, None], 0.)
        features = peak_features, scan_features, acquisition, weight, valid
        return features, measured["edge_overflow"] + measured["hit_overflow"]


class DecisionHead(nn.Module):
    """Convert candidate-specific peak support into additive scan log evidence."""

    def __init__(self, width: int = 32):
        super().__init__()
        self.condition = nn.Sequential(nn.Linear(2 * MAX_CE_VALUES + 4, width), nn.SiLU())
        self.peaks = nn.Linear(N_PEAK_FEATURES + 6, width)
        self.peak_readout = nn.Linear(width, width)
        self.scan_readout = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 1, bias=False))
        # The initialized treatment is exactly the frozen incumbent.
        nn.init.zeros_(self.scan_readout[-1].weight)

    def forward(self, peak, scan, acquisition, weight, valid):
        condition = self.condition(scan)
        peak_state = self.peak_readout(F.silu(self.peaks(peak) + condition[acquisition])).float()
        # Base-peak-normalized intensities and the acquisition-local fragment
        # partition enter before scan pooling. Mask padding before reducing.
        weight = torch.where(valid[acquisition], weight, 0.)
        peak_state = peak_state.masked_fill(~valid[acquisition, None], 0.)
        pooled = sum_rows(weight[:, None] * peak_state, acquisition, len(scan))
        norm = sum_rows(weight, acquisition, len(scan)).clamp_min(1e-6)
        delta = self.scan_readout(torch.cat((pooled / norm[:, None], condition), -1)).squeeze(-1).float()
        return delta.masked_fill(~valid, 0.)


def _key_loss(logits, positive, valid):
    """Grouped conditional NLL that contributes only on competitive lists."""
    truth = valid & positive
    active = truth.any(-1) & (valid & ~positive).any(-1)
    logits = torch.where(active[:, None], logits.float(), 0.)
    support = valid | ~active[:, None]
    hits = truth | ~active[:, None]
    loss = logits.masked_fill(~support, -torch.inf).logsumexp(-1)
    loss = loss - logits.masked_fill(~hits, -torch.inf).logsumexp(-1)
    return loss.sum() / active.sum().clamp_min(1)


def decision_loss(right, wrong, anchor, truth, valid, wrong_valid, donor_truth):
    """Fit the exact-key right list and the observed or counterfactual donor list.

    When the donor is a slate candidate it is a supervised right view of the
    opposite decision. For a foreign donor the slate contains no true key.
    Center the correction there by training toward a uniform conditional order.
    """
    natural = _key_loss(anchor + right, truth, valid)
    wrong_valid = valid & wrong_valid
    reciprocal = (wrong_valid & donor_truth).any(-1)
    crossed = _key_loss(wrong, donor_truth, wrong_valid)
    foreign = ~reciprocal & (wrong_valid.sum(-1) > 1)
    support = wrong_valid & foreign[:, None]
    size = support.sum(-1).clamp_min(1)
    logits = wrong.float().masked_fill(~support, 0.)
    average = logits.sum(-1) / size
    partition = logits.masked_fill(~(support | ~foreign[:, None]), -torch.inf).logsumexp(-1)
    null = (partition - average - size.log()).masked_fill(~foreign, 0.)
    return natural + 0.5 * crossed + 0.5 * null.sum() / foreign.sum().clamp_min(1)
