"""Peak-grounded attention to independent spectral library acquisitions."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELEMENTS

PEAK_FIELDS = (
    "query_sqrt_i", "direct_sqrt_i", "direct_residual", "shifted_sqrt_i",
    "shifted_residual", "neutral_loss_sqrt_i", "neutral_loss_residual",
)
DONOR_FIELDS = (
    "cosine", "modified_cosine", "log_matched_ions", "precursor_delta", "same_adduct", "ce_delta",
)
PAIR_FIELDS = ("tanimoto", *(f"delta_{element}" for element in ELEMENTS))
PEAK_FEATURES = len(PEAK_FIELDS)
DONOR_FEATURES = len(DONOR_FIELDS)
PAIR_FEATURES = len(PAIR_FIELDS)


class LibraryEvidence(NamedTuple):
    """Aligned donor data. B queries, K candidates, P peaks and R references.

    Peak layout matches `casmi.analog_ctx.pack.peak_features[..., 2:9]`, with
    mass residuals divided by alignment tolerance and zeros for missing channels.
    Donor scalars use log1p(matched ions)/5, signed precursor Da/100 and signed
    CE delta/100. Pair atom counts are signed candidate minus donor. Padding
    may contain arbitrary values. The caller binds masks to admitted physical
    acquisitions and supplies exact identity only for independent references.
    """

    peak: torch.Tensor        # (B, P, R, PEAK_FEATURES)
    peak_valid: torch.Tensor  # (B, P, R), measured match on at least one channel
    direct: torch.Tensor      # (B, P, R), measured m/z match
    donor: torch.Tensor       # (B, R, DONOR_FEATURES)
    pair: torch.Tensor        # (B, K, R, PAIR_FEATURES)
    same_key: torch.Tensor    # (B, K, R), exact metric_key identity


class LibraryAnalogFusion(nn.Module):
    """Candidate peak states read compact, shared evidence at the same ions.

    Donor confidence and candidate chemistry change how much a measured
    template contributes. Values carry observed ion overlap. Exact identity
    opens an additional direct-match value channel, and a zero-valued null
    reference lets the attention abstain. Storage scales as B*K*P*R for
    attention weights and B*P*R*width for donor values.
    """

    def __init__(self, d_model: int, width: int = 32, dropout: float = 0.45):
        super().__init__()
        if min(d_model, width) < 1 or not 0 <= dropout <= 1:
            raise ValueError("positive widths and a dropout probability in [0, 1] are required")
        self.dropout = dropout
        self.scale = width ** -0.5
        self.query = nn.Linear(d_model, width, bias=False)
        self.peak_kv = nn.Linear(PEAK_FEATURES, 2 * width, bias=False)
        self.donor_bias = nn.Linear(DONOR_FEATURES, 1, bias=False)
        self.pair_bias = nn.Linear(PAIR_FEATURES, 1, bias=False)
        self.direct_value = nn.Linear(3, width, bias=False)
        self.out = nn.Linear(2 * width, d_model, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, h: torch.Tensor, evidence: LibraryEvidence, peak_valid: torch.Tensor,
                cand_valid: torch.Tensor) -> torch.Tensor:
        if evidence.peak.shape[2] == 0:
            return torch.zeros_like(h)
        measured = evidence.peak_valid & peak_valid[:, :, None]
        if self.training and self.dropout:
            keep = torch.rand((measured.shape[0], 1, 1), device=h.device) >= self.dropout
            measured = measured & keep
        peak = evidence.peak.to(h.dtype).masked_fill(~measured[..., None], 0)
        q_i, direct_i, _, shifted_i, _, loss_i, _ = peak.unbind(-1)
        # Simultaneous channels may identify the same ion.
        overlap = q_i * torch.maximum(direct_i, torch.maximum(shifted_i, loss_i))
        matched = measured & (overlap > 0)
        exact_overlap = (q_i * direct_i).masked_fill(~(evidence.direct & matched), 0)

        donor_valid = matched.any(dim=1)
        cell_valid = cand_valid[:, :, None] & matched.any(dim=-1)[:, None, :]
        q = self.query(h.masked_fill(~cell_valid[..., None], 0))
        key, value = self.peak_kv(peak).chunk(2, dim=-1)
        donor = evidence.donor.to(h.dtype).masked_fill(~donor_valid[..., None], 0)
        pair_valid = cand_valid[:, :, None] & donor_valid[:, None, :]
        pair = evidence.pair.to(h.dtype).masked_fill(~pair_valid[..., None], 0)
        delta = pair[..., 1:]
        pair = torch.cat((pair[..., :1], delta.sign() * torch.log1p(delta.abs()) / 4), dim=-1)

        logits = torch.einsum("bkph,bprh->bkpr", q, key).float() * self.scale
        logits = logits + self.donor_bias(donor).float().squeeze(-1)[:, None, None, :]
        logits = logits + self.pair_bias(pair).float().squeeze(-1)[:, :, None, :]
        readable = matched[:, None, :, :] & cand_valid[:, :, None, None]
        logits = logits.masked_fill(~readable, -torch.inf)
        weight = F.softmax(F.pad(logits, (0, 1)), dim=-1)[..., :-1].to(value.dtype)
        analog = torch.einsum("bkpr,bprh->bkph", weight, value * overlap[..., None].to(value.dtype))

        exact = self.direct_value(peak[..., :3])
        exact_weight = weight * evidence.same_key[:, :, None, :]
        direct = torch.einsum("bkpr,bprh->bkph", exact_weight, exact * exact_overlap[..., None].to(exact.dtype))
        return self.out(torch.cat((analog, direct), dim=-1)).to(h.dtype)
