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
N_ALIGNMENTS = 3  # invariant m/z, carrier-corrected neutral mass shift, observed precursor shift
DONOR_FIELDS = (
    "cosine", "modified_cosine", "log_matched_ions", "precursor_delta", "same_adduct", "ce_delta",
)
PAIR_FIELDS = ("tanimoto", *(f"delta_{element}" for element in ELEMENTS))
PEAK_FEATURES = len(PEAK_FIELDS)
DONOR_FEATURES = len(DONOR_FIELDS)
PAIR_FEATURES = len(PAIR_FIELDS)


class LibraryEvidence(NamedTuple):
    """Aligned donor data. B queries, K candidates, P peaks and R references.

    Peaks carry a query intensity plus donor intensity and signed mass residual
    for each alignment. Residuals are divided by tolerance. A missing alignment
    has zero donor intensity. The final alignment uses the observed precursor
    shift, equivalent to matching equal measured losses for singly charged ions.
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
    attention weights and B*P*R*width for donor values. The alignment arm has
    three tokens per donor, conditioned on the bound candidate peak state and
    an alignment-specific candidate–donor chemistry bias.
    """

    def __init__(self, d_model: int, width: int = 32, dropout: float = 0.45, *, separate_alignments: bool = False):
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
        self.alignment_bias = nn.Parameter(torch.zeros(N_ALIGNMENTS, PAIR_FEATURES)) if separate_alignments else None

    def _read_alignments(
        self, q: torch.Tensor, peak: torch.Tensor, donor: torch.Tensor, pair: torch.Tensor,
        measured: torch.Tensor, cand_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compete over distinct measured donor alignments, sharing token values across candidates."""
        # Reuse the same coefficients for the shared query intensity and the two
        # fields belonging to this alignment. Never broadcast token width over K.
        fields = peak[..., 1:].unflatten(-1, (N_ALIGNMENTS, 2))
        shared = F.linear(peak[..., :1], self.peak_kv.weight[:, :1])
        weights = self.peak_kv.weight[:, 1:].unflatten(-1, (N_ALIGNMENTS, 2))
        kv = shared.unsqueeze(-2) + torch.einsum("bprtc,htc->bprth", fields, weights)
        key, value = kv.flatten(2, 3).chunk(2, dim=-1)

        logits = torch.einsum("bkph,bpah->bkpa", q, key).float() * self.scale
        logits = logits.unflatten(-1, (peak.shape[2], N_ALIGNMENTS))
        logits = logits + self.donor_bias(donor).float()[:, None, None, :, :]
        logits = logits + self.pair_bias(pair).float()[:, :, None, :, :]
        logits = logits + F.linear(pair, self.alignment_bias).float()[:, :, None, :, :]
        strength = peak[..., :1] * fields[..., 0]
        readable = measured[..., None] & (strength > 0)
        logits = logits.masked_fill(~(readable[:, None] & cand_valid[:, :, None, None, None]), -torch.inf)
        weight = F.softmax(F.pad(logits.flatten(-2), (0, 1)), dim=-1)[..., :-1].to(value.dtype)
        analog = torch.einsum("bkpa,bpah->bkph", weight, value * strength.flatten(-2)[..., None].to(value.dtype))
        return analog, weight.unflatten(-1, (peak.shape[2], N_ALIGNMENTS))[..., 0]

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
        donor = evidence.donor.to(h.dtype).masked_fill(~donor_valid[..., None], 0)
        pair_valid = cand_valid[:, :, None] & donor_valid[:, None, :]
        pair = evidence.pair.to(h.dtype).masked_fill(~pair_valid[..., None], 0)
        delta = pair[..., 1:]
        pair = torch.cat((pair[..., :1], delta.sign() * torch.log1p(delta.abs()) / 4), dim=-1)

        if self.alignment_bias is not None:
            analog, weight = self._read_alignments(q, peak, donor, pair, measured, cand_valid)
        else:
            key, value = self.peak_kv(peak).chunk(2, dim=-1)
            logits = torch.einsum("bkph,bprh->bkpr", q, key).float() * self.scale
            logits = logits + self.donor_bias(donor).float().squeeze(-1)[:, None, None, :]
            logits = logits + self.pair_bias(pair).float().squeeze(-1)[:, :, None, :]
            readable = matched[:, None, :, :] & cand_valid[:, :, None, None]
            logits = logits.masked_fill(~readable, -torch.inf)
            weight = F.softmax(F.pad(logits, (0, 1)), dim=-1)[..., :-1].to(value.dtype)
            analog = torch.einsum("bkpr,bprh->bkph", weight, value * overlap[..., None].to(value.dtype))

        # The identity path reads only the direct alignment and cannot turn a
        # shifted fragment into exact-reference evidence.
        exact = self.direct_value(peak[..., :3])
        exact_weight = weight * evidence.same_key[:, :, None, :]
        direct = torch.einsum("bkpr,bprh->bkph", exact_weight, exact * exact_overlap[..., None].to(exact.dtype))
        return self.out(torch.cat((analog, direct), dim=-1)).to(h.dtype)
