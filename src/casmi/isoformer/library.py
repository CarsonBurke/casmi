"""Peak-grounded attention to independent spectral library acquisitions."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELEMENT_MASSES, ELEMENTS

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
MAX_PEAK_DONORS = 4
MAX_LIBRARY_DONORS = 25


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

    peak: torch.Tensor        # (B, P, R_peak, PEAK_FEATURES)
    peak_valid: torch.Tensor  # (B, P, R_peak), measured match on at least one channel
    direct: torch.Tensor      # (B, P, R_peak), measured m/z match
    donor: torch.Tensor       # (B, R_donor, DONOR_FEATURES), R_donor >= R_peak
    pair: torch.Tensor        # (B, K, R_donor, PAIR_FEATURES)
    same_key: torch.Tensor    # (B, K, R_donor), authorized exact-key observation
    donor_valid: torch.Tensor | None = None  # optional (B, R_donor) guarded presence mask for donor-only tail (R_donor > R_peak)
    flash_entropy: torch.Tensor | None = None  # (B, R_donor), raw retrieval score, zero if unavailable
    same_metric_key: torch.Tensor | None = None  # (B, K, R_donor), literal identity before exact-use eligibility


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
        r_peak = evidence.peak.shape[2]
        if r_peak == 0:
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
        donor = evidence.donor[:, :r_peak].to(h.dtype).masked_fill(~donor_valid[..., None], 0)
        pair_valid = cand_valid[:, :, None] & donor_valid[:, None, :]
        pair = evidence.pair[:, :, :r_peak].to(h.dtype).masked_fill(~pair_valid[..., None], 0)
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
        exact_weight = weight * evidence.same_key[:, :, None, :r_peak]
        direct = torch.einsum("bkpr,bprh->bkph", exact_weight, exact * exact_overlap[..., None].to(exact.dtype))
        return self.out(torch.cat((analog, direct), dim=-1)).to(h.dtype)


class LibraryDonorReadout(nn.Module):
    """Candidate-conditioned donor readout injected into `pooled` right before `post_cand` and `absent_head`.

    Fixes the candidate-blind value bottleneck of peak-only `LibraryAnalogFusion`:
      - Reads explicit candidate–donor chemistry–spectrum interactions (`tanimoto`, `delta_elements`,
        exact monoisotopic mass-shift consistency `|DeltaM(cand-donor) - precursor_delta|`, bilinear
        `tanimoto * {cosine, mod_cosine, direct_overlap, shifted_overlap}`, and `ctx_mask`-only relative
        gaps that are 100% K-equivariant and tail-decoy immune).
      - Cleanly separates `analog` (`~same_key`) and `exact` (`same_key`) into dedicated branches with
        independent zero-init output projections and independent branch dropout so rare exact-identity
        C1 hits can never starve or corrupt pure-analog weights.
      - Runs in fp32 over candidate-donor interactions. Optional Flash retrieval evidence
        adds a bias-free projection after the analog encoder and excludes literal self-matches.
    """

    ANALOG_IN = DONOR_FEATURES + 6 + PAIR_FEATURES + 4 + 5 + 3  # 41
    EXACT_IN = DONOR_FEATURES + 6 + 3  # 15

    def __init__(
        self, d_model: int, d_lib: int = 64, n_heads: int = 4, dropout: float = 0.20, *, flash_analog: bool = False,
    ):
        super().__init__()
        if d_model < 1 or d_lib < n_heads or d_lib % n_heads != 0 or not 0 <= dropout <= 1:
            raise ValueError("d_model >= 1, d_lib divisible by n_heads, and dropout in [0, 1] are required")
        self.d_model = d_model
        self.d_lib = d_lib
        self.n_heads = n_heads
        self.hd = d_lib // n_heads
        self.dropout = dropout
        self.register_buffer(
            "_elem_mass_100",
            torch.as_tensor(ELEMENT_MASSES, dtype=torch.float32) / 100.0,
            persistent=False,
        )

        self.analog_enc = nn.Sequential(
            nn.Linear(self.ANALOG_IN, 2 * d_lib),
            nn.GELU(),
            nn.Linear(2 * d_lib, d_lib),
            nn.GELU(),
        )
        self.analog_logit = nn.Linear(d_lib, n_heads)
        self.analog_val = nn.Linear(d_lib, d_lib)
        self.analog_out = nn.Linear(d_lib, d_model, bias=False)
        nn.init.zeros_(self.analog_out.weight)

        self.exact_enc = nn.Sequential(
            nn.Linear(self.EXACT_IN, d_lib),
            nn.GELU(),
            nn.Linear(d_lib, d_lib),
            nn.GELU(),
        )
        self.exact_logit = nn.Linear(d_lib, n_heads)
        self.exact_val = nn.Linear(d_lib, d_lib)
        self.exact_out = nn.Linear(d_lib, d_model, bias=False)
        nn.init.zeros_(self.exact_out.weight)

        self.analog_flash_proj = None
        if flash_analog:
            # Preserve existing checkpoint shapes and the initial state of shared parameters.
            with torch.random.fork_rng(devices=[]):
                self.analog_flash_proj = nn.Linear(5, d_lib, bias=False)
                nn.init.zeros_(self.analog_flash_proj.weight)
        self.output_layers: tuple[nn.Linear, ...] = (self.analog_out, self.exact_out)

    def _pool_branch(
        self,
        feat: torch.Tensor,
        ok: torch.Tensor,
        enc: nn.Module,
        logit_head: nn.Linear,
        val_head: nn.Linear,
        out_head: nn.Linear,
        *,
        flash_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, K, R, _ = feat.shape
        H, hd = self.n_heads, self.hd
        h = enc(feat)  # (B, K, R, d_lib)
        if flash_feat is not None:
            h = h + self.analog_flash_proj(flash_feat)
        logits = logit_head(h).masked_fill(~ok[..., None], -torch.inf)  # (B, K, R, H)
        # Zero-valued null donor slot along dim=2 lets every head abstain cleanly when all donors are masked/weak.
        padded = F.pad(logits, (0, 0, 0, 1), value=0.0)
        weights = F.softmax(padded, dim=2)[:, :, :-1, :] * ok[..., None].float()  # (B, K, R, H)
        vals = val_head(h).view(B, K, R, H, hd)
        pooled = (weights[..., None] * vals).sum(dim=2).reshape(B, K, self.d_lib)
        return out_head(pooled)

    def forward(
        self,
        evidence: LibraryEvidence,
        peak_valid: torch.Tensor,
        cand_valid: torch.Tensor,
        ctx_mask: torch.Tensor,
        w_peak: torch.Tensor,
    ) -> torch.Tensor:
        B, K = cand_valid.shape
        R_peak = evidence.peak.shape[2]
        R = evidence.donor.shape[1]
        dev = cand_valid.device
        flash_analog = self.analog_flash_proj is not None
        if flash_analog:
            flash_entropy, same_metric_key = evidence.flash_entropy, evidence.same_metric_key
            if (flash_entropy is None or flash_entropy.shape != (B, R) or not flash_entropy.is_floating_point()
                    or same_metric_key is None or same_metric_key.shape != (B, K, R)
                    or same_metric_key.dtype != torch.bool):
                raise ValueError("Flash analog readout requires float flash_entropy [B,R] and bool same_metric_key [B,K,R]")
        if R == 0:
            return torch.zeros((B, K, self.d_model), dtype=torch.float32, device=dev)
        if R < R_peak:
            raise ValueError(f"donor width {R} cannot be smaller than peak alignment width {R_peak}")

        with torch.autocast(dev.type, enabled=False):
            measured = evidence.peak_valid & peak_valid[:, :, None]  # (B, P, R_peak)
            peak_donor_valid = measured.any(dim=1)  # (B, R_peak)
            if evidence.donor_valid is None:
                if R != R_peak:
                    raise ValueError("donor-only tail (R_donor > R_peak) requires an explicit guarded donor_valid mask")
                donor_valid = peak_donor_valid
            else:
                if evidence.donor_valid.shape != (B, R):
                    raise ValueError(f"donor_valid must have shape {(B, R)}, got {tuple(evidence.donor_valid.shape)}")
                # Columns 0..R_peak-1 keep exact peak-alignment binding; auxiliary tail R_peak..R-1 uses guarded donor_valid.
                if R > R_peak:
                    tail_valid = evidence.donor_valid[:, R_peak:].bool() & peak_valid.any(dim=1, keepdim=True)
                    donor_valid = torch.cat((peak_donor_valid, tail_valid), dim=1)
                else:
                    donor_valid = peak_donor_valid & evidence.donor_valid.bool()
            pair_valid = cand_valid[:, :, None] & donor_valid[:, None, :]  # (B, K, R)

            peak = evidence.peak.float().masked_fill(~measured[..., None], 0.0)
            donor = evidence.donor.float().masked_fill(~donor_valid[..., None], 0.0)
            same_key = evidence.same_key & pair_valid
            wp = w_peak.float().masked_fill(~peak_valid, 0.0)

            if self.training and self.dropout > 0.0:
                keep_analog = torch.rand((B, 1, 1), device=dev) >= self.dropout
                keep_exact = torch.rand((B, 1, 1), device=dev) >= self.dropout
            else:
                keep_analog = torch.ones((B, 1, 1), dtype=torch.bool, device=dev)
                keep_exact = keep_analog

            analog_ok = pair_valid & ~same_key & keep_analog
            if flash_analog:
                analog_ok = analog_ok & ~same_metric_key
            exact_ok = same_key[:, :, :R_peak] & keep_exact
            pair_mask = analog_ok if flash_analog else pair_valid
            pair = evidence.pair.float().masked_fill(~pair_mask[..., None], 0.0)

            # Per-donor intensity-weighted peak alignment summary: (B, R_peak, 6) -> zero-padded to (B, R, 6)
            if R_peak > 0:
                q_i, d_i, _, s_i, _, l_i, _ = peak.unbind(-1)
                direct_m = evidence.direct & measured
                direct_sum = (q_i * d_i).masked_fill(~direct_m, 0.0).sum(dim=1)
                shifted_sum = (q_i * s_i).sum(dim=1)
                loss_sum = (q_i * l_i).sum(dim=1)
                any_sum = (q_i * torch.maximum(d_i, torch.maximum(s_i, l_i))).sum(dim=1)
                w_tot = wp.sum(dim=1, keepdim=True).clamp(min=1e-6)
                matched_w_frac = (wp[:, :, None] * measured.float()).sum(dim=1) / w_tot
                direct_w_frac = (wp[:, :, None] * direct_m.float()).sum(dim=1) / w_tot
                peak_sum = (
                    torch.stack([direct_sum, shifted_sum, loss_sum, any_sum, matched_w_frac, direct_w_frac], dim=-1)
                    * peak_donor_valid[..., None].float()
                )
                if R > R_peak:
                    peak_sum = F.pad(peak_sum, (0, 0, 0, R - R_peak), value=0.0)
            else:
                peak_sum = torch.zeros((B, R, 6), dtype=torch.float32, device=dev)

            donor_bkr = donor[:, None, :, :].expand(B, K, R, DONOR_FEATURES)
            peak_bkr = peak_sum[:, None, :, :].expand(B, K, R, 6)
            cos = donor_bkr[..., 0]
            mcos = donor_bkr[..., 1]
            prec_delta = donor_bkr[..., 3]
            same_add = donor_bkr[..., 4]
            d_sum = peak_bkr[..., 0]
            s_sum = peak_bkr[..., 1]

            # Analog branch (strictly ~same_key)
            tan = pair[..., 0]
            raw_delta = pair[..., 1:]
            log_delta = raw_delta.sign() * torch.log1p(raw_delta.abs()) / 4.0
            cand_dm = (raw_delta * self._elem_mass_100).sum(dim=-1)
            dm_da = (cand_dm - prec_delta).abs() * 100.0
            mass_err_log = torch.log1p(dm_da.clamp(max=1000.0)) / 5.0
            mass_match_50mda = torch.exp(-dm_da.clamp(max=100.0) / 0.05) * same_add
            l1_atoms = raw_delta.abs().sum(dim=-1)
            l1_log = torch.log1p(l1_atoms) / 4.0
            same_formula = (l1_atoms < 0.5).float()

            tan_cos = tan * cos
            tan_mcos = tan * mcos
            tan_direct = tan * d_sum
            tan_shifted = tan * s_sum
            tan2_mcos = (tan * tan) * mcos

            # Context-relative features strictly over `ctx_mask & analog_ok` (100% K-equivariant & tail-decoy immune)
            ctx_analog = analog_ok & ctx_mask[:, :, None]
            has_ctx_r = ctx_analog.any(dim=1, keepdim=True)
            ctx_tan_max = torch.where(ctx_analog, tan, torch.full_like(tan, -1e9)).amax(dim=1, keepdim=True)
            ctx_mt_max = torch.where(ctx_analog, tan_mcos, torch.full_like(tan_mcos, -1e9)).amax(dim=1, keepdim=True)
            tan_rel = torch.where(analog_ok & has_ctx_r, tan - ctx_tan_max, 0.0)
            mt_rel = torch.where(analog_ok & has_ctx_r, tan_mcos - ctx_mt_max, 0.0)
            ctx_mt_clean = torch.where(analog_ok & has_ctx_r, ctx_mt_max, 0.0)

            analog_feat = torch.cat(
                [
                    donor_bkr,
                    peak_bkr,
                    tan[..., None],
                    log_delta,
                    torch.stack(
                        [
                            mass_err_log,
                            mass_match_50mda,
                            l1_log,
                            same_formula,
                            tan_cos,
                            tan_mcos,
                            tan_direct,
                            tan_shifted,
                            tan2_mcos,
                            tan_rel,
                            mt_rel,
                            ctx_mt_clean,
                        ],
                        dim=-1,
                    ),
                ],
                dim=-1,
            ) * analog_ok[..., None].float()

            flash_feat = None
            if flash_analog:
                flash = flash_entropy.float()[:, None, :].expand_as(tan).masked_fill(~analog_ok, 0.0)
                flash_sq = flash.square()
                weight = flash_sq.square()
                weighted_tan = weight * tan
                weight_sum = weight.sum(dim=2, keepdim=True)
                mean_tan = weighted_tan.sum(dim=2, keepdim=True) / torch.where(weight_sum > 0, weight_sum, 1.0)
                flash_feat = torch.stack((
                    flash, (flash > 0).float(), tan * flash, weighted_tan,
                    mean_tan.expand_as(flash).masked_fill(~analog_ok, 0.0),
                ), dim=-1)

            out_analog = self._pool_branch(
                analog_feat, analog_ok, self.analog_enc, self.analog_logit, self.analog_val, self.analog_out,
                flash_feat=flash_feat,
            )

            # Exact identity reads only the aligned prefix.
            exact_donor = donor_bkr[:, :, :R_peak]
            exact_peak = peak_bkr[:, :, :R_peak]
            exact_feat = torch.cat(
                [
                    exact_donor,
                    exact_peak,
                    torch.stack(
                        [
                            exact_donor[..., 4] * exact_peak[..., 0],
                            exact_donor[..., 0] * exact_peak[..., 5],
                            exact_donor[..., 1] * exact_peak[..., 4],
                        ],
                        dim=-1,
                    ),
                ],
                dim=-1,
            ) * exact_ok[..., None].float()

            out_exact = self._pool_branch(
                exact_feat, exact_ok, self.exact_enc, self.exact_logit, self.exact_val, self.exact_out,
            )

            return (out_analog + out_exact) * cand_valid[..., None].float()
