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
C1_FIELDS = (
    "c1_logit", "c1_prob", "c1_n_matched_log", "c1_compat_pol_frac", "c1_has_match",
)
C1_FEATURES = len(C1_FIELDS)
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

    loss_is_neutral_shift: torch.Tensor | None = None  # (B, P, R_peak), signed same-carrier physical match
    neutral_delta: torch.Tensor | None = None  # (B, P, R_peak), measured carrier-corrected Da
    mcs_core: torch.Tensor | None = None       # (B, K, R_peak, 2), signed native atom words
    mcs_modified: torch.Tensor | None = None   # (B, K, R_peak, 2)
    mcs_valid: torch.Tensor | None = None      # (B, K, R_peak), guarded non-own-key pair
    exact_scan_score: torch.Tensor | None = None  # (B, K), full admissible scan comparator
    exact_scan_valid: torch.Tensor | None = None  # (B, K), measured exact score

    mcs_slot: torch.Tensor | None = None   # (B, K, L), native donor slot for each sparse site, -1 when absent
    topology_ion: torch.Tensor | None = None  # (B, P, R_donor, 3), direct strength, shifted strength, neutral Da
    c1_feat: torch.Tensor | None = None  # (B, K, C1_FEATURES), detached V4-clean C1NeuralMatcher candidate features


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
        *, analog_ok: torch.Tensor | None = None,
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
        if analog_ok is not None:
            logits = logits.masked_fill(~(readable[:, None] & analog_ok[:, :, None, :, None]), -torch.inf)
        else:
            logits = logits.masked_fill(~(readable[:, None] & cand_valid[:, :, None, None, None]), -torch.inf)
        weight = F.softmax(F.pad(logits.flatten(-2), (0, 1)), dim=-1)[..., :-1].to(value.dtype)
        analog = torch.einsum("bkpa,bpah->bkph", weight, value * strength.flatten(-2)[..., None].to(value.dtype))
        return analog, weight.unflatten(-1, (peak.shape[2], N_ALIGNMENTS))[..., 0]

    def forward(
        self, h: torch.Tensor, evidence: LibraryEvidence, peak_valid: torch.Tensor,
        cand_valid: torch.Tensor, *,
        analog_ok: torch.Tensor | None = None,
        exact_ok: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r_peak = evidence.peak.shape[2]
        if r_peak == 0:
            return torch.zeros_like(h)
        measured = evidence.peak_valid & peak_valid[:, :, None]
        if evidence.donor_valid is not None:
            measured = measured & evidence.donor_valid[:, None, :r_peak].bool()
        if analog_ok is None and exact_ok is None and self.training and self.dropout:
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
        a_mask = pair_valid if analog_ok is None else (pair_valid & analog_ok[:, :, :r_peak])
        pair = evidence.pair[:, :, :r_peak].to(h.dtype).masked_fill(~a_mask[..., None], 0)
        delta = pair[..., 1:]
        pair = torch.cat((pair[..., :1], delta.sign() * torch.log1p(delta.abs()) / 4), dim=-1)

        if self.alignment_bias is not None:
            analog, weight = self._read_alignments(
                q, peak, donor, pair, measured, cand_valid,
                analog_ok=a_mask if analog_ok is not None else None,
            )
        else:
            key, value = self.peak_kv(peak).chunk(2, dim=-1)
            logits = torch.einsum("bkph,bprh->bkpr", q, key).float() * self.scale
            logits = logits + self.donor_bias(donor).float().squeeze(-1)[:, None, None, :]
            logits = logits + self.pair_bias(pair).float().squeeze(-1)[:, :, None, :]
            readable = matched[:, None, :, :] & a_mask[:, :, None, :]
            logits = logits.masked_fill(~readable, -torch.inf)
            weight = F.softmax(F.pad(logits, (0, 1)), dim=-1)[..., :-1].to(value.dtype)
            analog = torch.einsum("bkpr,bprh->bkph", weight, value * overlap[..., None].to(value.dtype))

        # The identity path reads only the direct alignment and cannot turn a
        # shifted fragment into exact-reference evidence.
        exact = self.direct_value(peak[..., :3])
        if exact_ok is not None:
            e_mask = pair_valid & exact_ok[:, :, :r_peak]
            shared = F.linear(peak[..., :1], self.peak_kv.weight[:, :1])
            kv_dir = shared + F.linear(peak[..., 1:3], self.peak_kv.weight[:, 1:3])
            key_dir, _ = kv_dir.chunk(2, dim=-1)
            e_logits = torch.einsum("bkph,bprh->bkpr", q, key_dir).float() * self.scale
            e_logits = e_logits + self.donor_bias(donor).float().squeeze(-1)[:, None, None, :]
            e_readable = (evidence.direct & matched)[:, None, :, :] & e_mask[:, :, None, :]
            e_logits = e_logits.masked_fill(~e_readable, -torch.inf)
            exact_weight = F.softmax(F.pad(e_logits, (0, 1)), dim=-1)[..., :-1].to(exact.dtype)
        else:
            exact_weight = weight * evidence.same_key[:, :, None, :r_peak]
        direct = torch.einsum("bkpr,bprh->bkph", exact_weight, exact * exact_overlap[..., None].to(exact.dtype))
        return self.out(torch.cat((analog, direct), dim=-1)).to(h.dtype)


class LibraryReadoutOut(NamedTuple):
    """Detailed outputs from `LibraryDonorReadout.forward_detailed`."""

    pooled: torch.Tensor  # (B, K, d_model) injected before post_cand
    r_lib: torch.Tensor | None = None  # (B, K) direct gated scalar residual added to r_iso
    r_lib_analog: torch.Tensor | None = None  # (B, K) analog portion of r_lib (for C1-vs-C3 absent_head)
    r_lib_exact: torch.Tensor | None = None  # (B, K) exact portion of r_lib
    s_analog: torch.Tensor | None = None  # (B, K) raw pre-gate analog ranking logit (for lib_aux_ce)
    s_exact: torch.Tensor | None = None  # (B, K) raw pre-gate exact ranking logit (for lib_aux_ce)
    has_analog: torch.Tensor | None = None  # (B,) bool post-dropout query mask with >=1 live analog pair
    has_exact: torch.Tensor | None = None  # (B,) bool post-dropout query mask with >=1 live exact pair
    q_conf: torch.Tensor | None = None  # (B, 2) [anb_s1_max (donor_valid), exact_cos_max (exact_ok)]
    r_lib_c1: torch.Tensor | None = None  # (B, K) candidate-anchored C1NeuralMatcher gated scalar residual


def _neighbor_aggregates(
    sim: torch.Tensor,
    tan: torch.Tensor,
    analog_ok: torch.Tensor,
    donor_valid: torch.Tensor,
    cand_valid: torch.Tensor,
    ctx_mask: torch.Tensor,
    cand_formula_id: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute leak-safe `neighbor_analog` candidate aggregates `(B, K, 13)` and query-wide `s1 (B,)` in fp32.

    `s1 = max_r(sim)` is computed strictly over `donor_valid` (identical for all K candidates, zero self-key leak!).
    Candidate features: `[w4, max_st, t1, tmax5, s1_q, ctx_gap(4), ctx_fgap(4)]`.
    """
    B, K, R = tan.shape
    sim_pos = sim.clamp(min=0.0)
    # Query-wide top-1 donor spectral similarity over `donor_valid` (NEVER `analog_ok`, preventing identity leak!)
    sim_q = sim_pos[:, 0, :].masked_fill(~donor_valid, 0.0)
    s1_q = sim_q.amax(dim=-1)  # (B,)

    ok = analog_ok & (sim_pos > 0.0)
    s_ok = torch.where(ok, sim_pos, torch.zeros_like(sim_pos))
    t_ok = torch.where(ok, tan.clamp(0.0, 1.0), torch.zeros_like(tan))
    w4_num = s_ok.square().square()
    w4_den = w4_num.sum(dim=-1)
    w4 = torch.where(w4_den > 0.0, (w4_num * t_ok).sum(dim=-1) / w4_den.clamp(min=1e-8), 0.0)
    max_st = (s_ok * t_ok).amax(dim=-1)

    # Top-1 and Top-5 donors ranked by similarity among `analog_ok`
    sim_for_rank = torch.where(ok, sim_pos, torch.full_like(sim_pos, -1.0))
    top1_idx = sim_for_rank.argmax(dim=-1, keepdim=True)
    has_any = ok.any(dim=-1)
    t1 = torch.where(has_any, t_ok.gather(-1, top1_idx).squeeze(-1), 0.0)
    k5 = min(5, R)
    top5_idx = sim_for_rank.topk(k5, dim=-1).indices
    top5_ok = ok.gather(-1, top5_idx)
    top5_t = torch.where(top5_ok, t_ok.gather(-1, top5_idx), torch.zeros_like(top5_ok, dtype=t_ok.dtype))
    tmax5 = torch.where(has_any, top5_t.amax(dim=-1), 0.0)

    core = torch.stack([w4, max_st, t1, tmax5], dim=-1)  # (B, K, 4)
    # K-equivariant, tail-decoy-immune ctx-relative gaps
    ctx_ok = ctx_mask & cand_valid & has_any
    has_ctx = ctx_ok.any(dim=1, keepdim=True)
    ctx_best = torch.where(ctx_ok[..., None], core, torch.full_like(core, -1e9)).amax(dim=1, keepdim=True)
    ctx_gap = torch.where((cand_valid & has_any)[..., None] & has_ctx[..., None], core - ctx_best, 0.0)

    # Same-formula within-ctx gaps (`fgap`) using `cand_formula_id` when available
    if cand_formula_id is not None:
        vf = cand_formula_id >= 0
        same_f = (cand_formula_id[:, :, None] == cand_formula_id[:, None, :]) & vf[:, :, None] & vf[:, None, :]
        sf_ctx = same_f & ctx_ok[:, None, :]  # (B, K, K)
        has_sf = sf_ctx.any(dim=2)  # (B, K)
        # (B, 1, K, 4) masked by (B, K, K, 1) -> amax over dim=2 -> (B, K, 4)
        sf_best = torch.where(sf_ctx[..., None], core[:, None, :, :], torch.full((1, 1, 1, 1), -1e9, device=core.device, dtype=core.dtype)).amax(dim=2)
        ctx_fgap = torch.where((cand_valid & has_any & has_sf)[..., None], core - sf_best, 0.0)
    else:
        ctx_fgap = ctx_gap

    s1_exp = s1_q[:, None, None].expand(B, K, 1) * cand_valid[..., None].float()
    feat = torch.cat([core, s1_exp, ctx_gap, ctx_fgap], dim=-1) * cand_valid[..., None].float()
    return feat, s1_q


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
    AGG_DIM = 13  # w4, max_st, t1, tmax5, s1_q, ctx_gap(4), ctx_fgap(4)
    EXACT_FLASH_DIM = 3  # flash, has_flash, flash * same_adduct
    C1_GATE_IN = 11  # c1(6) + specuni_ctx(5)

    def __init__(
        self, d_model: int, d_lib: int = 64, n_heads: int = 4, dropout: float = 0.20, *,
        flash_analog: bool = False, direct_logit: bool = False, direct_gate_scale: float = 1.0,
        use_exact_flash_feat: bool = False, use_c1_readout: bool = False,
        c1_dropout: float = 0.35, c1_gate_scale: float = 5.0,
    ):
        super().__init__()
        if d_model < 1 or d_lib < n_heads or d_lib % n_heads != 0 or not 0 <= dropout <= 1:
            raise ValueError("d_model >= 1, d_lib divisible by n_heads, and dropout in [0, 1] are required")
        if not 0 <= c1_dropout <= 1:
            raise ValueError("c1_dropout in [0, 1] is required")
        self.d_model = d_model
        self.d_lib = d_lib
        self.n_heads = n_heads
        self.hd = d_lib // n_heads
        self.dropout = dropout
        self.direct_logit = direct_logit
        self.direct_gate_scale = float(direct_gate_scale)
        self.use_exact_flash_feat = bool(use_exact_flash_feat)
        self.use_c1_readout = bool(use_c1_readout)
        self.c1_dropout = float(c1_dropout)
        self.c1_gate_scale = float(c1_gate_scale)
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

        outs: list[nn.Linear] = [self.analog_out, self.exact_out]
        self.direct_mc_agg = None
        self.direct_fl_agg = None
        self.direct_analog_head = None
        self.direct_exact_head = None
        self.direct_gate = None
        self.absent_lib_head = None
        self.log_tau_analog = None
        self.log_tau_exact = None
        if direct_logit:
            # Fork RNG so shared parameters stay bit-identical to legacy init
            with torch.random.fork_rng(devices=[]):
                self.direct_mc_agg = nn.Sequential(nn.Linear(self.AGG_DIM, d_lib), nn.GELU())
                if flash_analog:
                    self.direct_fl_agg = nn.Linear(self.AGG_DIM, d_lib, bias=False)
                    if self.direct_gate_scale <= 1.0:
                        nn.init.zeros_(self.direct_fl_agg.weight)
                # Raw pre-gate ranking heads (nonzero init so lib_aux_ce immediately trains sharp rankings!)
                self.direct_analog_head = nn.Sequential(
                    nn.Linear(2 * d_lib, d_lib), nn.GELU(), nn.Linear(d_lib, 1, bias=False)
                )
                self.direct_exact_head = nn.Sequential(
                    nn.Linear(d_lib, d_lib // 2), nn.GELU(), nn.Linear(d_lib // 2, 1, bias=False)
                )
                # Zero-init query-donor-confidence fusion gates (trained ONLY by bag_ce -> step-0 exact 0.0!)
                self.direct_gate = nn.Sequential(
                    nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 2)
                )
                nn.init.zeros_(self.direct_gate[-1].weight)
                nn.init.zeros_(self.direct_gate[-1].bias)
                self.direct_gate[-1].weight.scalar = True
                self.direct_gate[-1].bias.scalar = True
                # Zero-init C1-vs-C3 absence delta reading (top_r_lib_analog, top_r_lib_exact, anb_s1_max, exact_cos_max)
                self.absent_lib_head = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))
                nn.init.zeros_(self.absent_lib_head[-1].weight)
                nn.init.zeros_(self.absent_lib_head[-1].bias)
                # Learnable positive aux temperatures for lib_aux_ce (decoupled from fusion gate alpha!)
                self.log_tau_analog = nn.Parameter(torch.zeros(()))
                self.log_tau_exact = nn.Parameter(torch.zeros(()))
                outs.extend((self.direct_gate[-1], self.absent_lib_head[-1]))

        self.exact_flash_proj: nn.Linear | None = None
        if self.use_exact_flash_feat:
            with torch.random.fork_rng(devices=[]):
                self.exact_flash_proj = nn.Linear(self.EXACT_FLASH_DIM, d_lib, bias=False)
                nn.init.zeros_(self.exact_flash_proj.weight)

        self.c1_readout_net: nn.Sequential | None = None
        if self.use_c1_readout:
            with torch.random.fork_rng(devices=[]):
                self.c1_readout_net = nn.Sequential(
                    nn.Linear(self.C1_GATE_IN, 32),
                    nn.GELU(),
                    nn.Linear(32, 16),
                    nn.GELU(),
                    nn.Linear(16, 1),
                )
                nn.init.zeros_(self.c1_readout_net[-1].weight)
                nn.init.zeros_(self.c1_readout_net[-1].bias)
                self.c1_readout_net[-1].weight.scalar = True
                self.c1_readout_net[-1].bias.scalar = True
                outs.append(self.c1_readout_net[-1])
        self.output_layers: tuple[nn.Linear, ...] = tuple(outs)

    def _pool_branch_vec(
        self,
        feat: torch.Tensor,
        ok: torch.Tensor,
        enc: nn.Module,
        logit_head: nn.Linear,
        val_head: nn.Linear,
        *,
        flash_feat: torch.Tensor | None = None,
        flash_proj: nn.Linear | None = None,
    ) -> torch.Tensor:
        B, K, R, _ = feat.shape
        H, hd = self.n_heads, self.hd
        h = enc(feat)  # (B, K, R, d_lib)
        if flash_feat is not None:
            proj = self.analog_flash_proj if flash_proj is None else flash_proj
            h = h + proj(flash_feat)
        logits = logit_head(h).masked_fill(~ok[..., None], -torch.inf)  # (B, K, R, H)
        # Zero-valued null donor slot along dim=2 lets every head abstain cleanly when all donors are masked/weak.
        padded = F.pad(logits, (0, 0, 0, 1), value=0.0)
        weights = F.softmax(padded, dim=2)[:, :, :-1, :] * ok[..., None].float()  # (B, K, R, H)
        vals = val_head(h).view(B, K, R, H, hd)
        return (weights[..., None] * vals).sum(dim=2).reshape(B, K, self.d_lib)

    def _compute_c1_residual(
        self,
        c1_feat: torch.Tensor | None,
        cand_valid: torch.Tensor,
        specuni_ctx: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor | None:
        """Compute zero-init candidate-anchored C1NeuralMatcher residual `(B, K)` jointly calibrated with SpecUni."""
        if self.c1_readout_net is None or c1_feat is None:
            return None
        B, K = cand_valid.shape
        dev = cand_valid.device
        with torch.autocast(dev.type, enabled=False):
            cf = c1_feat.float()
            c1_logit = cf[..., 0].clamp(-15.0, 15.0)
            c1_prob = cf[..., 1].clamp(0.0, 1.0)
            c1_n_log = cf[..., 2].clamp(0.0, 2.0)
            c1_pol = cf[..., 3].clamp(0.0, 1.0)
            c1_has = cf[..., 4] > 0.5

            if self.training and self.c1_dropout > 0.0:
                keep_c1 = torch.rand((B, 1), device=dev) >= self.c1_dropout
            else:
                keep_c1 = torch.ones((B, 1), dtype=torch.bool, device=dev)

            c1_ok = cand_valid & c1_has & (c1_prob > 0.0) & keep_c1
            if self.training:
                # Mild training-only calibration jitter to guard against fit->eval calibration drift
                c1_prob_j = (c1_prob + 0.02 * torch.randn_like(c1_prob)).clamp(0.0, 1.0)
                c1_logit_j = (c1_logit + 0.15 * torch.randn_like(c1_logit)).clamp(-15.0, 15.0)
            else:
                c1_prob_j = c1_prob
                c1_logit_j = c1_logit

            p_eff = torch.where(c1_ok, c1_prob_j, torch.zeros_like(c1_prob_j))
            # Exact O(K) K-equivariant within-bag margin: p_c - max_{c' != c} p_{c'}
            p_max1 = p_eff.amax(dim=1, keepdim=True)
            is_max1 = (p_eff == p_max1) & c1_ok
            n_max1 = is_max1.sum(dim=1, keepdim=True)
            p_max2 = torch.where(c1_ok & (p_eff < p_max1), p_eff, torch.zeros_like(p_eff)).amax(dim=1, keepdim=True)
            p_other = torch.where(is_max1 & (n_max1 == 1), p_max2, p_max1)
            c1_margin = torch.where(c1_ok, p_eff - p_other, torch.zeros_like(p_eff))
            c1_margin_pos = F.relu(c1_margin)

            if specuni_ctx is not None:
                score_0, explained_bag, bag_spec_gate = specuni_ctx
                s0 = score_0.detach().float()
                s0_masked = s0.masked_fill(~cand_valid, -1e9)
                if K >= 2:
                    top2 = torch.topk(s0_masked, k=2, dim=1).values
                    s0_max1, s0_max2 = top2[:, :1], top2[:, 1:2]
                else:
                    s0_max1 = s0_masked[:, :1]
                    s0_max2 = s0_max1
                s0_gap = torch.where(cand_valid, (s0 - s0_max1).clamp(-20.0, 0.0) / 5.0, torch.zeros_like(s0))
                s0_margin = ((s0_max1 - s0_max2).clamp(0.0, 20.0) / 5.0).expand(B, K)
                s0_prob = F.softmax(s0_masked, dim=-1) * cand_valid.float()
                expl_k = explained_bag.detach().float().clamp(0.0, 1.0)
                gate_q = bag_spec_gate.detach().float().clamp(0.0, 1.0)[:, None].expand(B, K)
            else:
                z = torch.zeros((B, K), dtype=torch.float32, device=dev)
                s0_gap = s0_margin = s0_prob = expl_k = gate_q = z

            c1_in = torch.stack(
                [
                    p_eff,
                    torch.where(c1_ok, c1_logit_j / 5.0, torch.zeros_like(c1_logit_j)),
                    c1_margin,
                    c1_margin_pos,
                    torch.where(c1_ok, c1_n_log, torch.zeros_like(c1_n_log)),
                    torch.where(c1_ok, c1_pol, torch.zeros_like(c1_pol)),
                    s0_gap,
                    s0_margin,
                    s0_prob,
                    expl_k,
                    gate_q,
                ],
                dim=-1,
            ) * c1_ok[..., None].float()

            raw_c1 = self.c1_readout_net(c1_in).squeeze(-1)
            # Structurally 0.0 when c1_has_match=False OR c1_prob==0 (zero catalog-existence prior, SwapGuard safe!)
            return self.c1_gate_scale * raw_c1 * c1_ok.float() * p_eff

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
        return out_head(self._pool_branch_vec(feat, ok, enc, logit_head, val_head, flash_feat=flash_feat))

    def absent_delta(
        self, out: LibraryReadoutOut, p_ctx: torch.Tensor, ref: torch.Tensor
    ) -> torch.Tensor | None:
        """Compute zero-init C1-vs-C3 absence delta `(B_q,)` separating analog congeners from exact C1 hits."""
        if self.absent_lib_head is None or out.r_lib_analog is None or out.r_lib_exact is None or out.q_conf is None:
            return None
        with torch.autocast(p_ctx.device.type, enabled=False):
            top_a = (p_ctx * out.r_lib_analog).sum(dim=1).clamp(-20.0, 20.0) / 5.0
            top_e = (p_ctx * out.r_lib_exact).sum(dim=1).clamp(-20.0, 20.0) / 5.0
            feat = torch.stack([top_a, top_e, out.q_conf[:, 0], out.q_conf[:, 1]], dim=-1)
            has_any = ref.any(dim=1)
            return torch.where(has_any, self.absent_lib_head(feat).squeeze(-1), torch.zeros_like(top_a))

    def forward(
        self,
        evidence: LibraryEvidence,
        peak_valid: torch.Tensor,
        cand_valid: torch.Tensor,
        ctx_mask: torch.Tensor,
        w_peak: torch.Tensor,
        cand_formula_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_detailed(evidence, peak_valid, cand_valid, ctx_mask, w_peak, cand_formula_id).pooled

    def forward_detailed(
        self,
        evidence: LibraryEvidence,
        peak_valid: torch.Tensor,
        cand_valid: torch.Tensor,
        ctx_mask: torch.Tensor,
        w_peak: torch.Tensor,
        cand_formula_id: torch.Tensor | None = None,
        *,
        specuni_ctx: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> LibraryReadoutOut:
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
            z_p = torch.zeros((B, K, self.d_model), dtype=torch.float32, device=dev)
            r_lib_c1 = self._compute_c1_residual(evidence.c1_feat, cand_valid, specuni_ctx)
            if not self.direct_logit:
                return LibraryReadoutOut(z_p, r_lib=r_lib_c1, r_lib_c1=r_lib_c1)
            z_k = torch.zeros((B, K), dtype=torch.float32, device=dev)
            z_b = torch.zeros((B,), dtype=torch.bool, device=dev)
            z_c = torch.zeros((B, 2), dtype=torch.float32, device=dev)
            r_lib = r_lib_c1 if r_lib_c1 is not None else z_k
            return LibraryReadoutOut(z_p, r_lib, z_k, z_k, z_k, z_k, z_b, z_b, z_c, r_lib_c1=r_lib_c1)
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

            vec_analog = self._pool_branch_vec(
                analog_feat, analog_ok, self.analog_enc, self.analog_logit, self.analog_val,
                flash_feat=flash_feat,
            )
            out_analog = self.analog_out(vec_analog)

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

            exact_flash_feat = None
            if self.exact_flash_proj is not None and evidence.flash_entropy is not None and R_peak > 0:
                efl = evidence.flash_entropy.float()[:, None, :R_peak].expand(B, K, R_peak).masked_fill(~exact_ok, 0.0)
                exact_flash_feat = torch.stack(
                    (efl, (efl > 0).float(), efl * exact_donor[..., 4]),
                    dim=-1,
                ) * exact_ok[..., None].float()

            vec_exact = self._pool_branch_vec(
                exact_feat, exact_ok, self.exact_enc, self.exact_logit, self.exact_val,
                flash_feat=exact_flash_feat, flash_proj=self.exact_flash_proj,
            )
            out_exact = self.exact_out(vec_exact)
            pooled = (out_analog + out_exact) * cand_valid[..., None].float()
            r_lib_c1 = self._compute_c1_residual(evidence.c1_feat, cand_valid, specuni_ctx)
            if not self.direct_logit:
                return LibraryReadoutOut(pooled, r_lib=r_lib_c1, r_lib_c1=r_lib_c1)

            # Direct zero-prior scalar residual path (decoupled from post_cand LayerNorm & in-sample ll starvation)
            mc_agg, s1_mc = _neighbor_aggregates(
                mcos, tan, analog_ok, donor_valid, cand_valid, ctx_mask, cand_formula_id,
            )
            agg_h = self.direct_mc_agg(mc_agg)
            if flash_analog and self.direct_fl_agg is not None:
                fl_bkr = flash_entropy.float()[:, None, :].expand_as(tan)
                fl_agg, s1_fl = _neighbor_aggregates(
                    fl_bkr, tan, analog_ok, donor_valid, cand_valid, ctx_mask, cand_formula_id,
                )
                agg_h = agg_h + self.direct_fl_agg(fl_agg)
            else:
                s1_fl = torch.zeros_like(s1_mc)

            has_a_cell = analog_ok.any(dim=-1) & cand_valid  # (B, K)
            has_e_cell = exact_ok.any(dim=-1) & cand_valid  # (B, K)
            s_analog = self.direct_analog_head(torch.cat([vec_analog, agg_h], dim=-1)).squeeze(-1) * has_a_cell.float()
            s_exact = self.direct_exact_head(vec_exact).squeeze(-1) * has_e_cell.float()

            # Query-level donor confidence vector (strictly over donor_valid / exact_ok)
            n_don_log = torch.log1p(donor_valid.float().sum(dim=-1)) / 3.0  # (B,)
            exact_cos_max = (
                torch.where(exact_ok, exact_donor[..., 0], torch.zeros_like(exact_donor[..., 0])).amax(dim=(1, 2))
                if R_peak > 0
                else torch.zeros((B,), dtype=torch.float32, device=dev)
            )
            q_gate_in = torch.stack([s1_mc, s1_fl, n_don_log, exact_cos_max], dim=-1)  # (B, 4)
            gates = self.direct_gate(q_gate_in)  # (B, 2), zero-init -> exact 0.0 at step 0!
            # Scale analog gate by `max(s1_mc, s1_fl)` when direct_gate_scale > 1 so novel NPs with weak spectral
            # analogs (s1 -> 0) receive zero flat analog noise while strong-analog W1 bags open smoothly!
            s1_best = torch.maximum(s1_mc, s1_fl)
            a_mult = self.direct_gate_scale * s1_best if self.direct_gate_scale > 1.0 else 1.0
            e_mult = min(self.direct_gate_scale, 2.0) if self.direct_gate_scale > 1.0 else 1.0
            alpha_a = (gates[:, 0] * a_mult)[:, None]
            alpha_e = (gates[:, 1] * e_mult)[:, None]
            r_lib_analog = alpha_a * s_analog
            r_lib_exact = alpha_e * s_exact
            r_lib = r_lib_analog + r_lib_exact
            if r_lib_c1 is not None:
                r_lib = r_lib + r_lib_c1
            r_lib = r_lib * cand_valid.float()

            has_analog = has_a_cell.any(dim=-1)
            has_exact = has_e_cell.any(dim=-1)
            q_conf = torch.stack([torch.maximum(s1_mc, s1_fl), exact_cos_max], dim=-1)
            return LibraryReadoutOut(
                pooled=pooled,
                r_lib=r_lib,
                r_lib_analog=r_lib_analog,
                r_lib_exact=r_lib_exact,
                s_analog=s_analog,
                s_exact=s_exact,
                has_analog=has_analog,
                has_exact=has_exact,
                q_conf=q_conf,
                r_lib_c1=r_lib_c1,
            )
