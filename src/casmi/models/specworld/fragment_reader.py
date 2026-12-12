"""Discriminative peak-to-fragment attention on the native packed physics layout."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELEMENTS
from casmi.data.domains import DOMAINS
from casmi.e2s.gpumatch import ITEMS, expand, match
from casmi.forward.data import MATCH_ABS, MATCH_PPM, N_PEAK_FEATURES
from casmi.forward.model import INDEX_FIELDS, ForwardConfig
from casmi.kernels.gather import segment_pool
from casmi.omni.structure import FragmentEncoder
from casmi.spectra import MAX_CE_VALUES
from casmi.specworld.judge import _swap_rank_covariance


def sum_rows(values: torch.Tensor, owner: torch.Tensor, size: int) -> torch.Tensor:
    return values.new_zeros((size, *values.shape[1:])).index_add(0, owner.long(), values)


def fragment_moments(key, value, slot_formula, n_formulas):
    """Add the sufficient statistics for positive-kernel attention within a formula."""
    moments = torch.cat((key, key * value), -1)
    return segment_pool(moments, slot_formula, n_formulas)


def annotation_moments(counts, peak, error, valid, n_peaks):
    """Pool compatible subformula counts and confidence without using candidate fragments."""
    weight = torch.exp(-2 * error.float().square()).masked_fill(~valid, 0.)
    counts = counts.masked_fill(~valid[:, None], 0).float()
    values = torch.cat((torch.log1p(counts), (counts > 0).float(), torch.ones_like(weight[:, None])), -1)
    total = sum_rows(weight[:, None] * values, peak, n_peaks)
    means, support = total[:, :-1], total[:, -1:]
    return torch.cat((means / support.clamp_min(1e-6), torch.log1p(support)), -1)


class FragmentReader(nn.Module):
    """Match observed peaks and expected fragments with a bank of learned positive kernels.

    Each head has a scalar value and positive key per fragment. Grouping key
    mass and key-weighted values by formula before matching gives exactly the
    same attention as traversing every compatible fragment in that head.
    The soft path gives every fragment nonzero attention even without a match.

    `domains` conditions each acquisition on its instrument domain. A `residual` reader scales its score by a gate
    that starts at zero, so a reader added to a fixed anchor starts as the anchor exactly; it also carries the
    anchor's learned log scale (`anchor_scale`), which starts at one.
    """

    def __init__(self, graph: ForwardConfig, heads: int = 8, *, domains: bool = False, residual: bool = False):
        super().__init__()
        if graph.library:
            raise ValueError("the reader requires a library-blind graph config")
        self.fragments = FragmentEncoder(graph)
        self.heads = heads
        self.fragment_output = nn.Linear(self.fragments.out_dim, 2 * heads)
        self.acquisition = nn.Sequential(
            nn.Linear(2 * MAX_CE_VALUES + 2, 2 * heads), nn.SiLU(), nn.Linear(2 * heads, 2 * heads),
        )
        self.peak_query = nn.Sequential(
            nn.Linear(N_PEAK_FEATURES + 2 * len(ELEMENTS) + 4 + 2 * heads, 4 * heads),
            nn.SiLU(), nn.Linear(4 * heads, 2 * heads),
        )
        self.peak_evidence = nn.Sequential(
            nn.Linear(4 * heads + 2, 4 * heads), nn.SiLU(), nn.Linear(4 * heads, 1, bias=False),
        )
        self.variant_key = nn.Parameter(torch.zeros(ITEMS, heads))
        self.log_temperature = nn.Parameter(torch.tensor(1.4))
        self.domain = nn.Embedding(len(DOMAINS), 2 * heads) if domains else None
        self.gate = nn.Parameter(torch.zeros(())) if residual else None
        self.anchor_log_scale = nn.Parameter(torch.zeros(())) if residual else None

    def anchor_scale(self):
        return self.anchor_log_scale.float().exp()

    def encode_peaks(self, raw, x, annotations):
        ce = x["u_ce"]
        known = ce.isfinite()
        acquisition = self.acquisition(torch.cat((
            ce.masked_fill(~known, 0.).float() / 100., known.float(),
            x["u_charge"][:, None].float(), x["u_pmz"][:, None].float() / 500.,
        ), -1))
        if self.domain is not None:
            acquisition = acquisition + self.domain(x["u_domain"])
        scan = x["up_spec"].clamp_max(len(ce) - 1)
        mz = x["up_mz"].float()
        relative_mass = mz / x["u_pmz"][scan].float().clamp_min(1.)
        peak_input = torch.cat((
            raw["p_feat"], annotations, mz[:, None] / 500., relative_mass[:, None],
            x["up_w"][:, None], acquisition[scan],
        ), -1)
        peak = self.peak_query(peak_input.masked_fill(~x["up_valid"][:, None], 0.))
        hard, soft = peak.float().chunk(2, -1)
        return hard.softmax(-1), soft.softmax(-1), acquisition.float()

    def forward(self, raw, shape, annotations, *, hits, native_order=False, window_capacity=None):
        """Return one score per physical candidate/acquisition and native overflow counters."""
        graph, geometry = expand(raw, shape, native_order=native_order)
        indexed = {name: value.long() if name in INDEX_FIELDS else value for name, value in graph.items()}
        frag, _ = self.fragments(indexed)
        key, value = self.fragment_output(frag).float().chunk(2, -1)
        key = F.softplus(key)
        value = value.tanh()
        moments = fragment_moments(key, value, geometry["slot_formula"], shape.formulas)
        whole = sum_rows(moments, geometry["formula_mol"], shape.mols)
        hard_query, soft_query, ce = self.encode_peaks(raw, geometry, annotations)

        matches, counts = match(graph | geometry, shape.edges, hits, window_capacity=window_capacity)
        edge_peak = matches["e_peak"]
        edge_item = matches["e_item"]
        edge_row, variant = edge_item // ITEMS, edge_item % ITEMS
        edge_valid = (edge_row != shape.item_rows - 1) & (edge_peak != shape.peaks - 1)
        width = (MATCH_PPM * 1e-6 * matches["e_mz"]).clamp_min(MATCH_ABS)
        error = (matches["e_dmz"] / width).float()
        edge_weight = torch.exp(-2 * error.square()).masked_fill(~edge_valid, 0.)
        variant_key = F.softplus(self.variant_key.float() + 0.5)
        edge_keys = variant_key[variant]
        edge_moments = moments[geometry["row_formula"][edge_row]]
        matched = segment_pool(
            edge_moments * torch.cat((edge_keys, edge_keys), -1) * edge_weight[:, None],
            edge_peak.masked_fill(~edge_valid, shape.peaks), shape.peaks, presorted=True,
        )
        matched_key, matched_value = matched.chunk(2, -1)
        whole_key, whole_value = whole.chunk(2, -1)

        # A variant is observed once regardless of how many peaks its
        # tolerance window overlaps. Spread dummy writes, whose value is zero.
        n_items = shape.item_rows * ITEMS
        dummy = torch.arange(shape.edges, device=edge_item.device).remainder(n_items)
        visible = edge_weight.new_zeros(n_items).scatter_reduce(
            0, torch.where(edge_valid, edge_item, dummy), edge_valid.float(), reduce="amax",
        ).view(shape.item_rows, ITEMS)
        bits = torch.arange(ITEMS, device=visible.device)
        allowed = ((matches["item_valid"][:, None] >> bits) & 1).to(variant_key.dtype)
        row_instance = graph["row_spec"].long()
        row_key = moments[geometry["row_formula"], :self.heads]
        row_key = row_key.masked_fill((row_instance == shape.spectra - 1)[:, None], 0.)
        total_key = sum_rows((allowed @ variant_key) * row_key, row_instance, shape.spectra)
        absent_key = sum_rows(((allowed * (1 - visible)) @ variant_key) * row_key,
                              row_instance, shape.spectra)
        ce_key = F.softplus(ce[geometry["inst_spec"], :self.heads])
        total = (total_key * ce_key).sum(-1)
        absent = (absent_key * ce_key).sum(-1)

        instance = graph["peak_spec"].long()
        mol = graph["spec_mol"].long()
        peak_mol = mol[instance]
        physical_peak = geometry["peak_u"]
        hard = hard_query[physical_peak]
        soft = soft_query[physical_peak]
        local_share = matched_key / total_key[instance].clamp_min(1e-6)
        local_value = hard * matched_value / matched_key.clamp_min(1e-6)
        global_value = whole_value[peak_mol] / whole_key[peak_mol].clamp_min(1e-6)
        # A centered soft read responds to the peak-dependent change in
        # attention, even when none of the fragments lie in its mass window.
        global_contrast = (soft - 1 / self.heads) * global_value
        observed = (matched_key.sum(-1) > 0).float()
        weight = graph["peak_w"].float()
        unexplained = weight * (1 - observed)
        peak_score = self.peak_evidence(torch.cat((
            hard * torch.log1p(local_share), local_value, global_contrast, hard * local_share,
            observed[:, None], unexplained[:, None],
        ), -1)).squeeze(-1).float()
        peak_score = peak_score + (hard * torch.log1p(local_share)).sum(-1) - unexplained
        peak_total = sum_rows(peak_score * weight, instance, shape.spectra)
        peak_total = peak_total / sum_rows(weight, instance, shape.spectra).clamp_min(1e-6)

        absence_weight = torch.sigmoid(ce[geometry["inst_spec"], self.heads:].mean(-1))
        score = peak_total - absence_weight * absent / total.clamp_min(1e-6)
        score = self.log_temperature.exp() * score
        if self.gate is not None:
            score = self.gate * score
        return score.masked_fill(~graph["spec_valid"], 0.), counts


def listwise_loss(scores, positive, valid, *, wrong=None, wrong_valid=None, null_weight=1.):
    """Exact metric-key softmax over complete bags, with optional uniform donor targets."""
    def log_partition(logits, mask):
        masked = logits.masked_fill(~mask, -torch.inf)
        masked = torch.where(mask.any(-1, keepdim=True), masked, 0.)
        return masked.logsumexp(-1)

    scores = scores.float()
    size = valid.sum(-1)
    hits = (positive & valid).sum(-1)
    competitive = (size > hits) & (hits > 0)
    decision = log_partition(scores, valid) - log_partition(scores, positive & valid)
    loss = (decision * competitive).sum() / competitive.sum().clamp_min(1)
    if wrong is not None:
        shared = valid if wrong_valid is None else valid & wrong_valid
        size = shared.sum(-1).clamp_min(1)
        comparable = competitive & (size > 1)
        shared = shared & comparable[:, None]
        wrong = wrong.float()
        mean = wrong.masked_fill(~shared, 0.).sum(-1) / size
        null = log_partition(wrong, shared) - mean - size.log()
        right_rank = scores.masked_fill(~shared, -torch.inf)
        wrong_rank = wrong.masked_fill(~shared, -torch.inf)
        covariance = _swap_rank_covariance(right_rank, wrong_rank)
        loss = loss + null_weight * ((null * comparable).sum() / comparable.sum().clamp_min(1) + covariance)
    return loss


def reciprocal_ranks(scores, positive, valid):
    """Expected reciprocal rank of the best-scored truth in each competitive bag, ties broken uniformly as
    `casmi.metric.grouped_rr` does, and the competitive mask. Bags are narrower than the @25 cutoff."""
    scores = scores.float()
    rival = valid & ~positive
    competitive = (positive & valid).any(-1) & rival.any(-1)
    truth = scores.masked_fill(~(positive & valid), -torch.inf).amax(-1, keepdim=True)
    better = (rival & (scores > truth)).sum(-1).float()
    tied = (rival & (scores == truth)).sum(-1).float()
    # Mean of 1/r over r = better+1 .. better+tied+1.
    rr = (torch.digamma(better + tied + 2) - torch.digamma(better + 1)) / (tied + 1)
    return rr.masked_fill(~competitive, 0.), competitive


def pool_acquisitions(score, cell, n_cells):
    """Sum all admitted acquisitions of each candidate drawing."""
    return segment_pool(score.float()[:, None], cell, n_cells).squeeze(-1)


def mine_candidates(scores, positive, valid, sources, limits):
    """Refresh the current model's hardest distinct rivals within each source.

    The supplied slate order breaks exact score ties. Use metric-key order
    when staging a production slate.
    Source bits affect loss admission only. A rival present in several pools
    contributes a single logit to the listwise denominator.
    """
    if any(type(limit) is not int or limit < 0 for limit in limits):
        raise ValueError("mining limits must be nonnegative integers")
    rival = valid & ~positive
    selected = positive & valid
    logits = scores.detach().float()
    for bit, limit in enumerate(limits):
        eligible = rival & ((sources & (1 << bit)) != 0)
        ranked = logits.masked_fill(~eligible, -torch.inf).argsort(dim=-1, descending=True, stable=True)
        top = ranked[:, :limit]
        selected = selected | torch.zeros_like(valid).scatter(1, top, eligible.gather(1, top))
    return selected
