"""Joint spectrum-conditioned ranking of retrieved and generated candidates."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from casmi.specworld.contracts import JudgeOut, MolState, PhysicsOut, SpecAnalogState, SpecWorldConfig


def truth_deleted_valid(
    cand_valid: torch.Tensor,
    correct: torch.Tensor,
    from_db: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Delete DB truth roles in 30% of bags, keeping any generated truth role."""
    if correct.shape != cand_valid.shape or from_db.shape != cand_valid.shape:
        raise ValueError("truth deletion requires aligned candidate masks")
    delete = torch.rand((cand_valid.shape[0], 1), device=cand_valid.device, generator=generator) < .30
    return cand_valid & ~(delete & correct & from_db)


def _rival_max(
    values: torch.Tensor, group: torch.Tensor, valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact leave-one-out group maxima in linear work and space in the bag width."""
    index = group.unsqueeze(-1).expand_as(values)
    values = values.masked_fill(~valid.unsqueeze(-1), -torch.inf)
    empty = torch.full_like(values, -torch.inf)
    maximum = empty.scatter_reduce(1, index, values, reduce="amax", include_self=True).gather(1, index)
    highest = (values == maximum) & valid.unsqueeze(-1)
    count = torch.zeros_like(index, dtype=torch.int32)
    multiplicity = count.scatter_add(1, index, highest.to(count.dtype)).gather(1, index)
    second = empty.scatter_reduce(
        1, index, values.masked_fill(highest, -torch.inf), reduce="amax", include_self=True,
    ).gather(1, index)
    other = torch.where(highest & (multiplicity == 1), second, maximum)
    exists = other.isfinite() & valid.unsqueeze(-1)
    return torch.where(exists, other, 0.), exists


def _competition(
    hit: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    formula: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Explain observed TIC and compare each peak only against same-formula rivals."""
    group = torch.searchsorted(formula.sort(dim=1).values, formula.contiguous())
    reach = (hit * weight).sum(-1)
    unexplained = residual.clamp_min(0.).sum(-1)
    evidence = torch.cat((hit, reach.unsqueeze(-1), -unexplained.unsqueeze(-1)), dim=-1)
    other, exists = _rival_max(evidence, group, valid & (formula >= 0))
    other_hit = other[..., :-2]
    rival = exists[..., :-2]
    return torch.stack((
        reach,
        (hit * (1. - other_hit) * weight * rival).sum(-1),
        ((1. - hit) * other_hit * weight * rival).sum(-1),
        (reach - other[..., -2]) * exists[..., -2],
        (-other[..., -1] - unexplained) * exists[..., -1],
    ), dim=-1)


def _unique_motifs(wl: torch.Tensor, atom_valid: torch.Tensor) -> torch.Tensor:
    """Return [bag, owner, rival, atom] membership unique to the owner.

    Compress complete WL tuples by stable lexicographic sorting. Each rival
    sets a bit at every tuple ID it contains, without allocating atom-pair
    matrices or folding the int64 hashes into a lossy combined hash.
    """
    b, t, a, radii = wl.shape
    flat = wl.reshape(b, t * a, radii)
    order = torch.arange(t * a, device=wl.device).expand(b, -1)
    for r in reversed(range(radii)):
        key = flat[..., r].gather(1, order)
        order = order.gather(1, key.argsort(dim=1, stable=True))
    sorted_wl = flat.gather(1, order.unsqueeze(-1).expand_as(flat))
    new = (sorted_wl[:, 1:] != sorted_wl[:, :-1]).any(dim=-1)
    codes = F.pad(new.to(torch.int64).cumsum(dim=1), (1, 0))
    ids = torch.empty_like(codes).scatter(1, order, codes).reshape(b, t, a)
    sentinel = t * a
    by_rival = torch.zeros((b, t, sentinel + 1), dtype=torch.bool, device=wl.device)
    by_rival = by_rival.scatter(2, ids.masked_fill(~atom_valid, sentinel), True)
    query = ids.flatten(1).unsqueeze(1).expand(-1, t, -1)
    found = by_rival.gather(2, query)
    return (~found.reshape(b, t, t, a).transpose(1, 2)) & atom_valid.unsqueeze(2)


class _PeakAtomLayer(nn.Module):
    """Cross-attend independent atom queries to the shared peak memory."""

    def __init__(self, cfg: SpecWorldConfig):
        super().__init__()
        d = cfg.d_model
        self.heads = cfg.n_heads
        self.head_dim = d // self.heads
        self.atom_norm = nn.LayerNorm(d)
        self.peak_norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.physics_bias = nn.Linear(2, self.heads, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.ffn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))

    def forward(
        self, atoms: torch.Tensor, peaks: torch.Tensor, physics: torch.Tensor, peak_valid: torch.Tensor,
    ) -> torch.Tensor:
        b, k, a, d = atoms.shape
        p = peaks.shape[1]
        queries = self.q(self.atom_norm(atoms)).reshape(b * k, a, self.heads, self.head_dim).transpose(1, 2)
        kv = self.kv(self.peak_norm(peaks)).reshape(b, p, 2, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        kv = kv.unsqueeze(2).expand(-1, -1, k, -1, -1, -1).reshape(2, b * k, self.heads, p, self.head_dim)
        bias = self.physics_bias(physics).permute(0, 1, 3, 2)
        any_peak = peak_valid.any(dim=-1)
        use_peak = peak_valid | (~any_peak[:, None] & (torch.arange(p, device=peaks.device) == 0))
        bias = bias.masked_fill(~use_peak[:, None, None, :], -torch.inf)
        bias = bias.reshape(b * k, self.heads, 1, p).contiguous()
        context = F.scaled_dot_product_attention(queries, kv[0], kv[1], attn_mask=bias)
        context = self.out(context.transpose(1, 2).reshape(b, k, a, d))
        return (context + self.ffn(context)).masked_fill(~any_peak[:, None, None, None], 0.)


class ComplexJudge(nn.Module):
    """Spectrum-side shortlist, exact WL set differences and a separate source prior.

    Competition and pair edges stay within formula. Other formulas can only
    affect candidate scores by displacing a finalist from the shared budget.
    """

    def __init__(
        self, cfg: SpecWorldConfig | None = None, *, confidence: bool = False, tanimoto_confidence: bool = False,
        isodiff_atom_interaction: bool = False,
    ):
        super().__init__()
        cfg = SpecWorldConfig() if cfg is None else cfg
        if cfg.judge_layers < 1:
            raise ValueError("ComplexJudge needs at least one peak–atom layer")
        self.cfg = cfg
        self.isodiff_atom_interaction = isodiff_atom_interaction
        d = cfg.d_model
        self.shift = nn.Linear(4, d, bias=False)
        self.atom_error = nn.Linear(1, d, bias=False)
        self.cross = nn.ModuleList(_PeakAtomLayer(cfg) for _ in range(cfg.judge_layers))
        self.point = nn.Sequential(nn.Linear(d + 9, d), nn.SiLU())
        self.point_score = nn.Linear(d, 1)
        self.motif = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1, bias=False))
        self.absent = nn.Sequential(nn.Linear(d + 2, d), nn.SiLU(), nn.Linear(d, 1))
        self.source = nn.Linear(3, 1, bias=False)
        nn.init.zeros_(self.source.weight)
        if tanimoto_confidence and not confidence:
            raise ValueError("Tanimoto confidence requires the confidence head")
        self.confidence = nn.Linear(d, 1 + int(tanimoto_confidence)) if confidence else None

    def forward(
        self,
        mol: MolState,
        spec: SpecAnalogState,
        physics: PhysicsOut,
        source_feat: torch.Tensor | None = None,
        *,
        morgan_centrality: torch.Tensor | None = None,
    ) -> JudgeOut:
        return self.with_stage_a(mol, spec, physics, source_feat, morgan_centrality=morgan_centrality)[0]

    def with_stage_a(
        self,
        mol: MolState,
        spec: SpecAnalogState,
        physics: PhysicsOut,
        source_feat: torch.Tensor | None = None,
        *,
        morgan_centrality: torch.Tensor | None = None,
    ) -> tuple[JudgeOut, torch.Tensor]:
        """Return the shared-pass pre-IsoDiff logits for a matched ablation."""
        b, k, a, _ = mol.h_atom.shape
        if k == 0 or a == 0 or spec.h_peak.shape[1] == 0:
            raise ValueError("represent empty bags, molecules and spectra with masked padding")
        cand = mol.cand_valid
        atom = mol.atom_mask & cand.unsqueeze(-1)
        peak = spec.peak_valid
        cell = cand.unsqueeze(-1) & peak.unsqueeze(1)
        peaks = spec.h_peak.masked_fill(~peak.unsqueeze(-1), 0.)
        shift = spec.peak_shift_ev.masked_fill(~peak.unsqueeze(-1), 0.).to(peaks.dtype)
        peaks = peaks + self.shift(shift).to(peaks.dtype)
        predicted = physics.peak_hit_prob.float().masked_fill(~cell, 0.)
        residual = physics.peak_residual.float().masked_fill(~cell, 0.)
        # Module 2 reports absolute ion mass and observed-minus-predicted
        # residual in its per-scan units. Recover fractional explanation and
        # normalize the observed mass across scans before comparing candidates.
        observed = (predicted + residual).clamp_min(0.)
        exposure = observed.sum(dim=-1, keepdim=True).clamp_min(1.e-12)
        hit = (predicted / observed.clamp_min(1.e-12)).clamp(0., 1.)
        weight = observed / exposure
        residual = residual / exposure
        competition = _competition(hit, residual, weight, mol.formula_id, cand)

        atom_error = physics.atom_error.masked_fill(~atom, 0.).unsqueeze(-1).to(mol.h_atom.dtype)
        atoms = mol.h_atom.masked_fill(~atom.unsqueeze(-1), 0.) + self.atom_error(atom_error)
        conditioning = torch.stack((hit, residual), dim=-1).to(atoms.dtype)
        state = atoms
        for layer in self.cross:
            context = layer(state, peaks, conditioning, peak)
            state = atoms + context
        context = context.masked_fill(~atom.unsqueeze(-1), 0.)
        pooled = (context.float().sum(dim=-2) / atom.sum(dim=-1, keepdim=True).clamp_min(1).float()).to(context.dtype)
        phys = torch.stack((physics.ll_2cut, physics.ll_unexplained, physics.ll_total, physics.missing_mass), dim=-1)
        scalar = torch.cat((phys.masked_fill(~cand.unsqueeze(-1), 0.), competition), dim=-1).to(pooled.dtype)
        hidden = self.point(torch.cat((pooled, scalar), dim=-1))
        stage_a = (hidden.float() * self.point_score.weight[0].float()).sum(dim=-1) + self.point_score.bias[0]
        stage_a = stage_a.masked_fill(~cand, -torch.inf)

        t = self.cfg.top_k_diff if k >= self.cfg.top_k_diff else k
        # When an exact score tie straddles the cutoff, omit the whole
        # boundary group from IsoDiff. Row order supplies no tie-break signal.
        ranked, indices = stage_a.topk(t, dim=-1)
        eligible = ranked.isfinite()
        if t < k:
            cutoff = ranked[:, -1:]
            spans = (stage_a == cutoff).sum(dim=-1, keepdim=True) > (ranked == cutoff).sum(dim=-1, keepdim=True)
            eligible = eligible & ~(spans & (ranked == cutoff))
        top_formula = mol.formula_id.gather(1, indices)
        pair = (
            eligible[:, :, None] & eligible[:, None, :]
            & (top_formula[:, :, None] == top_formula[:, None, :])
            & (top_formula[:, :, None] >= 0)
            & ~torch.eye(t, dtype=torch.bool, device=indices.device)
        )

        batch = torch.arange(b, device=indices.device).unsqueeze(1)
        top_atom = atom[batch, indices] & eligible.unsqueeze(-1)
        unique = _unique_motifs(mol.wl_hash[batch, indices], top_atom) & pair.unsqueeze(-1)
        # The peak layers update each atom independently of other atom queries.
        # Pooling only unique contextual atoms is equivalent to attending those
        # atoms separately per rival, with the shared peak work performed once.
        motif_input = context[batch, indices]
        if self.isodiff_atom_interaction:
            # A shared peak mixture can carry evidence while varying little by
            # atom. Keep identity in the interaction and keep empty spectra zero.
            atom_input = mol.h_atom[batch, indices]
            signed_credit = -(atom_error[batch, indices] * top_atom.sum(dim=-1, keepdim=True).unsqueeze(-1))
            motif_input = (
                F.layer_norm(motif_input, (motif_input.shape[-1],)) + signed_credit.tanh()
            ) * F.layer_norm(atom_input, (atom_input.shape[-1],))
            informative = unique.any(dim=-1)
            pair = pair & (informative | informative.transpose(-1, -2))
        motif_atom = self.motif(motif_input).squeeze(-1).float()
        if self.isodiff_atom_interaction:
            motif_atom = motif_atom.masked_fill(~peak.any(dim=-1)[:, None, None], 0.)
        evidence = (motif_atom.unsqueeze(2) * unique).sum(dim=-1) / unique.sum(dim=-1).clamp_min(1)
        diff = evidence - evidence.transpose(-1, -2)
        delta = diff.sort(dim=-1).values.sum(dim=-1) / pair.sum(dim=-1).clamp_min(1)
        spec_logits = stage_a + torch.zeros_like(stage_a).scatter(1, indices, delta)

        ordered = spec_logits.sort(dim=-1).values
        any_cand = cand.any(dim=-1)
        safe = torch.where(any_cand[:, None], ordered, 0.)
        n = cand.sum(dim=-1).clamp_min(1)
        log_mean = safe.logsumexp(dim=-1) - n.log()
        bag = torch.stack((safe[:, -1], torch.where(any_cand, log_mean, 0.)), dim=-1)
        absent_in = torch.cat((spec.h_query, bag.to(spec.h_query.dtype)), dim=-1)
        absent_logit = self.absent(absent_in).squeeze(-1).float()
        joint = torch.cat((ordered, absent_logit.unsqueeze(-1)), dim=-1)
        p_absent = (absent_logit - joint.logsumexp(dim=-1)).exp()

        total_logits = spec_logits
        if source_feat is not None:
            if source_feat.shape != (b, k, 3):
                raise ValueError("source_feat must be [bag, candidate, 3]")
            source = source_feat.masked_fill(~cand.unsqueeze(-1), 0.)
            prior = self.source(source.to(self.source.weight.dtype)).squeeze(-1).float()
            total_logits = spec_logits + prior

        tanimoto = exact_match = tanimoto_residual = None
        if self.confidence is not None:
            # Exactness is key-level. A Morgan collision or an equivalent
            # drawing can disagree with it.
            heads = self.confidence
            logits = (hidden.float().unsqueeze(-2) * heads.weight.float()).sum(dim=-1) + heads.bias.float()
            exact_match = logits[..., -1].sigmoid().masked_fill(~cand, 0.)
            if heads.out_features == 2:
                tanimoto_residual = logits[..., 0].tanh().masked_fill(~cand, 0.)
            if morgan_centrality is not None:
                if tanimoto_residual is None:
                    raise ValueError("Morgan centrality requires a Tanimoto confidence head")
                if morgan_centrality.shape != cand.shape:
                    raise ValueError("Morgan centrality must align with candidate slots")
                tanimoto = (tanimoto_residual + morgan_centrality.detach().float()).clamp(0., 1.).masked_fill(~cand, 0.)

        return JudgeOut(
            spec_logits, total_logits, absent_logit, p_absent, diff, indices,
            tanimoto, exact_match, tanimoto_residual, diff_valid=pair,
        ), stage_a


def confidence_score(out: JudgeOut, weight: float = 1.) -> torch.Tensor:
    """Combine the spectrum-side ranking and independently supervised exact probability."""
    if out.pred_exact_match is None:
        raise ValueError("confidence scoring requires a fitted exact-match head")
    return out.spec_logits + weight * out.pred_exact_match


def _confidence_error(logits: torch.Tensor, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    valid = logits.isfinite()
    target = target.detach().float().masked_fill(~valid, 0.)
    error = (prediction - target).square()
    by_bag = error.masked_fill(~valid, 0.).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1)
    return by_bag.sum() / valid.any(dim=-1).sum().clamp_min(1)


def confidence_loss(
    out: JudgeOut, similarity: torch.Tensor, exact: torch.Tensor, *, supervised: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bag-balanced squared Morgan and exact-key losses on labelled live slots."""
    if out.pred_tanimoto_residual is None or out.pred_exact_match is None:
        raise ValueError("confidence supervision requires both confidence heads")
    logits = out.spec_logits
    if similarity.shape != logits.shape or exact.shape != logits.shape:
        raise ValueError("confidence targets must align with candidate slots")
    if supervised is not None:
        if supervised.shape != logits.shape or supervised.dtype != torch.bool:
            raise ValueError("confidence supervision mask must align with candidate slots")
        logits = logits.masked_fill(~supervised, -torch.inf)
    return (_confidence_error(logits, out.pred_tanimoto_residual, similarity)
            + _confidence_error(logits, out.pred_exact_match, exact))


def _isodiff_ranking_loss(out: JudgeOut, present: torch.Tensor) -> torch.Tensor:
    """Give each surviving truth-to-rival edge one signed logistic target."""
    if out.diff_valid is None:
        raise ValueError("IsoDiff supervision requires the finalist edge mask")
    finalists = present.gather(1, out.diff_indices)
    edges = out.diff_valid & finalists.unsqueeze(-1) & ~finalists.unsqueeze(-2)
    by_bag = F.softplus(-out.diff_matrix).masked_fill(~edges, 0.).sum(dim=(-1, -2))
    count = edges.sum(dim=(-1, -2))
    return (by_bag / count.clamp_min(1)).sum() / (count > 0).sum().clamp_min(1)


def _swap_rank_covariance(right: torch.Tensor, wrong: torch.Tensor) -> torch.Tensor:
    """Match SwapGuard's common slots with detached midranks and soft wrong ranks."""
    valid = right.isfinite() & wrong.isfinite()
    count = valid.sum(dim=-1, keepdim=True).clamp_min(1)
    # Exact average ties on the right, in units of the slate width.
    reference = right.detach().float().masked_fill(~valid, torch.inf)
    ordered = reference.sort(dim=-1).values
    left = torch.searchsorted(ordered, reference, out_int32=True)
    end = torch.searchsorted(ordered, reference, right=True, out_int32=True)
    rank = ((left + end - count) / count).masked_fill(~valid, 0.)
    rank_rms = (rank.square().sum(dim=-1, keepdim=True) / count).sqrt()

    # Smooth ascending ranks on the wrong spectrum. The fixed floor keeps
    # nearly identical scores nearly tied and bounds gradients.
    wrong = wrong.float().masked_fill(~valid, 0.)
    centered = (wrong - wrong.sum(dim=-1, keepdim=True) / count).masked_fill(~valid, 0.)
    scale = (centered.detach().square().sum(dim=-1, keepdim=True) / count).sqrt().clamp_min(.25)
    scaled = centered / scale
    differences = scaled.unsqueeze(-1) - scaled.unsqueeze(-2)
    soft_rank = differences.tanh().masked_fill(~valid.unsqueeze(-2), 0.).sum(dim=-1) / count
    covariance = (rank * soft_rank).sum(dim=-1, keepdim=True) / count
    usable = rank_rms > 0.
    normalized = covariance * (3. ** .5) / rank_rms.clamp_min(1.e-6)
    return normalized.square().sum() / usable.sum().clamp_min(1)


def complex_judge_loss(
    out: JudgeOut,
    correct: torch.Tensor,
    *,
    perm: JudgeOut | None = None,
    perm_rows: torch.Tensor | None = None,
    stage_a: torch.Tensor | None = None,
    perm_stage_a: torch.Tensor | None = None,
    pair_weight: float = 1.,
    swap_weight: float = 0.,
    tanimoto_residual_target: torch.Tensor | None = None,
    confidence_weight: float = 1.,
    confidence_swap_weight: float = 1.,
    tanimoto_residual_weight: float = 0.,
    isodiff_weight: float = 0.,
    rank_cov_weight: float = 0.,
    stage_a_null_weight: float = 0.,
) -> torch.Tensor:
    """Joint marginal likelihood of every surviving true role or the absent class.

    Train the spectrum branch independently. A separately calibrated source
    prior does not participate in the spectrum loss or the absence decision.
    Exactness Brier loss supervises every valid DB and generated role, with
    zero confidence on wrong spectra. Graded fidelity is opt-in.
    """
    if correct.shape != out.spec_logits.shape:
        raise ValueError("correct must align with candidate logits")
    joint = torch.cat((out.spec_logits, out.absent_logit.unsqueeze(-1)), dim=-1)
    present = correct & out.spec_logits.isfinite()
    target = torch.cat((present, ~present.any(dim=-1, keepdim=True)), dim=-1)
    loss = (joint.logsumexp(dim=-1) - joint.masked_fill(~target, -torch.inf).logsumexp(dim=-1)).mean()
    if perm is not None:
        p_valid = perm.spec_logits.isfinite()
        active = p_valid.sum(dim=-1) >= 2
        pairs = perm.diff_matrix.masked_fill(~active[:, None, None], 0.).square().float()
        n_active = active.sum().clamp_min(1)
        l_pair = (pairs.sum() / (n_active * pairs.shape[-1] * pairs.shape[-2])).to(perm.diff_matrix.dtype)
        loss = loss + pair_weight * l_pair
        if swap_weight > 0.0:
            # Replace entire inactive rows before logsumexp so all-invalid rows
            # cannot create NaNs in its backward, even with a zero cotangent.
            scores = perm.spec_logits.float().masked_fill(~active[:, None], 0.)
            n_v = p_valid.sum(dim=-1).float().clamp_min(1)
            mean_v = scores.masked_fill(~p_valid, 0.).sum(dim=-1) / n_v
            l_unif = (scores.logsumexp(dim=-1) - mean_v - n_v.log()).clamp_min(0.)
            loss = loss + swap_weight * (l_unif.masked_fill(~active, 0.).sum() / n_active)
    if isodiff_weight:
        loss = loss + isodiff_weight * _isodiff_ranking_loss(out, present)
    if stage_a_null_weight:
        if (stage_a is None or stage_a.shape != correct.shape or perm is None
                or perm_stage_a is None or perm_stage_a.shape != perm.spec_logits.shape):
            raise ValueError("Stage A null supervision requires aligned right and wrong Stage A logits")
        # Fix the point head's logit origin with exactness supervision on the
        # observed spectrum before imposing zero match probability on controls.
        loss = loss + stage_a_null_weight * (
            _confidence_error(stage_a, stage_a.sigmoid(), present)
            + _confidence_error(perm_stage_a, perm_stage_a.sigmoid(), torch.zeros_like(perm_stage_a))
        )
    if rank_cov_weight:
        if perm is None:
            raise ValueError("rank covariance requires a matched wrong-spectrum output")
        right, wrong = out.spec_logits, perm.spec_logits
        if out.pred_exact_match is not None:
            right, wrong = confidence_score(out), confidence_score(perm)
        if perm_rows is not None:
            right = right.index_select(0, perm_rows)
        loss = loss + rank_cov_weight * _swap_rank_covariance(right, wrong)
    if out.pred_exact_match is not None:
        if confidence_weight:
            loss = loss + confidence_weight * _confidence_error(out.spec_logits, out.pred_exact_match, present)
        if confidence_swap_weight:
            if perm is None or perm.pred_exact_match is None:
                raise ValueError("confidence supervision requires a matched wrong-spectrum exact head")
            loss = loss + confidence_swap_weight * _confidence_error(
                perm.spec_logits, perm.pred_exact_match, torch.zeros_like(perm.spec_logits),
            )
    if tanimoto_residual_weight:
        if (out.pred_tanimoto_residual is None or tanimoto_residual_target is None
                or tanimoto_residual_target.shape != correct.shape):
            raise ValueError("Tanimoto supervision requires an aligned target and fidelity head")
        loss = loss + tanimoto_residual_weight * _confidence_error(
            out.spec_logits, out.pred_tanimoto_residual, tanimoto_residual_target,
        )
        if confidence_swap_weight:
            if perm is None or perm.pred_tanimoto_residual is None:
                raise ValueError("Tanimoto supervision requires a matched wrong-spectrum fidelity head")
            loss = loss + tanimoto_residual_weight * confidence_swap_weight * _confidence_error(
                perm.spec_logits, perm.pred_tanimoto_residual, torch.zeros_like(perm.spec_logits),
            )
    return loss
