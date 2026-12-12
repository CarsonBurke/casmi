"""The loss contract (`docs/history/omni-model-2026-11-15.md`, "Training" and C1): the NLL, the matching CEs over a
unit's k x (k + list) grid of scores, rung 1's list CE and prior CE, and G's edit CE. Sums, not means: the step
normalises (`casmi.e2s.ktrain.KStep`'s convention). Owner: the lead (the trainer builder consumes it; the invariance
tests in `tests/models/test_omni.py` bind it).

Scores (`contracts.Scores`). s(i, c) = ll(i, c) + r(i, c): ll the rho-weighted log-likelihood of member i's spectra
under candidate c, w(i, c) their total weight, r R's logit; a unit's grid (U, K, C), member i's truth in column
truth[i] (`contracts.Units`).

Why the matching is built as it is (C1). A discriminative loss over raw scores learns structure-only cues: graph
counts alone separate kgroups truths from the list rows at AUC .69-.75, and 93 % of candidate-direction negatives
are rows without spectra, so nothing in the raw CE stops a term f(c) that says "looks like a measured molecule". Such
a term reaches s at two levels: per spectrum (through every spectrum's log-likelihood: rung 1's noise gate reads the
molecule state, so ll gains w(i, c) f(c), unequal across members of 1-4 spectra) and per cell (r gains f(c)). Each
part is centred in its own gauge, so both cancel exactly:
  candidate direction  for query i, a softmax over the list's columns of the donor-centred score
                           s~(i, c) = ll(i, c) - w(i, c) mean_{j != i} ll(j, c) / w(j, c)
                                      + r(i, c) - mean_{j != i} r(j, c),
                       target truth[i]: the other members' spectra are donors of c's structure-only part. With equal
                       weights this is the design's s(i, c) - mean_{j != i} s(j, c). The mining rounds' log-weights
                       (`q_logw`) are added after centring: they are the sample's correction, not a score.
  query direction      for member j's truth column t_j, a softmax over the unit's members i of
                           q(i, j) = g(i, t_j) - mean_l g(i, t_l),  g(i, c) = ll(i, c) - w(i, c) mu(c) + r(i, c),
                       mu(c) = mean over the members l of ll(l, c) / w(l, c), target i = j: which member's spectra
                       does this structure explain best, relative to the unit's other truths? mu takes the
                       per-spectrum f out (w(i, c) f(c) varies over i), the per-cell f is constant over i, and the
                       row centring over the truths takes out every per-query term (a spectrum's own likelihood
                       scale: its peak count, its noise; constant over c, different between members), which a softmax
                       over queries would otherwise learn instead of the structure (and push rho and the gate to even
                       out). It is a double difference: for k = 2, member 1 wins column t_1 by how much more its
                       spectra prefer t_1 over t_2 than member 2's do.
Truth deletion (the C3 share) acts on the list rows only, in the data layer: the truth's same-key database drawings
and near neighbours leave the list, the truth re-entering only through the common drawing path; the math here is
unchanged. rho (Q's, a sigmoid, unnormalised) is in ll and w, never in `nll`. Inference uses raw scores (no donors
exist for a query). Units with one member have no donors and no query
direction: they contribute neither term (the trainer's stream only builds k >= 2 units). The centring terms keep
their gradient: summed over a unit's queries, only c's score under one member relative to under the others moves,
which is the point.
"""

from __future__ import annotations

import torch

from casmi.forward.likelihood import scatter_lse
from casmi.omni.contracts import Edits, Scores, Units


def _lse(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """log-sum-exp of x over `dim` where `mask`; rows with nothing masked in give a finite value (to be masked out by
    the caller) with zero gradient, never NaN: their entries are read as zeros, not -inf."""
    some = mask.any(dim, keepdim=True)
    return torch.logsumexp(torch.where(mask, x, torch.where(some, -torch.inf, 0.0)), dim)


def nll(spec_ll: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """-sum of the masked instances' log-likelihoods."""
    return -(spec_ll * mask).sum()


def list_ce(s: torch.Tensor, u: Units) -> dict[str, torch.Tensor]:
    """Rung 1's ranking CE (`KLoss`'s "ce"): per real member i, a softmax over its list of raw s(i, c), target
    truth[i]; "units" the number of terms, "top1" how many rank their truth first. A dead row reads one zero cell
    (rung 1's padding), so its CE is 0 with no NaN in the backward. K = 1 is `KLoss` operation for operation."""
    C = s.shape[-1]
    pos = torch.arange(C, device=s.device)
    pad = ~u.member[..., None] & (pos == 0)
    truth = u.truth[..., None]
    ce = torch.logsumexp(torch.where(u.live | pad, s, -torch.inf), -1) - s.gather(-1, truth).squeeze(-1)
    best = torch.where(u.live, s, -torch.inf).argmax(-1)
    return {"ce": torch.where(u.member, ce, 0).sum(), "units": u.member.sum(),
            "top1": (u.member & (best == truth.squeeze(-1))).sum()}


def prior_ce(p: torch.Tensor, u: Units) -> torch.Tensor:
    """Rung 1's prior CE (`KLoss`'s "prior_ce"): per real member a softmax of the prior scores p (U, C) over its
    prior denominator (`Units.prior_den`), target its truth."""
    U, K, C = u.live.shape
    pp = p[:, None, :].expand(U, K, C)
    pad = ~u.member[..., None] & (torch.arange(C, device=p.device) == 0)
    truth = pp.gather(-1, u.truth[..., None]).squeeze(-1)
    pce = torch.logsumexp(torch.where(u.prior_den | pad, pp, -torch.inf), -1) - truth
    return torch.where(u.member, pce, 0).sum()


def _per_weight(sc: Scores, u: Units) -> torch.Tensor:
    """ll / w on live cells (each holds at least one instance, so w > 0), 0 elsewhere."""
    return torch.where(u.live, sc.ll / torch.where(u.live, sc.w, 1.0), 0.0)


def _others_mean(x: torch.Tensor, u: Units) -> torch.Tensor:
    """Per (unit, member, column) the mean of x over the unit's other real members, (U, K, C) (x where k < 2)."""
    tot = torch.where(u.member[..., None], x, 0).sum(1, keepdim=True)
    return (tot - x) / (u.k - 1).clamp(min=1).to(x.dtype)[:, None, None]


def donor_centred(sc: Scores, u: Units) -> torch.Tensor:
    """s~(i, c) (module docstring), (U, K, C); raw s where the unit has fewer than two members (no donors; such rows
    carry no loss)."""
    z = sc.ll - sc.w * _others_mean(_per_weight(sc, u), u)
    if sc.r is not None:
        z = z + sc.r - _others_mean(sc.r, u)
    return torch.where((u.k >= 2)[:, None, None], z, sc.raw)


def query_scores(sc: Scores, u: Units) -> torch.Tensor:
    """q[u, i, j] = g(i, t_j) - mean over real l of g(i, t_l) (module docstring), (U, K, K)."""
    U, K, _ = sc.ll.shape
    mu = torch.where(u.member[..., None], _per_weight(sc, u), 0).sum(1, keepdim=True) / u.k.clamp(min=1)[:, None, None]
    g = sc.ll - sc.w * mu
    if sc.r is not None:
        g = g + sc.r
    col = g.gather(2, u.truth[:, None, :].expand(U, K, K))
    row = torch.where(u.member[:, None, :], col, 0).sum(2, keepdim=True) / u.k.clamp(min=1)[:, None, None]
    return col - row


def matching(sc: Scores, u: Units) -> dict[str, torch.Tensor]:
    """The two directions (module docstring) over a batch's grids: "ce" the candidate direction's summed CE on
    donor-centred scores (+ log-weights), "qce" the query direction's, "units" their common term count (real members
    of units with k >= 2), "top1" the candidate direction's (on centred scores: what training ranks; inference reads
    raw). "raw_ce", "raw_top1": the candidate direction on raw scores (+ log-weights) over the same terms, a
    diagnostic out of the loss (detached): what inference ranks by, so a raw top-1 near 1 with the centred one flat
    is the structure-only signature C1 is built against.

    With R: "gauge", the gauge pin, a loss (the step weighs it, `OConfig.gauge_weight`): per term the mean over the
    list's columns of m(c)^2, m(c) = mean over the unit's members of r(i, c), the member-mean that the centring
    cancels exactly and the matching gradient therefore never moves. Inference reads raw scores (no donors), so
    whatever m(c) R picks up as a by-product of fitting the centred scores would rank there unchecked; the pin holds
    it at 0. Its gradient is the same for every member of a cell, orthogonal to the centred directions, so it
    rewards no f(c) and leaves both CEs' optimum where it was. "gauge_spread" (detached): per term the variance of
    m(c) over the columns, the part of the gauge that would reorder a raw ranking."""
    two = (u.k >= 2)[:, None] & u.member  # (U, K): terms of either direction
    q = query_scores(sc, u)  # [u, i, j]: a softmax over i for each j
    qce = _lse(q, u.member[:, :, None].expand_as(q), 1) - q.diagonal(dim1=1, dim2=2)
    z = donor_centred(sc, u) + u.logw[:, None, :]
    cce = _lse(z, u.live, -1) - z.gather(-1, u.truth[..., None]).squeeze(-1)
    best = torch.where(u.live, z, -torch.inf).argmax(-1)
    raw = sc.raw.detach() + u.logw[:, None, :]
    rce = _lse(raw, u.live, -1) - raw.gather(-1, u.truth[..., None]).squeeze(-1)
    rbest = torch.where(u.live, raw, -torch.inf).argmax(-1)
    out = {"ce": torch.where(two, cce, 0).sum(), "qce": torch.where(two, qce, 0).sum(), "units": two.sum(),
           "top1": (two & (best == u.truth)).sum(), "raw_ce": torch.where(two, rce, 0).sum(),
           "raw_top1": (two & (rbest == u.truth)).sum()}
    return out if sc.r is None else out | gauge(sc.r, u)


def matched_readout(r: torch.Tensor, u: Units, matched: torch.Tensor) -> torch.Tensor:
    """Two member terms per explicitly matched pair, independent of its likelihood margin."""
    cross = r[:, :2].gather(2, u.truth[:, None, :2].expand(-1, 2, -1))
    margin = (cross[:, 0, 0] - cross[:, 0, 1]) + (cross[:, 1, 1] - cross[:, 1, 0])
    return 2 * torch.where(matched, torch.nn.functional.softplus(-margin), 0).sum()


def blocker_readout(sc: Scores, u: Units, ordinary: torch.Tensor) -> torch.Tensor:
    """Supervise centred R on the native likelihood's strongest nontruth in each live donor query."""
    ll, r = sc.ll.detach(), sc.r
    col = torch.arange(ll.shape[-1], device=ll.device)
    own = u.truth[..., None]
    rivals = u.live & (col != own)
    other = torch.where(rivals, ll, -torch.inf).argmax(-1, keepdim=True)
    active = u.member & (u.k >= 2)[:, None] & ordinary[:, None] & rivals.any(-1)
    ell = (ll.gather(-1, other) - ll.gather(-1, own)).squeeze(-1)
    weight = torch.sigmoid(ell / 2.0)
    rr = r - _others_mean(r, u)
    margin = (rr.gather(-1, own) - rr.gather(-1, other)).squeeze(-1)
    return torch.where(active, weight * torch.nn.functional.softplus(-margin), 0).sum()


def challenger_readout(sc: Scores, u: Units, ordinary: torch.Tensor) -> torch.Tensor:
    """R-only CE on a shared slate of donor truths and each member's top four rivals by LL and by LL + R."""
    assert sc.r is not None
    ll = sc.ll.detach()
    active = ordinary & (u.k >= 2)
    live = u.live & active[:, None, None]
    own = u.truth[..., None]
    truth = torch.arange(ll.shape[-1], device=ll.device) == own
    rivals = live & ~truth
    limit = min(4, ll.shape[-1])
    picks = torch.cat([
        score.masked_fill(~rivals, -torch.inf).topk(limit, dim=-1, sorted=False).indices
        for score in (ll, ll + sc.r.detach())
    ], dim=-1)
    picked = torch.zeros_like(live).scatter(-1, picks, True) & rivals
    cols = (picked | (live & truth)).any(dim=1, keepdim=True)

    r = torch.where(live, sc.r, 0.0)
    centred = r - _others_mean(r, u)
    ce = _lse(centred, live & cols, -1) - centred.gather(-1, own).squeeze(-1)
    return torch.where(active[:, None] & u.member, ce, 0.0).sum()


def gauge(r: torch.Tensor, u: Units) -> dict[str, torch.Tensor]:
    """`matching`'s "gauge" and "gauge_spread" of R's logits r (U, K, C): sums over the units of k >= 2, each unit
    weighing k (its terms) times its mean over the list's columns, so the step's division by the term count makes
    both per-term means."""
    cols = u.live.any(1)  # (U, C): the list's columns (the same for every member)
    k = u.k.to(r.dtype)
    m = torch.where(u.live, r, 0).sum(1) / k.clamp(min=1)[:, None]  # (U, C) the member-mean
    n = cols.sum(-1).clamp(min=1).to(r.dtype)
    sq = torch.where(cols, m * m, 0).sum(-1) / n
    md = m.detach()
    mu = torch.where(cols, md, 0).sum(-1, keepdim=True) / n[:, None]
    var = torch.where(cols, (md - mu) ** 2, 0).sum(-1) / n
    two = u.k >= 2
    return {"gauge": torch.where(two, k * sq, 0).sum(), "gauge_spread": torch.where(two, k * var, 0).sum()}


def edit_ce(logits: torch.Tensor, g: Edits) -> dict[str, torch.Tensor]:
    """G's CE: per real pair a softmax over its options (contiguous, `Edits.pair`), target `Edits.target`;
    "edit_ce" the sum, "edit_pairs" the count."""
    P = g.n.shape[0]
    lse = scatter_lse(logits.float(), g.pair, P + 1)[:P]
    first = torch.cumsum(g.n, 0) - g.n
    real = g.n > 0
    target = logits.float()[(first + g.target).clamp(0, logits.shape[0] - 1)]
    return {"edit_ce": torch.where(real, lse - target, 0).sum(), "edit_pairs": real.sum()}
