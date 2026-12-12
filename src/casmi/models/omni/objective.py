from __future__ import annotations

import torch

from casmi.models.forward.likelihood import scatter_lse
from casmi.models.omni.contracts import Edits, Scores, Units


def _lse(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    some = mask.any(dim, keepdim=True)
    return torch.logsumexp(torch.where(mask, x, torch.where(some, -torch.inf, 0.0)), dim)


def nll(spec_ll: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return -(spec_ll * mask).sum()


def list_ce(s: torch.Tensor, u: Units) -> dict[str, torch.Tensor]:
    C = s.shape[-1]
    pos = torch.arange(C, device=s.device)
    pad = ~u.member[..., None] & (pos == 0)
    truth = u.truth[..., None]
    ce = torch.logsumexp(torch.where(u.live | pad, s, -torch.inf), -1) - s.gather(-1, truth).squeeze(-1)
    best = torch.where(u.live, s, -torch.inf).argmax(-1)
    return {"ce": torch.where(u.member, ce, 0).sum(), "units": u.member.sum(),
            "top1": (u.member & (best == truth.squeeze(-1))).sum()}


def prior_ce(p: torch.Tensor, u: Units) -> torch.Tensor:
    U, K, C = u.live.shape
    pp = p[:, None, :].expand(U, K, C)
    pad = ~u.member[..., None] & (torch.arange(C, device=p.device) == 0)
    truth = pp.gather(-1, u.truth[..., None]).squeeze(-1)
    pce = torch.logsumexp(torch.where(u.prior_den | pad, pp, -torch.inf), -1) - truth
    return torch.where(u.member, pce, 0).sum()


def _per_weight(sc: Scores, u: Units) -> torch.Tensor:
    return torch.where(u.live, sc.ll / torch.where(u.live, sc.w, 1.0), 0.0)


def _others_mean(x: torch.Tensor, u: Units) -> torch.Tensor:
    tot = torch.where(u.member[..., None], x, 0).sum(1, keepdim=True)
    return (tot - x) / (u.k - 1).clamp(min=1).to(x.dtype)[:, None, None]


def donor_centred(sc: Scores, u: Units) -> torch.Tensor:
    z = sc.ll - sc.w * _others_mean(_per_weight(sc, u), u)
    if sc.r is not None:
        z = z + sc.r - _others_mean(sc.r, u)
    return torch.where((u.k >= 2)[:, None, None], z, sc.raw)


def query_scores(sc: Scores, u: Units) -> torch.Tensor:
    U, K, _ = sc.ll.shape
    mu = torch.where(u.member[..., None], _per_weight(sc, u), 0).sum(1, keepdim=True) / u.k.clamp(min=1)[:, None, None]
    g = sc.ll - sc.w * mu
    if sc.r is not None:
        g = g + sc.r
    col = g.gather(2, u.truth[:, None, :].expand(U, K, K))
    row = torch.where(u.member[:, None, :], col, 0).sum(2, keepdim=True) / u.k.clamp(min=1)[:, None, None]
    return col - row


def matching(sc: Scores, u: Units) -> dict[str, torch.Tensor]:
    two = (u.k >= 2)[:, None] & u.member
    q = query_scores(sc, u)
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
    cross = r[:, :2].gather(2, u.truth[:, None, :2].expand(-1, 2, -1))
    margin = (cross[:, 0, 0] - cross[:, 0, 1]) + (cross[:, 1, 1] - cross[:, 1, 0])
    return 2 * torch.where(matched, torch.nn.functional.softplus(-margin), 0).sum()


def blocker_readout(sc: Scores, u: Units, ordinary: torch.Tensor) -> torch.Tensor:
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
    cols = u.live.any(1)
    k = u.k.to(r.dtype)
    m = torch.where(u.live, r, 0).sum(1) / k.clamp(min=1)[:, None]
    n = cols.sum(-1).clamp(min=1).to(r.dtype)
    sq = torch.where(cols, m * m, 0).sum(-1) / n
    md = m.detach()
    mu = torch.where(cols, md, 0).sum(-1, keepdim=True) / n[:, None]
    var = torch.where(cols, (md - mu) ** 2, 0).sum(-1) / n
    two = u.k >= 2
    return {"gauge": torch.where(two, k * sq, 0).sum(), "gauge_spread": torch.where(two, k * var, 0).sum()}


def edit_ce(logits: torch.Tensor, g: Edits) -> dict[str, torch.Tensor]:
    P = g.n.shape[0]
    lse = scatter_lse(logits.float(), g.pair, P + 1)[:P]
    first = torch.cumsum(g.n, 0) - g.n
    real = g.n > 0
    target = logits.float()[(first + g.target).clamp(0, logits.shape[0] - 1)]
    return {"edit_ce": torch.where(real, lse - target, 0).sum(), "edit_pairs": real.sum()}
