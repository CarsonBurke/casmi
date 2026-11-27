"""Unit tests for `CasReadout-v1` (runner-up margin, within-formula contrast, permutation equivariance, all arms)."""

from __future__ import annotations

import torch

from scripts.fwd_cascade.casreadout import (
    ARMS,
    CasReadoutModel,
    _second_best_excluding_self,
    _within_formula_contrast,
    listwise_ce_loss,
)


def _synthetic_bag(B: int = 2, C: int = 6, P: int = 8) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(7)
    dens = torch.randn((B, C, P), generator=g) * 3.0
    dens[0, 3, 2] = float("-inf")
    dens[1, 5, :] = float("-inf")  # invalid candidate row
    dens2 = torch.randn((B, C, P), generator=g) * 3.0
    dens2[1, 5, :] = float("-inf")
    noise = torch.randn((B, C, P), generator=g)
    noise2 = torch.randn((B, C, P), generator=g)
    desc = torch.rand((B, P, 8), generator=g)
    peak_w = torch.rand((B, P), generator=g) + 0.1
    peak_w = peak_w / peak_w.sum(dim=-1, keepdim=True)
    ll1 = torch.randn((B, C), generator=g)
    ll2 = torch.randn((B, C), generator=g)
    valid = torch.tensor([[True, True, True, True, True, False], [True, True, True, True, True, False]])
    peak_valid = torch.ones((B, P), dtype=torch.bool)
    peak_valid[0, -1] = False
    formula_id = torch.tensor([[0, 0, 1, 1, 2, -1], [0, 0, 0, 1, 1, -1]], dtype=torch.long)
    truth = torch.tensor([[True, False, False, False, False, False], [False, True, False, False, False, False]])
    return dict(
        dens=dens,
        noise=noise,
        desc=desc,
        peak_w=peak_w,
        ll1=ll1,
        valid=valid,
        peak_valid=peak_valid,
        formula_id=formula_id,
        dens2=dens2,
        noise2=noise2,
        ll2=ll2,
        truth=truth,
    )


def test_second_best_and_within_formula_exact(deny_cuda):
    d = torch.tensor([[[10.0, 2.0], [6.0, 5.0], [1.0, float("-inf")]]])  # (1, 3, 2)
    sup = torch.isfinite(d)
    sec = _second_best_excluding_self(d, sup)
    # Peak 0: top1=10 (c0), top2=6 (c1) -> sec[c0]=6, sec[c1]=10, sec[c2]=10
    assert torch.allclose(sec[0, :, 0], torch.tensor([6.0, 10.0, 10.0]))
    # Peak 1: top1=5 (c1), top2=2 (c0), c2=-inf -> sec[c0]=5, sec[c1]=2, sec[c2]=-inf
    assert sec[0, 0, 1].item() == 5.0 and sec[0, 1, 1].item() == 2.0 and not torch.isfinite(sec[0, 2, 1])

    fid = torch.tensor([[0, 0, 1]])
    valid = torch.tensor([[True, True, True]])
    fbest, freach = _within_formula_contrast(d, sup, fid, valid)
    # Formula 0 (c0, c1): max peak0=10, peak1=5, reach=1.0; Formula 1 (c2): peak0=1, peak1=-inf, reach=[1, 0]
    assert torch.allclose(fbest[0, 0], torch.tensor([10.0, 5.0]))
    assert torch.allclose(fbest[0, 1], torch.tensor([10.0, 5.0]))
    assert fbest[0, 2, 0].item() == 1.0 and not torch.isfinite(fbest[0, 2, 1])
    assert torch.allclose(freach[0, 2], torch.tensor([1.0, 0.0]))


def test_casreadout_all_arms_equivariance_and_gradients(deny_cuda):
    bag = _synthetic_bag()
    perm = torch.tensor([3, 0, 4, 1, 2, 5])
    for arm in ARMS:
        torch.manual_seed(0)
        m = CasReadoutModel(arm, hidden=16)
        # Non-zero final layer to test true permutation equivariance!
        with torch.no_grad():
            m.mlp[-1].weight.normal_(0.0, 0.2)
            m.mlp[-1].bias.normal_(0.0, 0.1)
        kw = {k: bag[k] for k in ("dens", "noise", "desc", "peak_w", "ll1", "valid", "peak_valid", "formula_id")}
        if arm.startswith("dual_"):
            kw["dens2"] = bag["dens2"]
            kw["noise2"] = bag["noise2"]
            kw["ll2"] = bag["ll2"]
        sc = m(**kw)
        assert sc.shape == (2, 6)
        assert torch.isfinite(sc[bag["valid"]]).all()

        # Permute candidates -> scores must permute identically!
        kw_p = dict(kw)
        for k in ("dens", "noise", "ll1", "valid", "formula_id", "dens2", "noise2", "ll2"):
            if k in kw_p:
                kw_p[k] = kw_p[k][:, perm]
        sc_p = m(**kw_p)
        torch.testing.assert_close(sc_p[0, :5], sc[0, perm[:5]], atol=1e-5, rtol=1e-5)

        # Listwise loss + backward finite gradients
        loss = listwise_ce_loss(sc, bag["truth"], bag["valid"], torch.ones(2))
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
