"""`TransformerBlock(..., queries=k)`, the block's output for its first k tokens only, against the full
block's, and per-parameter learning-rate scales in `casmi.training.make_optimizers`; CPU only."""

import copy
from types import SimpleNamespace

import pytest
import torch

from casmi.training import make_optimizers, set_lr_scale
from casmi.transformer import TransformerBlock

B, N, D, H = 3, 9, 32, 4


def _block(**kw) -> TransformerBlock:
    torch.manual_seed(0)
    return TransformerBlock(D, H, 2, zero_init=False, **kw).double().eval()


def _masks() -> dict[str, tuple[torch.Tensor | None, int]]:
    """Masks by kind, with the query-axis dimension a `queries` call slices (None: the mask broadcasts)."""
    g = torch.Generator().manual_seed(1)
    lengths = torch.tensor([9, 6, 3])
    keys = torch.arange(N)[None] < lengths[:, None]                 # (B, N) key padding
    seg = torch.tensor([[0] * 4 + [1] * 5, [0] * 6 + [-1] * 3, [2] * 3 + [-1] * 6])
    block_diag = (seg[:, :, None] == seg[:, None, :])[:, None]      # (B, 1, N, N): packed spectra
    block_diag |= torch.eye(N, dtype=torch.bool)                    # padding rows attend to themselves
    bias = torch.randn(B, H, N, N, generator=g, dtype=torch.float64)  # additive, per head
    return {"none": (None, -1), "key_padding": (keys[:, None, None], -1), "block_diagonal": (block_diag, 2),
            "additive": (bias, 2)}


@pytest.mark.parametrize("mask_kind", ["none", "key_padding", "block_diagonal", "additive"])
@pytest.mark.parametrize("recipe", [{}, {"qk_norm": False, "relu2": False}])
@pytest.mark.parametrize("k", [1, 4, N])
def test_queries_output_is_the_full_output_of_the_first_tokens(mask_kind, recipe, k):
    block = _block(**recipe)
    x = torch.randn(B, N, D, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    mask, query_dim = _masks()[mask_kind]
    q_mask = mask if query_dim < 0 else mask.narrow(query_dim, 0, k)
    with torch.no_grad():
        full = block(x, mask)
        got = block(x, q_mask, queries=k)
    assert got.shape == (B, k, D)
    torch.testing.assert_close(got, full[:, :k], rtol=1e-12, atol=1e-12)


def test_queries_still_attend_to_every_token():
    """The later tokens are keys and values of the first ones: changing them changes the queries' output."""
    block = _block()
    x = torch.randn(B, N, D, dtype=torch.float64)
    y = x.clone()
    y[:, -1] += torch.randn(D, dtype=torch.float64)  # not a constant shift, which LayerNorm would erase
    with torch.no_grad():
        assert not torch.allclose(block(x, None, queries=2), block(y, None, queries=2))


def test_queries_gradients_are_those_of_the_full_block_sliced():
    block = _block()
    ref = copy.deepcopy(block)
    x = torch.randn(B, N, D, dtype=torch.float64, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    w = torch.randn(B, 3, D, dtype=torch.float64)
    (block(x, None, queries=3) * w).sum().backward()
    (ref(x_ref, None)[:, :3] * w).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-10, atol=1e-12)
    for (name, p), q in zip(block.named_parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-10, atol=1e-12, msg=name)


# make_optimizers(lr_scale=...)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(5, 16)
        self.a = torch.nn.Linear(16, 32)
        self.b = torch.nn.Linear(32, 32)
        self.head = torch.nn.Linear(32, 3)
        self.scale = torch.nn.Parameter(torch.ones(3))
        self.frozen = torch.nn.Parameter(torch.zeros(2), requires_grad=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.head(torch.relu(self.b(torch.relu(self.a(self.emb(t)))))) * self.scale


def _cfg(optimizer: str = "muon"):
    return SimpleNamespace(optimizer=optimizer, lr=3e-3, muon_lr=0.02, weight_decay=0.1, muon_wd=0.0)


def _groups(opts) -> dict[int, tuple[str, float, float]]:
    """Parameter id -> (optimiser, base lr, weight decay) of its group."""
    out = {}
    for opt in opts:
        for g in opt.param_groups:
            for p in g["params"]:
                assert id(p) not in out  # every parameter in one group
                out[id(p)] = (type(opt).__name__, g["base_lr"], g["weight_decay"])
    return out


@pytest.mark.parametrize("optimizer", ["muon", "normuon"])
def test_lr_scale_scales_just_the_given_parameters(optimizer):
    torch.manual_seed(0)
    model = _Model()
    hidden = [model.a.weight, model.b.weight]
    cfg = _cfg(optimizer)
    plain = _groups(make_optimizers(model, hidden, cfg))
    scale = {id(model.b.weight): 0.25, id(model.head.weight): 0.5, id(model.head.bias): 0.5, id(model.emb.weight): 4.0}
    opts = make_optimizers(model, hidden, cfg, lr_scale=scale)
    scaled = _groups(opts)
    trained = {id(p) for p in model.parameters() if p.requires_grad}
    assert set(plain) == set(scaled) == trained
    for pid, (opt, lr, wd) in scaled.items():
        assert (opt, wd) == plain[pid][::2]  # same optimiser and weight decay as unscaled
        assert lr == pytest.approx(plain[pid][1] * scale.get(pid, 1.0), rel=1e-6)
    # Scaled parameters get groups of their own.
    for opt in opts:
        for g in opt.param_groups:
            assert len({scale.get(id(p), 1.0) for p in g["params"]}) == 1
    # The schedule multiplies each group's own base.
    set_lr_scale(opts, 0.5)
    for opt in opts:
        for g in opt.param_groups:
            assert isinstance(g["lr"], torch.Tensor)
            assert g["lr"].item() == pytest.approx(0.5 * g["base_lr"], rel=1e-6)


def test_uniform_lr_scale_scales_every_group_and_the_step():
    """Every parameter at factor k: each group's lr is k times the default, and (without weight decay) so is
    the first step of every parameter, Muon's and AdamW's alike."""
    k = 0.5
    model = _Model()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    ref = copy.deepcopy(model)
    cfg = SimpleNamespace(**{**vars(_cfg()), "weight_decay": 0.0})
    hidden = [model.a.weight, model.b.weight]
    opts_ref = make_optimizers(ref, [ref.a.weight, ref.b.weight], cfg)
    opts = make_optimizers(model, hidden, cfg, lr_scale={id(p): k for p in model.parameters()})
    base = _groups(opts_ref)
    by_name_ref = {n: base[id(p)] for n, p in ref.named_parameters() if p.requires_grad}
    got = _groups(opts)
    for n, p in model.named_parameters():
        if p.requires_grad:
            optimizer, lr, wd = got[id(p)]
            ref_optimizer, ref_lr, ref_wd = by_name_ref[n]
            assert (optimizer, wd) == (ref_optimizer, ref_wd), n
            assert lr == pytest.approx(k * ref_lr, rel=1e-6), n
    for o in (*opts, *opts_ref):
        set_lr_scale([o], 1.0)

    # This tests optimizer scaling, independently of a neural forward/backward.
    # Zero weights expose the displacement directly, without cancellation from
    # subtracting a tiny float32 step from its initial weight. Identical, nonzero
    # gradients and a binary half-rate give exactly half the first update.
    for p, q in zip(model.parameters(), ref.parameters(), strict=True):
        if p.requires_grad:
            gradient = (torch.arange(p.numel(), dtype=p.dtype).reshape(p.shape) % 7 + 1) / 8
            p.grad, q.grad = gradient, gradient.clone()
    for os in (opts, opts_ref):
        for o in os:
            o.step()
    for (n, p), q in zip(model.named_parameters(), ref.parameters(), strict=True):
        if not p.requires_grad:
            continue
        assert torch.count_nonzero(p) > 0 and torch.count_nonzero(q) > 0, n
        torch.testing.assert_close(p, k * q, rtol=0, atol=0, msg=n)
