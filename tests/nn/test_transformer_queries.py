import copy
from types import SimpleNamespace

import pytest
import torch

from casmi.nn.training import make_optimizers, set_lr_scale
from casmi.nn.transformer import TransformerBlock

B, N, D, H = 3, 9, 32, 4


def _block(**kw) -> TransformerBlock:
    torch.manual_seed(0)
    return TransformerBlock(D, H, 2, zero_init=False, **kw).double().eval()


def _masks() -> dict[str, tuple[torch.Tensor | None, int]]:
    g = torch.Generator().manual_seed(1)
    lengths = torch.tensor([9, 6, 3])
    keys = torch.arange(N)[None] < lengths[:, None]
    seg = torch.tensor([[0] * 4 + [1] * 5, [0] * 6 + [-1] * 3, [2] * 3 + [-1] * 6])
    block_diag = (seg[:, :, None] == seg[:, None, :])[:, None]
    block_diag |= torch.eye(N, dtype=torch.bool)
    bias = torch.randn(B, H, N, N, generator=g, dtype=torch.float64)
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
    block = _block()
    x = torch.randn(B, N, D, dtype=torch.float64)
    y = x.clone()
    y[:, -1] += torch.randn(D, dtype=torch.float64)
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
    out = {}
    for opt in opts:
        for g in opt.param_groups:
            for p in g["params"]:
                assert id(p) not in out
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
        assert (opt, wd) == plain[pid][::2]
        assert lr == pytest.approx(plain[pid][1] * scale.get(pid, 1.0), rel=1e-6)
    for opt in opts:
        for g in opt.param_groups:
            assert len({scale.get(id(p), 1.0) for p in g["params"]}) == 1
    set_lr_scale(opts, 0.5)
    for opt in opts:
        for g in opt.param_groups:
            assert isinstance(g["lr"], torch.Tensor)
            assert g["lr"].item() == pytest.approx(0.5 * g["base_lr"], rel=1e-6)


def test_uniform_lr_scale_scales_every_group_and_the_step():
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


def test_default_transformer_block_keeps_exact_parameter_names_and_shapes():
    block = TransformerBlock(D, H, 2)
    names = [n for n, _ in block.named_parameters()]
    assert names == [
        "ln1.weight", "ln1.bias", "qkv.weight", "qkv.bias", "out.weight", "out.bias",
        "ln2.weight", "ln2.bias", "ffn.0.weight", "ffn.0.bias", "ffn.2.weight", "ffn.2.bias",
    ]


def test_opt_in_primitives_are_exact_identities_at_init():
    torch.manual_seed(0)
    base = TransformerBlock(D, H, 2, zero_init=False).double().eval()
    gated = TransformerBlock(D, H, 2, zero_init=False, attn_gate=True, xsa=True, resid_lambdas=True).double().eval()
    missing, unexpected = gated.load_state_dict(base.state_dict(), strict=False)
    assert set(missing) == {"attn_gate.weight", "attn_gate.bias", "xsa_alpha", "resid_lambda", "post_lambda"}
    assert not unexpected
    x = torch.randn(B, N, D, generator=torch.Generator().manual_seed(9), dtype=torch.float64)
    mask, _ = _masks()["additive"]
    with torch.no_grad():
        torch.testing.assert_close(gated(x, mask), base(x, mask), rtol=0, atol=1e-12)
        torch.testing.assert_close(gated(x, mask[:, :, :4], queries=4), base(x, mask[:, :, :4], queries=4), rtol=0, atol=1e-12)


def test_xsa_removes_self_value_projection():
    block = _block(xsa=True)
    with torch.no_grad():
        block.xsa_alpha.fill_(20.0)
        block.out.weight.copy_(torch.eye(D, dtype=torch.float64))
        block.out.bias.zero_()
    x = torch.randn(B, N, D, generator=torch.Generator().manual_seed(11), dtype=torch.float64)
    with torch.no_grad():
        v = block.value_embed(x)
        out = block.attn_branch(x, None).view(B, N, H, D // H).transpose(1, 2)
        v_unit = torch.nn.functional.normalize(v, dim=-1, eps=1e-6)
        dot = (out * v_unit).sum(dim=-1)
    assert dot.abs().max().item() < 1e-10


def test_rms_norm_and_bias_false_have_no_ln_or_bias_params():
    block = TransformerBlock(D, H, 2, zero_init=True, rms_norm=True, bias=False)
    names = [n for n, _ in block.named_parameters()]
    assert block.ln1 is None and block.ln2 is None
    assert names == ["qkv.weight", "out.weight", "ffn.0.weight", "ffn.2.weight"]
    x = torch.randn(B, N, D)
    assert torch.equal(block(x, None), x)
    assert torch.equal(block(x, None, queries=3), x[:, :3])


def test_value_residual_mixes_values_and_preserves_queries_parity():
    block = _block(v_res=True)
    assert getattr(block.v_lambda, "scalar", False) is True
    assert block.v_lambda.item() == pytest.approx(0.5)
    x = torch.randn(B, N, D, generator=torch.Generator().manual_seed(12), dtype=torch.float64)
    v0 = torch.randn(B, H, N, D // H, generator=torch.Generator().manual_seed(13), dtype=torch.float64)
    with torch.no_grad():
        v_emb = block.value_embed(x)
        _, _, v_full = block.qkv(block.ln1(x)).view(B, N, 3, H, D // H).permute(2, 0, 3, 1, 4)
        torch.testing.assert_close(v_emb, v_full, rtol=1e-12, atol=1e-12)
        without_v0 = block(x, None)
        with_v0 = block(x, None, v0=v0)
        assert not torch.allclose(without_v0, with_v0)
        sliced = block(x, None, queries=4, v0=v0)
        torch.testing.assert_close(sliced, with_v0[:, :4], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mask_kind", ["none", "key_padding", "block_diagonal", "additive"])
def test_all_new_primitives_combined_match_full_and_sliced_outputs_and_grads(mask_kind):
    block = _block(attn_gate=True, xsa=True, resid_lambdas=True, rms_norm=True, bias=False, v_res=True)
    with torch.no_grad():
        g = torch.Generator().manual_seed(21)
        block.attn_gate.weight.normal_(generator=g).mul_(0.5)
        block.attn_gate.bias.normal_(generator=g).mul_(0.5)
        block.xsa_alpha.normal_(generator=g).mul_(0.7)
        block.resid_lambda.copy_(torch.tensor([0.9, 1.1], dtype=torch.float64))
        block.post_lambda.copy_(torch.tensor([0.8, 1.2], dtype=torch.float64))
        block.v_lambda.fill_(0.35)
    ref = copy.deepcopy(block)
    x = torch.randn(B, N, D, generator=torch.Generator().manual_seed(22), dtype=torch.float64, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    v0 = torch.randn(B, H, N, D // H, generator=torch.Generator().manual_seed(23), dtype=torch.float64, requires_grad=True)
    v0_ref = v0.detach().clone().requires_grad_()
    mask, query_dim = _masks()[mask_kind]
    k = 4
    q_mask = mask if query_dim < 0 else mask.narrow(query_dim, 0, k)
    w = torch.randn(B, k, D, generator=torch.Generator().manual_seed(24), dtype=torch.float64)
    got = block(x, q_mask, queries=k, v0=v0)
    full = ref(x_ref, mask, v0=v0_ref)[:, :k]
    torch.testing.assert_close(got, full, rtol=1e-12, atol=1e-12)
    (got * w).sum().backward()
    (full * w).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(v0.grad, v0_ref.grad, rtol=1e-10, atol=1e-12)
    for (name, p), q in zip(block.named_parameters(), ref.parameters(), strict=True):
        assert p.grad is not None, name
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-10, atol=1e-12, msg=name)


def test_scalar_tagged_primitives_route_to_zero_wd_scalar_group():
    block = TransformerBlock(D, H, 2, xsa=True, resid_lambdas=True, v_res=True)
    cfg = SimpleNamespace(optimizer="muon", lr=3e-3, muon_lr=0.02, weight_decay=0.1, muon_wd=0.0, scalar_lr_mult=2.0)
    hidden = [block.qkv.weight, block.out.weight, block.ffn[0].weight, block.ffn[2].weight]
    opts = make_optimizers(block, hidden, cfg)
    got = _groups(opts)
    for p in (block.xsa_alpha, block.resid_lambda, block.post_lambda, block.v_lambda):
        opt_name, lr, wd = got[id(p)]
        assert opt_name == "AdamW" and wd == 0.0 and lr == pytest.approx(6e-3, rel=1e-6)
    scaled = _groups(make_optimizers(block, hidden, cfg, lr_scale={id(block.xsa_alpha): 0.25}))
    assert scaled[id(block.xsa_alpha)] == ("AdamW", pytest.approx(1.5e-3, rel=1e-6), 0.0)
    assert scaled[id(block.v_lambda)] == ("AdamW", pytest.approx(6e-3, rel=1e-6), 0.0)

