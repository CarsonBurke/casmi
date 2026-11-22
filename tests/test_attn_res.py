"""`casmi.transformer.AttnRes` (full attention residuals over a block stack) and its molecule-encoder wiring
(`ForwardConfig.attn_res`): at zero pseudo-queries it is the sum residual, so a sum-residual trunk loads into it
unchanged; its queries learn; its depth entropy reads 1 at uniform weights. And `TransformerBlock.forward`, now
written through its branches, is unchanged for every other user. CPU only."""

import math

import pytest
import torch
import torch.nn.functional as F

from casmi.forward.data import N_BOND_CODES, N_SPD_CODES
from casmi.forward.model import ATOM_VOCAB, ForwardConfig, MoleculeEncoder
from casmi.transformer import AttnRes, TransformerBlock, depth_entropy

B, N, D, H, LAYERS = 3, 7, 32, 4, 3


def _blocks(seed: int = 0) -> torch.nn.ModuleList:
    """Blocks with nonzero output projections (zero_init=False): each branch writes to the stream."""
    torch.manual_seed(seed)
    return torch.nn.ModuleList(TransformerBlock(D, H, 2, zero_init=False) for _ in range(LAYERS)).double().eval()


def _x(seed: int = 1) -> torch.Tensor:
    return torch.randn(B, N, D, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def _bias() -> torch.Tensor:
    return torch.randn(B, H, N, N, generator=torch.Generator().manual_seed(3), dtype=torch.float64)


def _reference_block(block: TransformerBlock, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The block's forward as it was written before the branch split (eval: no dropout)."""
    B_, N_, d = x.shape
    h = block.ln1(x)
    q, k, v = block.qkv(h).view(B_, N_, 3, block.heads, d // block.heads).permute(2, 0, 3, 1, 4)
    if block.qk_norm:
        q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
    a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    x = x + block.out(a.transpose(1, 2).reshape(B_, N_, d))
    return x + block.ffn(block.ln2(x))


@pytest.mark.parametrize("recipe", [{}, {"qk_norm": False, "relu2": False}])
def test_block_forward_is_unchanged_bitwise(recipe):
    torch.manual_seed(0)
    block = TransformerBlock(D, H, 2, zero_init=False, **recipe).double().eval()
    x, bias = _x(), _bias()
    assert torch.equal(block(x, bias), _reference_block(block, x, bias))


def test_zero_queries_are_the_sum_residual():
    blocks, x, bias = _blocks(), _x(), _bias()
    res = AttnRes(D, LAYERS).double()
    assert not res.query.any()
    summed = x
    for b in blocks:
        summed = b(summed, bias)
    torch.testing.assert_close(res(blocks, x, bias), summed, rtol=0, atol=1e-12)


def test_queries_change_the_stream_and_learn():
    blocks, x, bias = _blocks(), _x(), _bias()
    res = AttnRes(D, LAYERS).double()
    res(blocks, x, bias).square().sum().backward()
    g = res.query.grad
    assert g is not None and g.shape == (2 * LAYERS + 1, D)
    # every reader past the first sees more than one source, so its query has a gradient; the first reads x alone
    assert not g[0].any() and (g[1:].norm(dim=-1) > 0).all()
    with torch.no_grad():
        res.query.normal_(generator=torch.Generator().manual_seed(4))
        y = res(blocks, x, bias)
    summed = x
    for b in blocks:
        summed = b(summed, bias)
    assert (y - summed).abs().max() > 1e-3


def test_one_source_reader_and_the_weights_are_a_softmax_over_depth():
    """With a large query on one reader the mixture is n times the source it points at."""
    blocks, x, bias = _blocks(), _x(), _bias()
    res = AttnRes(D, LAYERS).double()
    values = [x, blocks[0].attn_branch(x, bias)]
    with torch.no_grad():
        res.query[1] = 1e4 * values[1].mean((0, 1)) / values[1].mean((0, 1)).norm()
    h = res.mix(1, values, [res.logits(v) for v in values])
    rms = [v.square().mean(-1).add(res.eps).rsqrt() for v in values]
    a = torch.softmax(torch.stack([(v @ res.query[1]) * r for v, r in zip(values, rms, strict=True)]), 0)
    torch.testing.assert_close(h, 2 * (a[0, ..., None] * values[0] + a[1, ..., None] * values[1]))


def test_depth_entropy_is_one_at_uniform_and_traces_every_reader():
    blocks, x, bias = _blocks(), _x(), _bias()
    holder = torch.nn.Module()
    holder.res = AttnRes(D, LAYERS).double()
    ent = depth_entropy(holder, lambda: holder.res(blocks, x, bias))
    assert list(ent) == ["res"] and len(ent["res"]) == 2 * LAYERS + 1
    assert all(math.isclose(e, 1.0, abs_tol=1e-9) for e in ent["res"])
    assert holder.res.trace is None  # off again after the call
    with torch.no_grad():
        holder.res.query.normal_(generator=torch.Generator().manual_seed(5)).mul_(10)
    ent = depth_entropy(holder, lambda: holder.res(blocks, x, bias))["res"]
    assert ent[0] == 1.0 and all(0 <= e < 1 for e in ent[1:])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_under_autocast_zero_queries_are_the_sum_residual_to_float32(dtype):
    """Autocast (CPU here; the trainer's is CUDA bf16) leaves the stream float32 and the weights unrounded: the
    mixture of low-precision branches at w = 0 is their float32 sum, to float32 rounding, as the running sum is."""
    blocks, x, bias = _blocks(), _x().float(), _bias().float()
    blocks = blocks.float()
    res = AttnRes(D, LAYERS)
    with torch.autocast("cpu", dtype=dtype):
        values = [x] + [blocks[0].attn_branch(x, bias)]
        assert values[1].dtype == dtype
        h = res.mix(1, values, [res.logits(v) for v in values])
        y = res(blocks, x, bias)
        summed = x
        for b in blocks:
            summed = b(summed, bias)
    assert h.dtype == torch.float32 and y.dtype == summed.dtype == torch.float32
    torch.testing.assert_close(h, values[0] + values[1].float(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(y, summed, rtol=1e-5, atol=1e-5)


def _encoder_inputs(rows: int = 2, L: int = 8):
    g = torch.Generator().manual_seed(6)
    tok_feat = torch.stack([torch.randint(v, (rows * L,), generator=g) for v in ATOM_VOCAB], -1)
    tok_kind = torch.full((rows * L,), 2, dtype=torch.long)  # atoms
    tok_kind[::L] = 1  # one global token a row
    spd = torch.randint(N_SPD_CODES, (rows, L, L), generator=g)
    bond = torch.randint(N_BOND_CODES, (rows, L, L), generator=g)
    return tok_feat, tok_kind, spd * N_BOND_CODES + bond, torch.arange(0, rows * L, L)


def test_a_sum_residual_encoder_loads_into_an_attention_residual_one_unchanged():
    cfg = ForwardConfig(d_model=D, n_layers=LAYERS, n_heads=H, zero_init=False)
    torch.manual_seed(0)
    plain = MoleculeEncoder(cfg).double().eval()
    grown = MoleculeEncoder(ForwardConfig(**{**cfg.__dict__, "attn_res": True})).double().eval()
    missing, unexpected = grown.load_state_dict(plain.state_dict(), strict=False)
    assert missing == ["attn_res.query"] and not unexpected
    inp = _encoder_inputs()
    for a, b in zip(plain(*inp), grown(*inp), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-10)
    ent = depth_entropy(grown, lambda: grown(*inp))
    assert len(ent["attn_res"]) == 2 * LAYERS + 1


def test_a_record_older_than_attn_res_compares_equal_to_its_config_today():
    from dataclasses import asdict

    from casmi.forward.model import recorded_model

    rec = asdict(ForwardConfig())
    del rec["attn_res"]
    assert recorded_model(rec) == asdict(ForwardConfig())
    assert recorded_model(rec | {"gone": 1}) != asdict(ForwardConfig())  # a removed field still differs
    assert recorded_model(rec | {"attn_res": True}) != asdict(ForwardConfig())


def test_the_encoder_traces_atoms_and_global_tokens_not_padding():
    cfg = ForwardConfig(d_model=D, n_layers=LAYERS, n_heads=H, zero_init=False, attn_res=True)
    torch.manual_seed(0)
    enc = MoleculeEncoder(cfg).double().eval()
    with torch.no_grad():
        enc.attn_res.query.normal_(generator=torch.Generator().manual_seed(7)).mul_(0.05)
    tok_feat, tok_kind, pair_code, mol_tok = _encoder_inputs()
    full = depth_entropy(enc, lambda: enc(tok_feat, tok_kind, pair_code, mol_tok))["attn_res"]
    padded = tok_kind.clone()
    padded[5:8] = 0  # three padding tokens in the first row
    part = depth_entropy(enc, lambda: enc(tok_feat, padded, pair_code, mol_tok))["attn_res"]
    assert part != full and len(part) == 2 * LAYERS + 1


def test_depth_entropy_stops_the_call_once_every_attn_res_has_run():
    blocks, x, bias = _blocks(), _x(), _bias()
    holder = torch.nn.Module()
    holder.res = AttnRes(D, LAYERS).double()
    after = []

    def run():
        holder.res(blocks, x, bias)
        after.append(1)  # the rest of a loss: never reached
        holder.res(blocks, x, bias)

    ent = depth_entropy(holder, run)["res"]
    assert not after and len(ent) == 2 * LAYERS + 1 and holder.res.trace is None
    assert not holder.res._forward_hooks
