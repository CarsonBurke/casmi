import pytest
import torch
from torch.nn.attention.flex_attention import flex_attention

from casmi.isoformer.model import _compiled_flex_atom_masked


@torch.compile(dynamic=True)
def legacy_flex_atom_masked(q, k, v, valid, membership, peak_has, in_bias, loss_bias):
    ai = in_bias.float()
    al = loss_bias.float()

    def score_mod(score, b, h, q_idx, kv_idx):
        ok = valid[b, kv_idx] | (kv_idx == 0)
        p_in = membership[b, q_idx, kv_idx].to(score.dtype)
        explained = peak_has[b, q_idx] & (kv_idx > 0)
        bias = ai[h].to(score.dtype) * p_in + al[h].to(score.dtype) * (1.0 - p_in)
        return torch.where(ok, score + torch.where(explained, bias, 0.0), float("-inf"))

    return flex_attention(q, k, v, score_mod=score_mod, return_lse=True)


@pytest.mark.gpu
@pytest.mark.slow(reason="compiles the two FlexAttention forward and backward implementations")
def test_sharded_flex_score_modifier_keeps_head_and_attention_gradients():
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires FlexAttention")
    dev = torch.device("cuda")
    generator = torch.Generator(device=dev).manual_seed(37)
    n, heads, peaks, atoms, d_head = 24, 6, 67, 48, 32

    def attention_input(positions):
        x = torch.randn((n, positions, heads, d_head), device=dev, generator=generator)
        return x.transpose(1, 2).bfloat16().requires_grad_()

    q, k, v = attention_input(peaks), attention_input(atoms), attention_input(atoms)
    peak_has = torch.rand((n, peaks), device=dev, generator=generator) > 0.4
    valid = torch.rand((n, atoms), device=dev, generator=generator) > 0.25
    valid[:, 0] = False
    valid[0] = False
    membership = torch.rand((n, peaks, atoms), device=dev, generator=generator).half()
    ai, al = tuple(torch.randn(heads, device=dev, generator=generator).requires_grad_() for _ in range(2))
    upstream = torch.randn(q.shape, device=dev, generator=generator).bfloat16() / q.numel() ** 0.5
    upstream_lse = torch.randn(q.shape[:-1], device=dev, generator=generator) / (n * heads * peaks) ** 0.5
    inputs = (q, k, v, valid, membership, peak_has, ai, al)

    def run(fn):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, lse = fn(*inputs)
        grads = torch.autograd.grad((out, lse), (q, k, v, ai, al), (upstream, upstream_lse))
        return out, lse, grads

    want_out, want_lse, want_grad = run(legacy_flex_atom_masked)
    got_out, got_lse, got_grad = run(_compiled_flex_atom_masked)
    torch.testing.assert_close(got_out, want_out, rtol=0, atol=0)
    torch.testing.assert_close(got_lse, want_lse, rtol=0, atol=0)
    for actual, expected in zip(got_grad[:3], want_grad[:3], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # The old head reduction accumulated unordered atomic additions.
    for actual, expected in zip(got_grad[3:], want_grad[3:], strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=1e-5)
