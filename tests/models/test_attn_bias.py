from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from casmi.core.molgraph import N_BOND_CODES, N_SPD_CODES, SPD_MASKED, SPD_SELF
from casmi.models.forward.model import ForwardConfig, MoleculeEncoder
from casmi.models.inverse.model import Fourier
from casmi.nn.transformer import TransformerBlock


def _ref_attention_bias(enc: MoleculeEncoder, pair_code: torch.Tensor, dtype: torch.dtype,
                        bond_extra_weight: torch.Tensor | None = None,
                        bond_extra_code: torch.Tensor | None = None) -> torch.Tensor:
    rows, L, _ = pair_code.shape
    pc = pair_code.long()
    spd, bond = pc // N_BOND_CODES, pc % N_BOND_CODES
    zero = enc.virtual_bias.new_zeros(1, enc.heads)
    table = torch.cat([enc.spd_bias.weight, enc.virtual_bias, zero, enc.bond_bias.weight, zero])
    codes = torch.arange(N_SPD_CODES + N_BOND_CODES, device=pair_code.device)[:, None, None]
    masked = spd == SPD_MASKED
    spd_s = torch.where(masked, SPD_SELF, spd)
    onehot = ((spd_s[:, None] == codes) | (bond[:, None] + N_SPD_CODES == codes)).to(dtype)
    bias = torch.bmm(table.T.to(dtype).expand(rows, -1, -1), onehot.flatten(2)).view(rows, enc.heads, L, L)
    if bond_extra_weight is not None and bond_extra_code is not None:
        extra_b = F.embedding(bond_extra_code.long(), bond_extra_weight, padding_idx=0).to(dtype).permute(0, 3, 1, 2)
        bias = bias + extra_b
    return bias.masked_fill(masked[:, None], -torch.inf)


@pytest.mark.parametrize("with_extra", [False, True])
def test_fused_attention_bias_cpu_fwd_bwd_parity(with_extra: bool) -> None:
    torch.manual_seed(0)
    enc = MoleculeEncoder(ForwardConfig(d_model=64, n_layers=1, n_heads=8))
    R, L = 4, 24
    spd = torch.randint(0, SPD_MASKED + 1, (R, L, L))
    bond = torch.randint(0, N_BOND_CODES, (R, L, L))
    pair_code = (spd * N_BOND_CODES + bond).to(torch.uint8)
    extra_code = torch.randint(0, 5, (R, L, L), dtype=torch.uint8) if with_extra else None
    be_w1 = torch.randn(5, 8, requires_grad=True)
    with torch.no_grad():
        be_w1[0].zero_()
    be_w2 = be_w1.detach().clone().requires_grad_(True)
    grad_out = torch.randn(R, 8, L, L)

    ref = _ref_attention_bias(enc, pair_code, torch.float32, be_w1 if with_extra else None, extra_code)
    ref.masked_fill(spd[:, None] == SPD_MASKED, 0.0).backward(grad_out)
    g_spd_ref = enc.spd_bias.weight.grad.clone()
    g_virt_ref = enc.virtual_bias.grad.clone()
    g_bond_ref = enc.bond_bias.weight.grad.clone()
    g_extra_ref = be_w1.grad.clone() if with_extra else None

    enc.zero_grad()
    got = enc.attention_bias(pair_code, torch.float32, be_w2 if with_extra else None, extra_code)
    grad_dirty = grad_out.clone()
    grad_dirty.masked_fill_(spd[:, None] == SPD_MASKED, float("nan"))
    got.backward(grad_dirty)

    assert torch.equal(torch.isinf(ref), torch.isinf(got))
    fin = torch.isfinite(ref)
    assert torch.allclose(got[fin], ref[fin], atol=1e-5, rtol=1e-5)
    assert torch.allclose(enc.spd_bias.weight.grad, g_spd_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(enc.virtual_bias.grad, g_virt_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(enc.bond_bias.weight.grad, g_bond_ref, atol=1e-4, rtol=1e-4)
    if with_extra:
        assert (be_w2.grad[0] == 0).all()
        assert torch.allclose(be_w2.grad, g_extra_ref, atol=1e-4, rtol=1e-4)


def test_fourier_division_free_parity() -> None:
    f = Fourier(64)
    x = torch.tensor([-2.0, -0.12345, 0.0, 1.00335, 150.1234, 999.9876, 1999.5], dtype=torch.float32)
    got = f(x)
    ang = torch.remainder(x.double()[..., None] * f.freq.double(), 2 * math.pi).float()
    ref = torch.cat([ang.sin(), ang.cos()], -1)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_transformer_return_v_matches_value_embed() -> None:
    torch.manual_seed(0)
    blk = TransformerBlock(64, 8, 4, dropout=0.0, attn_dropout=0.0)
    blk.eval()
    x = torch.randn(2, 16, 64)
    mask = torch.ones(2, 1, 16, 16, dtype=torch.bool)
    v_ref = blk.value_embed(x)
    y_ref = blk(x, mask)
    y_got, v_got = blk(x, mask, return_v=True)
    assert torch.allclose(y_got, y_ref, atol=1e-6)
    assert torch.allclose(v_got, v_ref, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("with_extra", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_attention_bias_cuda_fwd_bwd_and_compile(with_extra: bool, dtype: torch.dtype) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(1)
    enc = MoleculeEncoder(ForwardConfig(d_model=64, n_layers=1, n_heads=8)).to(dev)
    R, L = 8, 136
    spd = torch.randint(0, SPD_MASKED + 1, (R, L, L), device=dev)
    bond = torch.randint(0, N_BOND_CODES, (R, L, L), device=dev)
    pair_code = (spd * N_BOND_CODES + bond).to(torch.uint8)
    extra_code = torch.randint(0, 5, (R, L, L), dtype=torch.uint8, device=dev) if with_extra else None
    be_w1 = torch.randn(5, 8, device=dev, requires_grad=True)
    with torch.no_grad():
        be_w1[0].zero_()
    be_w2 = be_w1.detach().clone().requires_grad_(True)
    grad_out = torch.randn(R, 8, L, L, device=dev, dtype=dtype)

    ref = _ref_attention_bias(enc, pair_code, dtype, be_w1 if with_extra else None, extra_code)
    ref_fp32 = _ref_attention_bias(enc, pair_code, torch.float32, be_w1 if with_extra else None, extra_code)
    ref_fp32.masked_fill(spd[:, None] == SPD_MASKED, 0.0).backward(grad_out.float())
    g_spd_ref = enc.spd_bias.weight.grad.clone()
    g_virt_ref = enc.virtual_bias.grad.clone()
    g_bond_ref = enc.bond_bias.weight.grad.clone()
    g_extra_ref = be_w1.grad.clone() if with_extra else None

    enc.zero_grad()
    fn = torch.compile(
        lambda pc, ew, ec: enc.attention_bias(pc, dtype, ew, ec),
        fullgraph=True,
    )
    got = fn(pair_code, be_w2 if with_extra else None, extra_code)
    grad_dirty = grad_out.clone()
    grad_dirty.masked_fill_(spd[:, None] == SPD_MASKED, float("nan"))
    got.backward(grad_dirty)

    fwd_tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    bwd_tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
    assert torch.equal(torch.isinf(ref), torch.isinf(got))
    fin = torch.isfinite(ref)
    assert torch.allclose(got[fin].float(), ref[fin].float(), atol=fwd_tol, rtol=fwd_tol)
    assert torch.allclose(enc.spd_bias.weight.grad.float(), g_spd_ref.float(), atol=bwd_tol, rtol=bwd_tol)
    assert torch.allclose(enc.virtual_bias.grad.float(), g_virt_ref.float(), atol=bwd_tol, rtol=bwd_tol)
    assert torch.allclose(enc.bond_bias.weight.grad.float(), g_bond_ref.float(), atol=bwd_tol, rtol=bwd_tol)
    if with_extra:
        assert (be_w2.grad[0] == 0).all()
        assert torch.allclose(be_w2.grad.float(), g_extra_ref.float(), atol=bwd_tol, rtol=bwd_tol)
