"""DreaMS embedding model (Bushuiev et al.), re-implemented from the upstream source and its TorchScript export.

Upstream: pluskal-lab/DreaMS `dreams/models/{dreams,heads}` (ContrastiveHead over a pre-norm 7-layer, 8-head,
d=1024 transformer). Faithful details, verified against `DreaMS_embedding_model_torchscript.pt`:
  * tokens: precursor (m/z, 1.1) then the 100 strongest peaks in ascending m/z, relative intensity, zero padded;
  * token = [ReLU(Linear(2->44)(m/z / 1000, intensity)), FF_fourier(cos/sin(2 pi m/z b))] with 5997 fixed
    frequencies and a 5-layer ReLU MLP (11994 -> 512 x4 -> 980, ReLU after the last layer too);
  * attention bias sum_d(f_i - f_j) over the fourier token features f (graphormer_mz_diffs, unparametrised);
  * the padding mask fills whole *query rows* of padded tokens with -1e9 (uniform attention there) and never masks
    padded keys: padded tokens take part as keys, so the embedding depends on the fixed 101-token length;
  * no attention biases, ReLU FFN (4x), LayerNorm pre-norm with a final norm; embedding = head(token 0).

Precision: the transformer runs in BF16; the fourier phase, the attention-bias sums and the softmax stay FP32 (the
phases reach ~3e7 rad and the bias differences are O(10-100), both beyond BF16's resolution).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit, prange
from torch import nn

N_PEAKS = 100
PREC_INTENS = 1.1
MAX_MZ = 1000.0
D_MODEL, N_LAYERS, N_HEADS = 1024, 7, 8


class DreaMS(nn.Module):
    def __init__(self, sd: dict[str, torch.Tensor]):
        super().__init__()
        g = lambda k: nn.Parameter(sd[k].float(), requires_grad=False)  # noqa: E731
        self.register_buffer("freq", sd["backbone.fourier_enc.b"].float().reshape(-1))
        self.peak_w, self.peak_b = g("backbone.ff_peak.ff.0.weight"), g("backbone.ff_peak.ff.0.bias")
        self.fourier = nn.ParameterList()
        for i in (0, 3, 6, 9, 12):
            self.fourier.append(g(f"backbone.ff_fourier.ff.{i}.weight"))
            self.fourier.append(g(f"backbone.ff_fourier.ff.{i}.bias"))
        p = "backbone.transformer_encoder"
        self.att = nn.ParameterList([g(f"{p}.atts.{i}.weights") for i in range(N_LAYERS)])
        # no_transformer_bias: neither the attention nor the FFN projections have biases
        self.ff = nn.ParameterList([g(f"{p}.ffs.{i}.{n}.weight") for i in range(N_LAYERS) for n in ("in_proj", "out_proj")])
        self.ln = nn.ParameterList([g(f"{p}.scales.{i}.{w}") for i in range(2 * N_LAYERS + 1) for w in ("weight", "bias")])
        self.head_w, self.head_b = g("head.weight"), g("head.bias")

    def forward(self, spec: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """spec (B, 101, 2) FP32 -> (B, 1024) FP32 embeddings (not normalised)."""
        B, N, _ = spec.shape
        pad = spec[:, :, 0] == 0
        mz = spec[..., :1]
        peak = F.relu(F.linear(spec / spec.new_tensor([MAX_MZ, 1.0]), self.peak_w.float(), self.peak_b.float()))
        phase = (mz * (2 * math.pi)) * self.freq  # the upstream (x * 2pi) @ b with K=1: one FP32 product each
        h = torch.cat([torch.cos(phase), torch.sin(phase)], -1).to(dtype)
        for i in range(5):
            h = F.relu(F.linear(h, self.fourier[2 * i].to(dtype), self.fourier[2 * i + 1].to(dtype)))
        s = h.float().sum(-1)  # (B, N): bias(i, j) = s_i - s_j
        bias = (s[:, None, :, None] - s[:, None, None, :])
        x = torch.cat([peak.to(dtype), h], -1)
        hd = D_MODEL // N_HEADS
        for i in range(N_LAYERS):
            y = F.layer_norm(x, (D_MODEL,), self.ln[4 * i].to(dtype), self.ln[4 * i + 1].to(dtype))
            qkv = F.linear(y, self.att[i][: 3 * D_MODEL].to(dtype)).view(B, N, 3, N_HEADS, hd).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            a = torch.matmul(q, k.transpose(-1, -2)).float() * hd**-0.5 + bias
            a = a.masked_fill(pad[:, None, :, None], -1e9).softmax(-1).to(dtype)
            o = torch.matmul(a, v).transpose(1, 2).reshape(B, N, D_MODEL)
            x = x + F.linear(o, self.att[i][3 * D_MODEL:].to(dtype))
            y = F.layer_norm(x, (D_MODEL,), self.ln[4 * i + 2].to(dtype), self.ln[4 * i + 3].to(dtype))
            w1, w2 = self.ff[2 * i].to(dtype), self.ff[2 * i + 1].to(dtype)
            x = x + F.linear(F.relu(F.linear(y, w1)), w2)
        x0 = F.layer_norm(x[:, 0], (D_MODEL,), self.ln[4 * N_LAYERS].to(dtype), self.ln[4 * N_LAYERS + 1].to(dtype))
        return F.linear(x0, self.head_w.to(dtype), self.head_b.to(dtype)).float()


def cast_weights(model: DreaMS, dtype: torch.dtype) -> DreaMS:
    """Weights stored once in `dtype` (the forward's .to(dtype) is then a no-op); the fourier frequencies stay FP32."""
    for p in model.parameters():
        p.data = p.data.to(dtype)
    return model


@njit(parallel=True, cache=True)
def tokens(mz, intensity, off, prec, rows, out):
    """DreaMS input tokens for store rows: out (len(rows), 101, 2) FP32, zero padded."""
    for r in prange(len(rows)):
        i = rows[r]
        a, b = off[i], off[i + 1]
        m, it = mz[a:b], intensity[a:b]
        n = b - a
        out[r, 0, 0] = prec[i]
        out[r, 0, 1] = PREC_INTENS
        if n == 0:
            continue
        if n > N_PEAKS:
            keep = np.sort(np.argsort(it)[n - N_PEAKS:])
        else:
            keep = np.arange(n)
        top = 0.0
        for j in keep:
            top = max(top, it[j])
        for t, j in enumerate(keep):
            out[r, 1 + t, 0] = m[j]
            out[r, 1 + t, 1] = it[j] / top
