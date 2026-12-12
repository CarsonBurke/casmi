"""Fused fragment attention without a materialized fragment × head × atom score tensor."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention


def fragment_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                       base: torch.Tensor, member: torch.Tensor) -> torch.Tensor:
    """Pool chunk-shared atoms into fragments.

    Inputs: query (C,F,P,K), key (C,L,P,K), value (C,L,P,V), base (C,L,P),
    member (C,F,L). Empty fragments return zero. The extra dot-product coordinate
    implements the existing additive score without differentiable captured buffers.
    FlexAttention tiles the score and softmax in GPU SRAM, including backward;
    neither atom values nor full head-wise scores are copied per fragment.
    Call through torch.compile (the forward trainer already compiles the model).
    """
    kdim = query.shape[-1]
    padded = 1 << kdim.bit_length()
    q = F.pad(torch.cat([query, torch.full_like(query[..., :1], math.sqrt(kdim))], -1),
              (0, padded - kdim - 1)).permute(0, 2, 1, 3).contiguous()
    k = F.pad(torch.cat([key, base.to(key.dtype)[..., None]], -1),
              (0, padded - kdim - 1)).permute(0, 2, 1, 3).contiguous()
    v = value.permute(0, 2, 1, 3).contiguous()

    def score_mod(score, batch, head, fragment, atom):
        return torch.where(member[batch, fragment, atom], score, -torch.inf)

    out = flex_attention(q, k, v, score_mod=score_mod, scale=1 / math.sqrt(kdim),
                         kernel_options={"FORCE_USE_FLEX_ATTENTION": True})
    # FlexAttention defines an entirely masked row as zero. Explicitly keep this
    # contract for padding, including its gradient, across supported backends.
    return out.permute(0, 2, 1, 3).reshape(*query.shape[:2], -1) * member.any(-1)[..., None]
