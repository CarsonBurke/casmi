from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention


def fragment_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                       base: torch.Tensor, member: torch.Tensor) -> torch.Tensor:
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
    return out.permute(0, 2, 1, 3).reshape(*query.shape[:2], -1) * member.any(-1)[..., None]
