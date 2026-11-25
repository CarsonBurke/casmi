"""Project native fragment-to-atom marginals onto guarded donor site masks."""

from __future__ import annotations

from typing import NamedTuple

import torch


class SiteFractions(NamedTuple):
    core: torch.Tensor
    modified: torch.Tensor


def marginal_site_fractions(
    membership: torch.Tensor, core: torch.Tensor, modified: torch.Tensor, pair_valid: torch.Tensor
) -> SiteFractions:
    """Expected core and modified atom counts divided by expected fragment size.

    `membership` has axes [bag, candidate, peak, token], with token zero reserved
    for the global node. The two int64 words per [bag, candidate, donor] contain
    native heavy atom bits. The result has axes [bag, candidate, peak, donor].
    A null peak or an inadmissible pair contributes zero.

    These ratios use atom marginals. The probability of an entire fragment
    staying inside the core or touching any modification requires joint masks.
    """
    if (membership.ndim != 4 or not membership.is_floating_point() or not membership.shape[-1]
            or core.shape != modified.shape or core.shape != (*pair_valid.shape, 2)
            or pair_valid.ndim != 3 or pair_valid.shape[:2] != membership.shape[:2]
            or core.dtype != torch.int64 or modified.dtype != torch.int64 or pair_valid.dtype != torch.bool):
        raise ValueError("fragment marginals, signed site words and validity must share their native batch axes")

    p = membership[..., 1:129]
    p = torch.where(torch.isfinite(p), p, 0.0)
    atom = torch.arange(p.shape[-1], device=p.device, dtype=torch.int64)
    word, bit = atom // 64, atom % 64
    core_mask = ((core[..., word] >> bit) & 1).bool() & pair_valid[..., None]
    modified_mask = ((modified[..., word] >> bit) & 1).bool() & pair_valid[..., None]
    channels = torch.cat((core_mask, modified_mask), dim=-2).to(p.dtype)
    # One contraction over atoms, without a [bag, candidate, peak, donor, atom] allocation.
    counts = (p @ channels.transpose(-2, -1)).float()
    expected_size = p.sum(dim=-1, keepdim=True, dtype=torch.float32)
    fractions = counts / torch.where(expected_size > 0, expected_size, 1.0)
    width = pair_valid.shape[-1]
    return SiteFractions(fractions[..., :width], fractions[..., width:])
