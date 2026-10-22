"""Lossless byte representation of the fragment matcher's 128-bit atom masks."""
from __future__ import annotations

import numpy as np
import torch

from casmi.molgraph import MAX_ATOMS

ATOM_MASK_BYTES = MAX_ATOMS // 8


def pack_atom_masks(mask: np.ndarray) -> np.ndarray:
    """Expose the existing two uint64 words as little-endian bytes without expanding bits."""
    assert np.little_endian and mask.dtype == np.uint64 and mask.shape[-1] == 2
    return np.ascontiguousarray(mask).view(np.uint8).reshape(*mask.shape[:-1], ATOM_MASK_BYTES)


def unpack_atom_masks(mask: torch.Tensor) -> torch.Tensor:
    """Decode byte bits in atom order; uint8 intermediates avoid expanded int64 tensors."""
    assert mask.dtype == torch.uint8
    bit = torch.arange(8, dtype=torch.uint8, device=mask.device)
    return ((mask[..., None] >> bit) & 1).bool().flatten(-2)
