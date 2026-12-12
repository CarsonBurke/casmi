"""Decide how many live Forward blocks to keep instead of checkpointing.

All quantities are shape estimates of *additional saved tensors*, not a
guarantee about allocator workspace, total residency or other processes.
The integer allowance is local to a single joint autograd graph.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GradBudget:
    remaining: int

    def __post_init__(self) -> None:
        if self.remaining < 0:
            raise ValueError("Gradient activation allowance must be nonnegative")

    def _claim(self, per_block: int, count: int) -> int:
        blocks = min(count, self.remaining // per_block)
        self.remaining -= blocks * per_block
        return blocks

    def cascade(
        self,
        layers: int,
        *,
        slots: int,
        width: int,
        heads: int,
        ffn_mult: int,
        mixed: bool,
        flex: bool,
    ) -> int:
        # Slot-wise residuals, local competition, attention QKV, MLP
        # intermediates, statistics and cast weights. The reference SDPA
        # path can also save dense attention, so charge its square here.
        dtype_bytes = 2 if mixed else 4
        activations = 4 * (6 * width + 4 * heads) + dtype_bytes * (20 + 2 * ffn_mult) * width
        dense = 0 if flex else 8 * heads * slots**2
        weights = dtype_bytes * ((8 + 2 * ffn_mult) * width**2 + 512 * width)
        return self._claim(slots * activations + dense + weights, layers)

    def energies(self, count: int, *, pairs: int, width: int, items: int, mixed: bool) -> int:
        # FiLM, linear and normalization inputs, GELU, FP32 output
        # projection, capped logits and the segmented logsumexp.
        dtype_bytes = 2 if mixed else 4
        activations = 8 * dtype_bytes * width + 4 * (width + 4 * items + 4)
        weights = dtype_bytes * (width * width + width * items)
        return self._claim(pairs * activations + weights, count)
