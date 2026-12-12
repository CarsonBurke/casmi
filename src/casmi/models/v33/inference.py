"""Retry policy for ordered Forward and whole-slate inference."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch


def _clear_cuda_cache_safe() -> None:
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


@dataclass
class BisectOnOOM:
    """Score contiguous ranges in order, retrying only CUDA allocation failures.

    Each call must either publish its entire slice or raise before publishing.
    The retry runs outside the exception handler to release the failed batch.
    """

    score: Callable[[int, int], None]
    strict: bool
    on_failure: Callable[[int], None] | None = None
    bisections: int = field(default=0, init=False)
    failures: int = field(default=0, init=False)

    def __call__(self, lo: int, hi: int) -> None:
        try:
            self.score(lo, hi)
            return
        except torch.cuda.OutOfMemoryError:
            if hi - lo <= 1:
                if self.strict:
                    raise
                if self.on_failure is not None:
                    self.on_failure(lo)
                self.failures += 1
                return

        _clear_cuda_cache_safe()
        self.bisections += 1
        mid = (lo + hi) // 2
        self(lo, mid)
        self(mid, hi)

    def stats(self) -> dict[str, int]:
        # Kept in receipts for compatibility. Neither scorer changes precision.
        return {"n_fp32_fallbacks": 0, "n_oom_bisections": self.bisections, "n_failed": self.failures}
