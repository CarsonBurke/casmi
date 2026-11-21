"""Bench loader for cross-fitted gate scores written by `casmi.gate.run`.

    python -m casmi.bench /abs/data/bench/v3 casmi.gate.scorer:load --checkpoint /abs/.../scores_full.npy \
        --batch --roster all --out /abs/report
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from casmi.bench import Bench


def load(path: Path, bench: Bench) -> Callable[[Bench, str], np.ndarray]:
    scores = np.load(path)
    if scores.shape != bench.rows["key"].shape:
        raise ValueError("gate scores do not match this bench's packed rows")

    def score(_: Bench, roster: str) -> np.ndarray:
        if roster != "all":
            raise ValueError("gate scores place writes among the release's own ordered rows: read with --roster all")
        return scores

    return score
