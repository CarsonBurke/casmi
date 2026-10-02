"""Training checkpoints: atomic writes, and a resumable `last.pt` at least every few minutes."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path

import torch


def save_atomic(obj: object, path: Path) -> None:
    """torch.save through a temporary file and a rename, so an interrupted write never leaves a
    truncated checkpoint behind."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Checkpointer:
    """Writes `path` from `state()` when forced (evaluation boundaries) or when `minutes` have passed
    since the last write."""

    def __init__(self, path: Path, state: Callable[[], dict], minutes: float):
        self.path = path
        self.state = state
        self.seconds = 60.0 * minutes
        self.last = time.monotonic()

    def maybe_save(self, force: bool = False) -> None:
        if force or time.monotonic() - self.last >= self.seconds:
            save_atomic(self.state(), self.path)
            self.last = time.monotonic()
