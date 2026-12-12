"""Candidate-local verified parent support on 39503's frozen 128+128 positions."""

from dataclasses import dataclass

import numpy as np

from scripts.discovery import analog_memory_convergence as issue
from scripts.discovery.refit_model_data import require

PREFIX = "6d51f72023c52a78366eaf4b8aa605a85d2e4e64fad4aca25b3b8c8cd5f469da"
PIN = "0d561f93a6c0d5104818da05030dd43fac8e7172048e89b6d840b28ef0be36c7"
ROLES = {"history": slice(0, 845), "prospective": slice(845, 2283)}
NAMES = issue.NAMES


@dataclass(frozen=True, slots=True)
class Support:
    values: np.ndarray
    incidence: np.ndarray
    names: tuple[str, ...] = NAMES
    order: str = issue.source.PIN
    sha256: str = PIN

    def parents(self, role):
        return np.unpackbits(self.incidence[ROLES[role]], axis=2).astype(bool, copy=False)


def load():
    """Columns 0..127 are omitted DB addresses, 128..255 are active H offers."""
    values = np.empty((2283, 256, len(NAMES)), np.float32)
    incidence = np.empty((2283, 256, 16), np.uint8)
    seen = np.zeros(2283, bool)
    for name, pin, previous in (("profile", PREFIX, None), ("remainder", PIN, PREFIX)):
        block = issue.read(name, pin, previous)
        owner = block["owner"]
        require(
            len(np.unique(owner)) == len(owner) and (owner >= 0).all() and not seen[owner].any(),
            "untrusted owner assignment",
        )
        values[owner] = block["values"]
        incidence[owner] = block["incidence"]
        seen[owner] = True
        del block
    require(
        seen.all() and np.array_equal(np.bitwise_count(incidence).sum(2), values[:, :, 0]),
        "unverified parent contacts",
    )
    values.setflags(write=False)
    incidence.setflags(write=False)
    return Support(values, incidence)
