from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path("data/tmp/discovery_ion_two_cut_20261212")
TRANSFER = 6


@dataclass(frozen=True, slots=True, eq=False)
class Inventory:
    ring_off: np.ndarray
    ring: np.ndarray
    group: np.ndarray
    exposure: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class Inputs(Inventory):
    off: np.ndarray
    hits: np.ndarray
    role: str = "drawings"
    menu: str = ""
    bridge: str = ""
    sha256: str = ""


def load(role, bridge=None):
    from scripts.discovery import ion_two_cut_issue

    return ion_two_cut_issue.load(role, bridge)
