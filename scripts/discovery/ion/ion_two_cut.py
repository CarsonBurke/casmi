"""Compact physical K2 incidence, aligned to an existing signed K1 release.

Each row of .ring uses the K1 format. Within one drawing .group labels
consecutive series classes in prefix order. Row zero of a class is a bond
with an empty prefix. Its v is the reference origin. The other prefixes
include v of that first bond and u of the current bond.

.hits is grouped by candidate then physical pair, with two ring products
adjacent. Eight unsigned bytes encode one mark:

  [0] peak
  [1] (h+6) + 16*carrier + 32*mode  (carrier 0 proton, 1 declared)
  [2:4] local row i, j. Use K1 cut_off for modes 0,1 or ring_off for 2,3
  [4:8] direct and complementary signed int16 little-endian 1e-5 Da errors

For whole inventory P, directional neutral-side inventories and the retained
endpoints are

  0  K1[i] - K1[j]          i.u j.v  nested bridge losses
  1  P - K1[i] - K1[j]      i.v j.v  disjoint bridge losses
  2  ring[i] - ring[j]      i.u j.v  ring segment
  3  P - ring[i] + ring[j]  i.v j.u  complementary ring segment

Use signed arithmetic after subtracting 128 from charge. The atom sets on
the far side of two bridge losses are disconnected. Do not treat their
union as another ionic product. .exposure[draw,0:2] counts ALL distinct
directional K2 fragments, by consecutive bridge and ring types.
"""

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
