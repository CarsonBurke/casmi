"""Sparse original-slot lookup of signed postorder fragmentation schedules."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from casmi.eval.transfer import checked
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_poly_tree_20261212")
PIN = "dff2e7411be4202db26a42df8f67e8ce243eeeb6f4bbffe2e4b30772342f8849"
ROLES = ("fit", "history", "prospective", "w1", "h1", "np500")
VARIANTS = 4


class Schedule(NamedTuple):
    atom: torch.Tensor
    parent: torch.Tensor
    bond: torch.Tensor
    children: torch.Tensor


class Trees:
    """One word per postorder vertex and tree, shared by all slots of each graph."""

    def __init__(self, position, start, size, words, device):
        # Row zero is a real padding record. Positive sizes have four trees,
        # negative sizes alias one acyclic schedule for every variant.
        self.position = torch.tensor(position, device=device, dtype=torch.int64)
        self.start = torch.tensor(start, device=device, dtype=torch.int32)
        self.size = torch.tensor(size, device=device, dtype=torch.int32)
        self.words = torch.tensor(words, device=device, dtype=torch.int32)
        self.grid = torch.arange(128, device=device, dtype=torch.int32)

    def _rows(self, positions):
        if positions.ndim != 1 or positions.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected flat physical menu positions")
        pos = positions.long().contiguous()
        row = torch.searchsorted(self.position, pos).clamp_max(len(self.position) - 1)
        torch._assert_async((self.position[row] == pos).all(), "position outside projected menu")
        return row

    def lengths(self, positions):
        return self.size[self._rows(positions)].abs()

    def gather(self, positions, length, variant=0):
        """Postorder to original local atom, postorder parent, native bond, child count.

        All fields are contiguous int32 with shape [len(positions),length].
        A root has parent -1 and bond 0. Padding slots are addressed by -1,
        with output (atom=0,parent=-1,bond=0,children=0).
        """
        if not 1 <= length <= 128:
            raise ValueError("invalid atom bucket")
        if isinstance(variant, int):
            if not 0 <= variant < VARIANTS:
                raise ValueError("unknown variant")
        else:
            if variant.shape != positions.shape or variant.dtype != torch.long:
                raise ValueError("expected one long variant per slot")
            torch._assert_async(((variant >= 0) & (variant < VARIANTS)).all(), "unknown variant")
            variant = variant.int().clamp(0, VARIANTS - 1)
        row = self._rows(positions)
        size = self.size[row]
        offset = self.start[row] + size.clamp_min(0) * variant
        width = size.abs()
        torch._assert_async((width <= length).all(), "atom bucket overflow")
        j = self.grid[:length]
        word = self.words[torch.where(j < width[:, None], offset[:, None] + j, 0)]
        return Schedule(word & 127, ((word >> 7) & 255) - 1, (word >> 15) & 31, word >> 20)


def load(role, device="cuda"):
    if role not in ROLES:
        raise ValueError("unsupported tree role")
    doc = read_receipt(ROOT / "receipt.json", PIN)
    require(
        doc["schema"] == 1
        and doc["variants"] == VARIANTS
        and not doc["allow_promotion"]
        and not doc["allow_evaluation"],
        "foreign tree policy",
    )
    meta = doc["roles"][role]
    with np.load(checked(ROOT / f"{role}.npz", meta["pin"]), allow_pickle=False) as z:
        return Trees(**dict(z), device=device)
