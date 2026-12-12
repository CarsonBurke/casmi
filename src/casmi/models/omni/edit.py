from __future__ import annotations

import torch
from torch import nn

from casmi.models.omni.contracts import Edits, QueryOut, StructureOut


class EditHead(nn.Module):
    def __init__(self, d_row: int, d_q: int, d: int):
        super().__init__()
        self.d_row, self.d_q, self.d = d_row, d_q, d
        self.output_layers: tuple[nn.Linear, ...] = ()

    def forward(self, s: StructureOut, q: QueryOut | None, batch: dict[str, torch.Tensor], g: Edits) -> torch.Tensor:
        raise NotImplementedError("G is not built in build 1 (H1 failed)")
