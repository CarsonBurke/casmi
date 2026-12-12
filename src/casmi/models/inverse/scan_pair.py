from __future__ import annotations

import torch
from torch import Tensor, nn

from casmi.inverse import isomer, refit

ARMS = ("paired", "diagonal")
WIDTH = 2048


class ScanPair(isomer.Isomer):
    def __init__(
        self,
        arm: str,
        *,
        ion_width: int = WIDTH,
        rank: int = 24,
        width: int = refit.WIDTH,
        hidden: int = refit.HIDDEN,
        channels: tuple[int, ...] = isomer.CHANNELS,
    ):
        if arm not in ARMS or rank < 1 or ion_width < 1:
            raise ValueError("unknown scan arm or invalid projection shape")
        super().__init__("catalogue", width=width, hidden=hidden, channels=channels)
        self.scan_arm = arm
        self.pair = nn.Linear(ion_width, 2 * rank, bias=False)
        self.mix = nn.Sequential(nn.LayerNorm(rank**2, eps=1e-8), nn.Linear(rank**2, hidden, bias=False))
        self.gain = nn.Parameter(torch.tensor(0.025))

    def moment(self, rows: Tensor, auxiliary: Tensor) -> Tensor:
        left, right = self.pair(rows).chunk(2, dim=-1)
        products = (left.unsqueeze(2) * right.unsqueeze(1)).flatten(1)
        if self.scan_arm == "paired":
            sums = torch.segment_reduce(products.float(), "sum", offsets=auxiliary, unsafe=True)[:-1]
            return sums / (auxiliary[1:-1] - auxiliary[:-2])[:, None]
        a, b = self.pair.weight.chunk(2, dim=0)
        diagonal = (a.T.unsqueeze(2) * b.T.unsqueeze(1)).flatten(1)
        return products.float() + (auxiliary @ diagonal).float()

    def project(self, indices, weights, *, kernel="dense"):
        index, rows, aux = indices
        signal = super().project(index, weights, kernel=kernel)
        context = self.mix(self.moment(rows, aux))
        return signal + self.gain.to(context.dtype) * context

    def spectrum(self, indices, weights, *scan, kernel="dense"):
        if scan:
            indices = (indices, *scan)
        if not isinstance(indices, tuple) or len(indices) != 3:
            raise ValueError("scan projection requires scan values and offsets or variances")
        return super().spectrum(indices, weights, kernel=kernel)
