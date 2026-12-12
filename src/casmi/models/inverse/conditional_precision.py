"""Calibrate evidence for a molecular formula separately from its structural details.

The raw measurement pass returns four channels per offered structure in virtual
carrier order. Restore those channels to physical (owner, drawing) slots before
calling Reader.powers or posterior. No prior, answer or inventory identifier
is an input to the precision heads.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import ion_hazard, path_marginal, scan_marks

ARMS = ("shared", "separate", "stability")


class Layout(NamedTuple):
    valid: Tensor
    slot: Tensor
    count: Tensor

    def reduce(self, x: Tensor) -> Tensor:
        index = self.slot.expand_as(x)
        return torch.zeros_like(x).scatter_add(-1, index, torch.where(self.valid, x, 0))

    def gather(self, x: Tensor) -> Tensor:
        return x.gather(-1, self.slot.expand_as(x))

    def partitions(self, x: Tensor) -> Tensor:
        """Stable grouped logsumexp. Inactive group slots contribute zero."""
        active = self.count > 0
        index = self.slot.expand_as(x)
        values = torch.where(self.valid, x, 0)
        maximum = torch.full_like(x, -torch.inf).scatter_reduce(-1, index, values.detach(), "amax")
        total = self.reduce((values - self.gather(maximum)).exp())
        return torch.where(active, maximum + total.clamp_min(1).log(), 0)

    def mean(self, x: Tensor) -> Tensor:
        """Mean across occupied formulas giving each equal weight."""
        valid = self.count > 0
        return torch.where(valid, x, 0).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp_min(1)


def layout(groups: Tensor) -> Layout:
    if groups.ndim != 2 or groups.dtype not in (torch.int32, torch.int64) or groups.shape[1] < 1:
        raise ValueError("expected a nonempty offer axis of signed formula identifiers")
    valid = groups >= 0
    values, order = groups.sort(1)
    split = values[:, 1:] != values[:, :-1]
    dense = F.pad(split.cumsum(1, dtype=torch.long), (1, 0))
    slot = torch.empty_like(order).scatter_(1, order, dense)
    count = torch.zeros_like(groups, dtype=torch.float32).scatter_add_(1, slot, valid.float())
    return Layout(valid, slot, count)


class Powers(NamedTuple):
    # Each row has one power for each non-empty group slot, one shared formula power.
    within: Tensor
    formula: Tensor

    def exchange(self, groups: Layout) -> Powers:
        return Powers(self.formula.expand_as(self.within), groups.mean(self.within))


def posterior(groups: Layout, prior: Tensor, evidence: Tensor, powers: Powers) -> Tensor:
    """Combine two conditional probability changes at their natural levels.

    Shapes are [B,K] except the [B,1] formula power. Within is indexed by
    group slot, not offer. The nominal owner partition is preserved. An
    owner without offers has zero output. Re-mask padding for training.
    """
    within, formula = powers
    if (
        prior.shape != groups.valid.shape
        or prior.shape != evidence.shape
        or prior.shape != within.shape
        or formula.shape != (len(prior), 1)
    ):
        raise ValueError("wrong score or precision axes")
    base = torch.where(groups.valid, prior, 0)
    nominal = base + evidence
    local = base + groups.gather(within) * evidence
    start, full, changed = groups.partitions(torch.stack((base, nominal, local))).unbind(0)
    # Center numerical changes at the nominal power. Both terms vanish
    # exactly at one, including when the input is far from the origin.
    revised = full + (formula - 1) * (full - start)
    selected = (groups.count > 0) | ~groups.valid.any(1, keepdim=True)
    z = torch.stack((full, revised)).masked_fill(~selected, -torch.inf).logsumexp(-1, keepdim=True)
    shift = (revised - changed) + (z[0] - z[1])
    return torch.where(groups.valid, local + groups.gather(shift), 0)


def contrasts(groups: Layout, signals: Tensor) -> tuple[Tensor, Tensor]:
    """Spread of nominal evidence, integrated perturbation and their correlation.

    No use of scored offsets. Group statistics are invariant to candidate
    permutations and to translations of either channel. One vote per
    structure within each formula and one vote per formula across formulas.
    """
    if signals.shape != (2, *groups.valid.shape):
        raise ValueError("need nominal and activity channels")
    size = groups.count.clamp_min(1)
    center = groups.reduce(signals) / size
    local = signals - groups.gather(center)
    other = center - groups.mean(center)

    def products(x):
        a, b = x.unbind(0)
        return torch.stack((a.square(), b.square(), a * b))

    def features(moment):
        a, b, ab = moment.unbind(0)
        # One nat of noise in the correlation denominator makes this
        # smooth at zero variance, including singleton formulas.
        agreement = ab * ((1 + a) * (1 + b)).rsqrt()
        return torch.stack((a.log1p(), b.log1p(), agreement), dim=-1)

    internal = groups.reduce(products(local)) / size
    across = groups.mean(products(other))
    return features(internal), features(across)


class Reader(scan_marks.Reader):
    def __init__(self, arm: str):
        if arm not in ARMS:
            raise ValueError("unknown evidence precision policy")
        super().__init__("quality")
        self.arm = arm
        self.owner = nn.Sequential(nn.Linear(64, 16), nn.SiLU(), nn.Linear(16, 1 if arm == "shared" else 2))
        nn.init.zeros_(self.owner[-1].weight)
        nn.init.zeros_(self.owner[-1].bias)
        if arm == "stability":
            self.local = nn.Linear(3, 1, bias=False)
            self.across = nn.Linear(3, 1, bias=False)
            nn.init.zeros_(self.local.weight)
            nn.init.zeros_(self.across.weight)

    def acquisition(self, peaks: Tensor, context: Tensor) -> Tensor:
        # Exposure features intentionally omit both local scan ordinal
        # and carrier code, the only field that can change across routes.
        mask = (peaks[..., 2:3] > 0).float()
        features = torch.cat((ion_hazard.exposure_features(peaks), context.float()), dim=-1)
        return (features * mask).sum(1) / mask.sum(1).clamp_min(1)

    def forward(self, primary, peaks, environment, second, neighbors, context):
        if context.shape != (*peaks.shape[:2], 48):
            raise ValueError("wrong scan projection")
        shift = self.encode(context.to(peaks.dtype))
        weights = self.reliability(peaks, (neighbors, shift))
        mass, area = self.rates(primary, peaks, environment, second)
        scans = primary[3]
        if self.arm == "stability":
            nominal, change = path_marginal.activity(mass, area, weights, scans).unbind(0)
        else:
            nominal = ion_hazard.conditional(mass, area, weights, scans)
            change = torch.zeros_like(nominal)
        features = self.acquisition(peaks, context)
        # Keep the small calibration heads at FP32 precision.
        with torch.autocast(peaks.device.type, enabled=False):
            raw = self.owner(features)
        left, right = raw.expand(-1, 2).unbind(-1)
        return torch.stack(
            (nominal, change, left[:, None].expand_as(nominal), right[:, None].expand_as(nominal))
        )

    def powers(self, groups: Layout, raw: Tensor) -> Powers:
        if raw.shape != (4, *groups.valid.shape):
            raise ValueError("expected four restored evidence channels")
        # Repeated virtual observations are identical. Select a single
        # occurrence per owner, including for sparse physical orderings.
        first = groups.valid.to(torch.int32).argmax(-1, keepdim=True)
        left, right = raw[2:].gather(-1, first.expand(2, -1, -1)).unbind(0)
        if self.arm == "stability":
            within, between = contrasts(groups, raw[:2])
            left = left + self.local(within).squeeze(-1)
            right = right + self.across(between).squeeze(-1)
        return Powers(2 * left.sigmoid().expand_as(groups.count), 2 * right.sigmoid())

    def score(self, groups: Layout, prior: Tensor, raw: Tensor, powers: Powers) -> Tensor:
        if self.arm == "shared":
            return torch.where(groups.valid, prior + powers.formula * raw[0], 0)
        return posterior(groups, prior, raw[0], powers)
