"""Globally learned and acquisition-conditioned spectral response curves."""

import sys
from pathlib import Path

import torch

from casmi.inverse import capacity
from scripts.discovery import adaptive_fit, catalogue_fit, refit_spectra_features
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery import retrieval_amplitude as amplitude
from scripts.discovery.refit_model_data import require

ARMS = ("global", "physical", "conditional")
ROOT = Path("data/tmp/discovery_retrieval_response_20261212")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.retrieval_response"
CHANNELS = tuple(int(i) for i in refit_spectra_features.BASE)
KNOTS = 9


def contract():
    parent = amplitude.contract()
    code = dict(parent["code"])
    code[amplitude.__name__] = parent["trainer"]
    code[refit_spectra_features.__name__] = data.digest(refit_spectra_features.__file__)
    return dict(parent, code=code, arms=list(ARMS), trainer=data.digest(DRIVER), knots=KNOTS)


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def upload(original, device):
    return amplitude.upload(original, device)


def response(table, channel, weights):
    """Interpolate the two correction curves per ion. Return two iso-power channels."""
    values = weights.float()
    power = values.square().sum(1, keepdim=True)
    total = values.sum(1, keepdim=True)
    safe = power.masked_fill(power == 0, 1)
    coeff = table[0].unsqueeze(1)
    if len(table) == 2:
        depth = (total.square() / safe).clamp(8, 512).log2().sub(6).div(3)
        coeff = coeff + table[1, :, None] * depth[None, :, :, None]
    xy = (values.clamp_min(2**-16).log2() * 0.5 + 8).clamp_max(8)
    k = xy.long().clamp_max(7)
    index = k if table.size(2) == 1 else k + KNOTS * channel
    # Bound backward scatter contention to a single owner's 640 contributions.
    fields = coeff.flatten(2).expand(-1, len(values), -1)
    pos = index[None].expand(2, -1, -1)
    y = torch.lerp(fields.gather(2, pos), fields.gather(2, pos + 1), (xy - k)[None])
    basis = torch.stack((values, values.sqrt()))
    signal = basis * (4 * y.tanh()).exp()
    norm = signal.square().sum(2, keepdim=True)
    scale = (safe / norm.masked_fill(norm == 0, 1)).sqrt()
    return (signal * scale).to(weights.dtype)


class Response(amplitude.Duplex):
    def __init__(self, treatment, **kwargs):
        super().__init__(**kwargs)
        terms = 2 if treatment == "conditional" else 1
        bins = 1 if treatment == "global" else len(CHANNELS) - 1
        self.knots = torch.nn.Parameter(torch.zeros((terms, 2, bins, KNOTS)))
        self.register_buffer("edges", torch.tensor(CHANNELS[1:-1]))

    def project(self, indices, weights, *, kernel="dense"):
        require(kernel == "dense", "dense response projection required")
        width = self.mass.shape[0]
        channel = torch.bucketize(indices, self.edges, right=True) if self.knots.size(2) > 1 else None
        values = response(self.knots, channel, weights)
        rows = values.new_zeros((2, len(weights), width + 16))
        rows.scatter_(2, indices[None].expand(2, -1, -1), values)
        maps = self.mass.unflatten(1, (2, -1)).transpose(0, 1)
        signals = torch.bmm(rows[:, :, :width], maps)
        return signals.transpose(0, 1).flatten(1)


def make(arm):
    require(arm in ARMS, "wrong response treatment")
    return capacity._expand(Response(arm, spectral=capacity.SPECTRAL), capacity.STRUCTURE)


class Update(adaptive_fit.Update):
    def __init__(self, arm, table, extra):
        # Preserve the original random stream, replacing only the constructor.
        torch.manual_seed(37883)
        self.net = make(arm).cuda()
        self.net.prior.copy_(table.prior)
        self.replay = self.obs = None
        self.table = table
        self.rate = torch.zeros((), device="cuda")
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=self.rate, weight_decay=0.025, fused=True, capturable=True
        )
        self.ids = torch.empty_like(table.rows[0, 0])
        self.live = torch.empty_like(table.live[0])
        self.addr = torch.empty_like(table.neg[0, 0])
        self.denom = len(table.owners.packed) / len(table.live)
        self.totals = torch.zeros(5, device="cuda")


if __name__ == "__main__":
    catalogue_fit.main(sys.modules[__name__])
