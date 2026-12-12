"""A shared spectrum encoder for nested observations of one acquisition series."""

import torch
from torch import nn
from torch.nn import functional as F

from casmi.inverse import atom_ion as core


def visible(context):
    root = context[..., 0]
    return root >= root.amax(1, keepdim=True) * 0.1


def masks(scan, keep):
    """Inactive queries attend to visible points, but can never serve as keys."""
    same = scan[:, :, None] == scan[:, None, :]
    pooled = keep[:, None, None, :]
    local = (same | ~keep[:, :, None])[:, None] & pooled
    return local, pooled


def attend(block, x, mask):
    q, k, v = block.project(x).view(*x.shape[:2], 3, -1, 64).permute(2, 0, 3, 1, 4).unbind(0)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return block.ff(x + block.mix(y.transpose(1, 2).flatten(2)))


def encode(net, observation, features, scan, keep, pooled_only=False):
    """Unshared features are computed separately for every reveal level."""
    p = observation
    fragments = core.fine(p.mz, 500, 1200, 32768)
    losses = (32768 + core.fine(p.loss, 250, 600, 16384)).masked_fill(p.loss <= 0.55, 49152)
    phase = torch.stack((p.mz, p.loss), -1)[..., None] * net.frequency
    shape = torch.cat((phase.sin(), phase.cos()), -1).flatten(2)
    inputs = torch.cat((net.ion(fragments), net.ion(losses), shape, net.adduct(p.adduct), p.context), -1)
    x = net.start_ion(inputs) + net.acquisition(features)
    local, pooled = masks(scan, keep)
    for i, block in enumerate(net.spectral):
        if isinstance(block, core.ScanBlock):
            x = attend(block, x, pooled if i % 2 or pooled_only else local)
        else:
            x = block(x)
    vector = net.read_scan((x * keep[..., None]).sum(1) / keep.sum(1, keepdim=True))
    influence = net.activity(x).float().masked_fill(~keep[..., None], -torch.inf).softmax(1)
    return core.Spectra(F.normalize(vector.float()), net.probes(x).unflatten(-1, (net.heads, 32)), influence)


class Network(core.AtomIon):
    def __init__(self, features, **kwargs):
        super().__init__(**kwargs)
        self.acquisition = nn.Sequential(nn.Linear(features, self.d), nn.SiLU(), nn.Linear(self.d, self.d))
