"""Teach the molecular index vectors to predict retained fine ions during fitting."""

import sys
from pathlib import Path

import numpy as np
import torch

from casmi.inverse import pair_objective
from scripts.discovery import catalogue_fit, retrieval_frame
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery import retrieval_amplitude as amplitude
from scripts.discovery.refit_model_data import require

ARMS = ("free", "tied")
ROOT = Path("data/tmp/discovery_ion_decoder_20261212")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.ion_decoder"
FINE = 49152


def contract():
    parent = amplitude.contract()
    code = dict(parent["code"])
    for module in (amplitude, retrieval_frame, pair_objective):
        code[module.__name__] = data.digest(module.__file__)
    return dict(parent, code=code, arms=list(ARMS), trainer=data.digest(DRIVER))


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def make(arm):
    require(arm in ARMS, "unknown ion decoder")
    return amplitude.make("duplex")


def marginal(ptr, cols, amp, width):
    """Mean of normalized owner distributions, including empty rows as zero."""
    freq = np.zeros(width, np.float64)
    for i in range(0, len(ptr) - 1, 4096):
        offsets = ptr[i : i + 4097]
        sl = slice(offsets[0], offsets[-1])
        use = cols[sl] < width
        values = np.where(use, amp[sl], 0.0).astype(np.float64)
        mass = np.add.reduceat(values, offsets[:-1] - offsets[0])
        values /= np.repeat(np.where(mass > 0, mass, 1.0), np.diff(offsets))
        freq += np.bincount(cols[sl][use], weights=values[use], minlength=width)
    return np.log((freq + 1.0 / width) / (freq.sum() + 1.0)).astype(np.float32)


def upload(original, device):
    require(len(original.owners) == 70902 and original.width == 65536, "changed training role")
    return torch.as_tensor(marginal(original.indptr, original.indices, original.values, FINE), device=device)


def decoder_loss(keys, dictionary, prior, index, amplitude, live):
    """Only gather labelled ions. Do not materialize a dense target."""
    width = len(prior)
    w = amplitude.float().masked_fill(index >= width, 0.0)
    w = w / w.sum(1, keepdim=True).clamp_min(1.0e-12)
    scores = torch.nn.functional.linear(keys * 50, dictionary, prior)
    logp = torch.nn.functional.log_softmax(scores, dim=1, dtype=torch.float32)
    chosen = logp.gather(1, index.clamp_max(width - 1))
    return -((chosen * w).sum(1) * live).sum()


class Update(amplitude.Update):
    def __init__(self, arm, table, extra):
        super().__init__("duplex", table, extra)
        self.prior = extra
        self.totals = torch.zeros(6, device="cuda")
        # Identical initial decoder in both arms, discarded in the independent arm at export.
        bank = self.net.mass[:FINE, 1024:]
        self.free = None
        if arm == "free":
            self.free = torch.nn.Parameter(bank.detach().contiguous())
            self.optimizer.add_param_group({"params": [self.free]})
        else:
            require(arm == "tied", "unknown decoder")

    def __call__(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        table, owners, ids = self.table, self.table.owners, self.ids
        measured = retrieval_frame.Measured(self.net)
        index, weights = owners.observations(ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = pair_objective.objective(
                measured,
                index,
                weights,
                owners.fingerprints(ids),
                owners.groups[ids],
                self.live,
                *table.gather(self.addr[:width]),
                kernel=base.KERNEL,
            )
            dictionary = self.net.mass[:FINE, 1024:] if self.free is None else self.free
            reconstruction = decoder_loss(measured.keys, dictionary, self.prior, index, weights, self.live)
        ((losses[0] + reconstruction) / self.denom).backward()
        self.optimizer.step()
        self.totals[:5].add_(losses.detach())
        self.totals[5].add_(reconstruction.detach())


if __name__ == "__main__":
    catalogue_fit.main(sys.modules[__name__])
