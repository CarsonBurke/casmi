"""Treatments of the standalone inverse. No query roles or labels in the scorer."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from casmi.inverse import isomer, local_model, pair_objective
from scripts.discovery import continuous_spectra, refit_spectra_features
from scripts.discovery.refit_model_data import require

ARMS = ("pair", "local", "smooth", "views", "regular", "combined")
SMOOTH = {"smooth", "combined"}
LOCAL = {"local", "combined"}
PAIRED = {"pair", "combined"}
REGULAR = {"regular", "combined"}


def make(arm):
    require(arm in ("catalogue", *ARMS), "unknown inverse")
    return local_model.LocalModel() if arm in LOCAL else isomer.Isomer("catalogue")


def objective(arm):
    require(arm in ARMS, "unexpected training arm")
    return pair_objective.objective if arm in PAIRED else isomer.objective


def same_scans(spectra, original, pin):
    require(
        len(pin) == 64
        and spectra.sha256 == pin
        and spectra.width == original.width
        and np.array_equal(original.owners, spectra.owners)
        and np.array_equal(original.owner_offsets, spectra.owner_offsets)
        and np.array_equal(original.scan, spectra.scan),
        "alternate encoder changed scan or owner axis",
    )
    return spectra


def receiver(arm, inputs):
    """Replace only observations. Candidate and answer fields may be empty."""
    require(arm in ("catalogue", *ARMS), "unknown receiver")
    if arm not in SMOOTH:
        return inputs
    x = same_scans(continuous_spectra.load_receiver(), inputs.spectra, continuous_spectra.RECEIVER)
    return replace(inputs, spectra=x)


def channel_masks(device):
    """Whole coordinate systems, including nominal copies and isotope evidence."""
    width = refit_spectra_features.WIDTH
    masks = np.ones((6, width + 1), dtype=bool)
    for i, (start, end) in enumerate(
        zip(refit_spectra_features.BASE[:-1], refit_spectra_features.BASE[1:], strict=True)
    ):
        if i in (4, 7):
            masks[3:, start:end] = False
        elif i in (1, 3):
            masks[2::3, start:end] = False
        else:
            masks[1::3, start:end] = False
    return torch.as_tensor(masks, device=device)


def condition(index, weight, masks, choice):
    keep = masks[choice[:, None], index]
    signal = (keep & (weight != 0)).any(1, keepdim=True)
    return weight.masked_fill(~keep & signal, 0)


def augment(index, weight, masks):
    # P(full, no fragment, no loss) = (0.6, 0.2, 0.2).
    # Independently omit precursor/adduct/energy metadata for a quarter.
    r = torch.rand((2, len(index)), device=index.device)
    choice = (r[0] < 0.40).long() + (r[0] < 0.20).long() + 3 * (r[1] < 0.25).long()
    return condition(index, weight, masks, choice)


def view_index(ids, draw, n):
    # Draw per observation, not per batch. The caller supplies the static
    # full/first/second bank in that order. The same molecule is always scored.
    return ids + n * ((draw >= 0.5).long() + (draw >= 0.75).long())
