"""Derive K2 coordinates during the K1 pass over novel physical drawings."""

from __future__ import annotations

import numpy as np

from scripts.discovery import ion_two_cut_graph as graph
from scripts.discovery.ion_two_cut_build import ARGS
from scripts.discovery.ion_two_cut_cache import Prefix
from scripts.discovery.refit_model_data import require


def native(cols, whole, cut_off, *, prefix: Prefix | None = None):
    """Return (ring_off, ring, group, exposure) without a leading dummy.

    One row per physical drawing in the same order in every argument.
    A nonnegative prefix.row indexes adjacent bounds within the original
    cache or staged suffix. Newly corrected graphs require a negative row.
    """
    n = len(whole)
    require(
        whole.shape == (n, 24)
        and whole.dtype == np.uint8
        and cut_off.shape == (n + 1,)
        and cut_off[0] == 0
        and np.all(cut_off[:-1] <= cut_off[1:])
        and cols["atom_off"].shape == cols["bond_off"].shape == cut_off.shape,
        "K2 drawing alignment",
    )
    if prefix is None:
        prefix = Prefix.empty(n)
    require(
        prefix.row.shape == (n,)
        and np.all(prefix.row < len(prefix.prefix) - 1)
        and prefix.low.dtype == prefix.high.dtype == np.uint64,
        "K2 cache address",
    )
    # The signed graph implementation reserves slot zero as a dummy.
    seq = np.arange(n, dtype=np.int32)
    # Match the readonly catalogue signatures even for private corrected
    # buffers. Views keep the original arrays available to the K1 owner.
    columns = [cols[key].view() for key in ARGS]
    for col in columns:
        col.setflags(write=False)
    return graph.block(
        *columns,
        seq,
        seq + 1,
        np.concatenate((np.zeros((1, 24), np.uint8), whole)),
        np.r_[cut_off[:1], cut_off],
        np.r_[np.int32(-1), prefix.row],
        prefix.prefix,
        prefix.low,
        prefix.high,
    )
