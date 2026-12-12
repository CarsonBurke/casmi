from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.discovery import ion_bridge_graph as graphs
from scripts.discovery import ion_bridge_match as match
from scripts.discovery import rel_site_inputs
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_ion_bridge_20261212")


@dataclass(frozen=True, eq=False, slots=True)
class Inputs:
    index: np.ndarray
    values: np.ndarray
    sid: np.ndarray
    whole: np.ndarray
    cut_off: np.ndarray
    cuts: np.ndarray
    mask: np.ndarray
    hit_off: np.ndarray
    hits: np.ndarray
    role: str = "drawings"
    menu: str = ""
    sha256: str = ""


def build(sid, values, *, names=None, columns=None, stats=None):
    sid = np.asarray(sid)
    require(
        sid.ndim == 2 and sid.size and sid.dtype.kind == "i" and sid.min() >= -1 and sid.max() < 2**31,
        "invalid drawing ids",
    )
    unique, index = rel_site_inputs._partition(sid.astype(np.int32, copy=False))
    begin = perf_counter()
    whole = np.zeros((len(unique), 24), np.uint8)
    off = np.zeros(len(unique) + 1, np.int32)
    cuts = [np.zeros((0, 24), np.uint8)]
    masks = [np.zeros((0, 2), np.uint64)]
    first = 1
    for part in graphs.parts(unique[1:], names=names, graph=columns, stats=stats):
        stop = first + len(part.whole)
        whole[first:stop] = part.whole
        off[first + 1 : stop + 1] = off[first] + part.cut_off[1:]
        cuts.append(part.cuts)
        masks.append(part.mask)
        first = stop
    require(first == len(unique), "incomplete graph support")
    inventory = graphs.Inventory(whole, off, np.concatenate(cuts), np.concatenate(masks))
    del cuts, masks
    gathered = perf_counter()
    match.validate(index, values, inventory)
    hit_off, hits = match.block(index, values, inventory)
    if stats is not None:
        stats.update(inventory_s=gathered - begin, match_s=perf_counter() - gathered)
    return Inputs(index, values, unique, whole, off, inventory.cuts, inventory.mask, hit_off, hits)


def load(role):
    from scripts.discovery import ion_bridge_issue

    return ion_bridge_issue.load(role)
