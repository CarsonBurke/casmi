"""Physical bridge inputs for a ranked menu. All indices zero based.

index[N,K] maps slots into sid[U], with sid[0] = -1 and index = 0 for pad.
values[N,96,16] retains all measured tuples including assignment-free peaks.
cut_off[U+1] addresses cuts[C,24] and mask[C,2]. For each undirected bridge:
  0:2 local u and v roots on the 48-site axis
  2:4 uncontracted u and v atom ids, 4 bond order
  5:8 number of raw atoms, charge+128, aromatic count on u-side
  8:24 u-side casmi.chem.ELEMENTS inventory, including attached H
  mask[c] is the u-side bit set in raw atom order, low word first.
whole[U,24] same fields 5:24 on the parent. whole[:,0]=1 flags disconnected
drawings, for which spectator placement is ambiguous. No bridges emitted.
Use signed arithmetic for the complement and add back 128 to its charge code.
hit_off[N*K+1] addresses hits[E,8] in flattened query-major order:
  0 measured peak id in values, 1 cut id local to the candidate
  2 product direction (0 retains u, 1 retains v)
  3 h+4 + 8*carrier (0 protonation/deprotonation, 1 declared adduct)
  4:8 two little-endian int16 residuals (direct, complement) in 1e-5 Da.
An out-of-range residual saturates but is recoverable from the retained
inventory and observations. No ranking or per-position support cap.
"""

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
    """Unsanctioned for evaluation. Run on a small in-memory menu of physical ids.

    Provide names as a Polars string series of exact raw spellings, ordered by
    sorted unique non-padding sid, for anything outside the catalogue prefix.
    Supply columns for overlays using their own physical ids. Every input graph
    must be on the same 1..128-atom native axis as its exact cached spelling.
    """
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
    """Load the released role-local bridge projection."""
    from scripts.discovery import ion_bridge_issue

    return ion_bridge_issue.load(role)
