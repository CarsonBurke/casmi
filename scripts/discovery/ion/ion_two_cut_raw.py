"""Two-boundary incidence on arbitrary signed physical catalogue offers.

Consume the K1 public graph and peak axes. Set cached=False on deployment:
the full calculation then uses the portable graph tiles and no MolStore or
training evidence. To reuse the same graphs on multiple or alternative
peak axes call inventory once, then assign for each resolved axis.
"""

from __future__ import annotations

import numpy as np

from scripts.discovery import ion_bridge_match, observed_bridge
from scripts.discovery import ion_two_cut as k2
from scripts.discovery import ion_two_cut_build as codec
from scripts.discovery import ion_two_cut_match as match
from scripts.discovery.observed_sites import require

ROOT = codec.ROOT
PIN = codec.PIN


def inventory(single, *, cached=True, root=ROOT, pin=PIN, stats=None):
    """K1 native physical ids, whole and cut_off → K2 sufficient coordinates."""
    sid = single.sid
    n = len(sid)
    require(
        getattr(single, "role", "") != "historical"
        and n > 0
        and sid.ndim == 1
        and sid.dtype.kind == "i"
        and sid[0] == -1
        and (sid[1:] > sid[:-1]).all()
        and sid[-1] < codec.observed_sites.PHYSICAL,
        "expected a sorted, padded physical catalogue axis",
    )
    require(
        single.whole.shape == (n, 24)
        and single.whole.dtype == np.uint8
        and not single.whole[0].any()
        and np.all(single.whole[1:, 5] > 0)
        and single.cut_off.shape == (n + 1,)
        and single.cut_off.dtype == np.int32
        and single.cut_off[0] == single.cut_off[1] == 0
        and np.all(single.cut_off[1:] >= single.cut_off[:-1]),
        "inconsistent K1 drawing table",
    )
    if n == 1:
        blocks = []
    elif cached:
        from scripts.discovery import ion_two_cut_catalogue

        require(pin == PIN and root == ROOT, "local cache is bound to the frozen graph release")
        blocks = ion_two_cut_catalogue.gather(single, {} if stats is None else stats)
    else:
        prefix = codec.cache.Prefix.empty(n)
        blocks = list(codec.parts(single, prefix, root=root, pin=pin))
    inv = codec.assemble(n, blocks)
    if stats is not None:
        stats.update(
            ring_rows=len(inv.ring),
            directed=inv.exposure.sum(0).tolist(),
            native_cached=cached,
        )
    return inv


def _validate(single, inv):
    ion_bridge_match.validate(single.index, single.values, single)
    n = len(single.whole)
    sizes = np.diff(inv.ring_off)
    require(
        single.mask.dtype == np.uint64
        and single.mask.shape == (len(single.cuts), 2)
        and inv.ring_off.dtype == np.int32
        and inv.ring_off.shape == (n + 1,)
        and inv.ring_off[0] == inv.ring_off[1] == 0
        and inv.ring_off[-1] == len(inv.ring)
        and sizes.min() >= 0
        and sizes.max() <= 256
        and inv.ring.shape == (len(inv.ring), 24)
        and inv.ring.dtype == np.uint8
        and inv.group.shape == (len(inv.ring),)
        and inv.group.dtype == np.uint8
        and inv.exposure.shape == (n, 2)
        and inv.exposure.dtype == np.int32
        and inv.exposure.min() >= 0
        and not inv.exposure[0].any(),
        "inconsistent K2 drawing table",
    )


def assign(single, inventory, table=None):
    """Assign measurements on the provided physical graph axis, preserving all positions."""
    _validate(single, inventory)
    if table is None:
        table = observed_bridge.carriers()
    require(table.ndim == 2 and table.shape[1] == 17 and table.dtype == np.int16, "invalid carrier table")
    off, hits = match.block(single.index, single.values, single, inventory, table)
    require(off[-1] == len(hits) and (np.diff(off) >= 0).all(), "K2 event axis overflow")
    return k2.Inputs(
        inventory.ring_off,
        inventory.ring,
        inventory.group,
        inventory.exposure,
        off,
        hits,
        role=getattr(single, "role", "observed"),
        menu=getattr(single, "menu", ""),
        bridge=getattr(single, "sha256", ""),
    )


def build(single, *, cached=True, root=ROOT, pin=PIN, stats=None, table=None):
    inv = inventory(single, cached=cached, root=root, pin=pin, stats=stats)
    return assign(single, inv, table)
