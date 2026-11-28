"""Tight replay capacities chosen from the complete, sealed lattice tile counts."""

from dataclasses import astuple, fields

import numpy as np

from scripts.specworld.lattice_batches import LatticeShape

NAMES = tuple(f.name for f in fields(LatticeShape))
ROW_LEN = NAMES.index("row_len")
CARRIER = NAMES.index("carriers")
SCAN = NAMES.index("scans")
WORK = tuple(NAMES.index(name) for name in ("prefixes", "nodes", "edges"))


def replay_capacity(actual, *, groups=5, carriers=None):
    """Group by geometric work so a few dense formula boxes do not pad ordinary tiles."""
    if not actual or groups < 1:
        raise ValueError("replay needs at least one tile and one capacity")
    live = np.array([astuple(shape) for shape in actual], dtype=np.int64)
    carriers = int(live[:, CARRIER].max()) if carriers is None else carriers
    if (live[:, CARRIER] > carriers).any():
        raise ValueError("carrier vocabulary is smaller than the live tape")
    proxy = live[:, WORK] @ np.array([8, 2, 1])
    bucket = np.empty(len(live), dtype=np.int64)
    capacities = []
    for width in np.unique(live[:, ROW_LEN]):
        tiles = np.flatnonzero(live[:, ROW_LEN] == width)
        load = proxy[tiles]
        max_work = max(1, int(load.max()))
        lo = min(max_work, max(1, int(np.quantile(load, .02))))
        boundaries = np.geomspace(lo, max_work, min(len(tiles), groups) + 1)[1:-1]
        volume = np.searchsorted(boundaries, load, side="right")
        for group in np.unique(volume):
            selected = tiles[volume == group]
            high = np.maximum(1, live[selected].max(0))
            high[SCAN] = live[selected, SCAN].max() + 1
            high[2:] = ((high[2:] + 63) // 64) * 64
            high[CARRIER] = carriers
            bucket[selected] = len(capacities)
            capacities.append(LatticeShape(*map(int, high)))
    return tuple(capacities), bucket


def rebucket_replay(tapes):
    """Share one set of static CUDA graphs across lanes without reordering any tiles."""
    live_shapes = tuple(shape for tape in tapes.values() for shape in tape.actual)
    carriers = {sh.carriers for tape in tapes.values() for sh in tape.shapes}
    if len(carriers) != 1:
        raise ValueError("replay lanes have different carrier vocabularies")
    shapes, bucket = replay_capacity(live_shapes, carriers=carriers.pop())
    static = np.array([astuple(sh) for sh in shapes], dtype=np.int64)
    work = {}
    offset = 0
    for name, tape in tapes.items():
        live = np.array([astuple(sh) for sh in tape.actual], dtype=np.int64)
        assignment = bucket[offset:offset + len(live)]
        packed = static[assignment]
        if (packed < live).any():
            raise ValueError("replay capacity discards certified live rows")
        tape.shapes, tape.steps.bucket = shapes, assignment
        work[name] = {
            "shared_shapes": len(shapes),
            "used_shapes": len(np.unique(assignment)),
            **{
                NAMES[i]: {"live": int(live[:, i].sum()), "packed": int(packed[:, i].sum())}
                for i in WORK
            },
        }
        offset += len(live)
    return work
