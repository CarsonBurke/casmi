"""Tighter replay buckets are lossless and isolate extreme lattice work."""

from dataclasses import astuple, replace
from types import SimpleNamespace

import numpy as np

from scripts.specworld.lattice_batches import LatticeShape
from scripts.specworld.lattice_capacity import rebucket_replay, replay_capacity


def test_replay_capacity_preserves_every_axis_and_isolates_tail():
    base = LatticeShape(3, 256, 32, 64, 64, 1024, 64, 128, 16, 37, 0, 0, 0, 0)
    tail = replace(base, prefixes=8_000_000, nodes=15_000_000, edges=17_000_000, carriers=2)
    ordinary = [replace(base, prefixes=i, nodes=2 * i, edges=3 * i) for i in range(1_000, 10_000, 90)]
    tapes = [*ordinary, tail, replace(base, row_len=512)]
    shapes, ix = replay_capacity(tapes)
    live = np.array([astuple(t) for t in tapes])
    capacity = np.array([astuple(s) for s in shapes])[ix]
    assert (live <= capacity).all()
    assert (capacity[:, 1] == live[:, 1]).all()
    assert (capacity[:, 9] == 37).all()
    assert (capacity[:, 6] > live[:, 6]).all()
    assert (ix == ix[-2]).sum() == 1


def test_held_lanes_share_readers_and_keep_their_original_tile_order():
    common = LatticeShape(3, 256, 32, 64, 64, 1024, 64, 128, 16, 37, 50, 64, 40, 64)

    def tape(edge_counts):
        live = tuple(replace(common, edges=n) for n in edge_counts)
        return SimpleNamespace(actual=live, shapes=(common,), steps=SimpleNamespace(bucket=np.zeros(len(live), int)))

    lanes = {"a": tape((13, 1000, 12)), "b": tape((1500, 16))}
    work = rebucket_replay(lanes)
    assert lanes["a"].shapes is lanes["b"].shapes
    assert work["a"]["edges"]["live"] == 1025
    assert work["b"]["edges"]["live"] == 1516
    for lane in lanes.values():
        assert tuple(lane.shapes[int(k)].edges >= sh.edges for k, sh in zip(
            lane.steps.bucket, lane.actual, strict=True,
        )) == (True,) * len(lane.actual)
