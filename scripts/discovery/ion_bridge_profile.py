"""Unsigned assignment-density and storage profile on signed TRAIN FIT inputs."""

import json
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import ion_bridge as bridge
from scripts.discovery import rel_ions, rel_issue
from scripts.discovery.refit_model_data import require


def coverage(data):
    nc = np.diff(data.cut_off)[1:]
    nh = np.diff(data.hit_off).reshape(data.index.shape)
    live = data.index > 0
    support = np.zeros(data.values.shape[:2], np.int32)
    per = data.index.shape[1]
    positions = np.repeat(np.arange(data.index.size), nh.ravel())
    keys = positions * 96 + data.hits[:, 0]
    unique = np.unique(keys)
    np.add.at(support, (unique // (per * 96), unique % 96), 1)
    same = np.zeros(len(data.index), np.int32)
    aliases = np.zeros_like(same)
    assignment = np.zeros((data.index.size, 12), np.uint8)
    np.bitwise_or.at(assignment, (unique // 96, (unique % 96) // 8), (1 << (unique % 8)).astype(np.uint8))
    for i, sub in enumerate(assignment.reshape(*data.index.shape, 12)):
        word = sub[live[i]]
        _, counts = np.unique(word, axis=0, return_counts=True)
        same[i] = np.max(counts)
        aliases[i] = np.sum(counts[counts > 1])
    real = data.values[:, :, 0] > 0
    return dict(
        owners=len(data.index),
        positions=int(live.sum()),
        unique=len(nc),
        total_cuts=len(data.cuts),
        disconnected=int(data.whole[:, 0].sum()),
        cuts=nc.mean(),
        hits=nh[live].mean(),
        max_hits=int(nh.max()),
        total_hits=len(data.hits),
        no_hits=int((nh[live] == 0).sum()),
        peaks=int(real.sum()),
        supported=int((support > 0).sum()),
        weighted=float((data.values[:, :, 3] * (support > 0)).sum() / data.values[:, :, 3].sum()),
        unique_witness=int((support == 1).sum()),
        all_support=int(np.count_nonzero((support == live.sum(1)[:, None]) & real)),
        same_support=int(aliases.sum()),
        max_tie_mean=same.mean(),
        residual_clamps=int((np.abs(data.hits[:, 4:8].copy().view("<i2").astype(int)) >= 32767).sum()),
        projection_bytes=int((nc.mean() * 40 + 32) * 8046225 + (nh[live].mean() * 8 + 4) * 11098728),
    )


def run():
    start = perf_counter()
    menus = rel_issue.load_fit()
    ions = rel_ions.load_fit()
    require(np.array_equal(ions.owners, menus.owners), "crossed owner order")
    sample = np.linspace(0, len(menus.owners) - 1, 384, dtype=int)
    stats = dict(open_s=perf_counter() - start)
    data = bridge.build(menus.sid[sample], ions.values[sample], stats=stats)
    stats.update(coverage(data))
    warm = perf_counter()
    off, hits = bridge.match.block(data.index, data.values, data)
    stats["warm_match_s"] = perf_counter() - warm
    require(np.array_equal(hits, data.hits) and np.array_equal(off, data.hit_off), "changed warm projection")
    stats.update(process=usage.process(), scope=scope.report())
    print(json.dumps(stats))


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
