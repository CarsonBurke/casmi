"""Independently replay signed raw FIT K2 records on ordinary and rare channels."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import fit_routes_bridge as first
from scripts.discovery import fit_routes_table as table
from scripts.discovery import fit_routes_two as release
from scripts.discovery import observed_two_channel as second
from scripts.discovery.refit_model_data import require


def sample(v, lengths):
    """Coverage strata depend on the observed physical routing only."""
    a = v.source.values[:, :, 6]
    changing = np.any(v.values[:, :, 6] != a[v.owner], 1)
    heavy = np.any(v.heavy, 1)
    several = lengths[v.owner] > 1

    def take(index, n):
        if len(index) <= n:
            return index
        return index[np.linspace(0, len(index) - 1, n, dtype=np.int32)]

    return np.unique(
        np.r_[
            take(np.arange(len(v.owner)), 160),
            take(np.flatnonzero(heavy), 128),
            take(np.flatnonzero(changing), 128),
            take(np.flatnonzero(several), 96),
            np.argmax(lengths[v.owner]),
        ]
    )


def compare(archive, take):
    v, paths = archive.bridge, archive.paths
    subset = replace(
        v,
        index=v.index[take],
        owner=v.owner[take],
        channel=v.channel[take],
        heavy=v.heavy[take],
        values=v.values[take],
        position=v.position[take],
    )
    oracle = second.assign(subset, paths)
    width = v.index.shape[1]
    for new, old in enumerate(take):
        a = paths.off[old * width : (old + 1) * width + 1]
        b = oracle.off[new * width : (new + 1) * width + 1]
        source = slice(a[0], a[-1])
        direct = slice(b[0], b[-1])
        require(
            np.array_equal(a - a[0], b - b[0])
            and np.array_equal(paths.hits[source], oracle.hits[direct])
            and np.array_equal(paths.isotope[source], oracle.isotope[direct]),
            "changed physical two-boundary assignment",
        )
    return dict(
        checked_virtual=len(take),
        checked_active=int(np.count_nonzero(subset.index)),
        checked_events=len(oracle.hits),
        checked_heavy=int(subset.heavy.any(1).sum()),
        checked_retained=int(np.count_nonzero(oracle.isotope)),
    )


def run(pin):
    started = perf_counter()
    stats = {}
    archive = release.archive(pin, stats=stats)
    v, paths = archive.bridge, archive.paths
    starts, lengths, back = table.addresses(v)
    require(len(starts) == first.N and back.shape == (first.N, first.K), "wrong owner or width")
    stats.update(
        proof=archive.proof,
        offers=int(np.count_nonzero(v.index)),
        events=len(paths.hits),
        max_virtual_count=int(lengths.max()),
        histogram=np.bincount(lengths).tolist(),
        heavy=int(v.heavy.any(1).sum()),
        axis_s=perf_counter() - started,
    )
    print(json.dumps(stats), flush=True)
    take = sample(v, lengths)
    stats.update(compare(archive, take))
    stats.update(total_s=perf_counter() - started, usage=usage.process())
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True)
    with usage.Scope() as scope:
        run(parser.parse_args().pin)
    print(scope.report())
