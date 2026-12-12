"""Map overlapping measured composition inventories through exact ladder incidence."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import (
    catalogue_replay,
    observed_bridge_channel_issue,
    observed_bridge_channel_release,
    observed_bridge_issue,
    observed_issue_rank,
    observed_issue_release,
    observed_search,
    observed_sites,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_ladder as op
from scripts.discovery import trajectory_ladder_inputs as inputs
from scripts.discovery import trajectory_ladder_plan as schedule
from scripts.discovery import trajectory_ladder_raw as raw
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_trajectory_ladder_raw_20261212")
ROLES = {"history": 80_988_167, "prospective": 166_155_157}
POSITIONS = sum(ROLES.values())
TILE = observed_sites.TILE


def binding():
    return dict(
        schema="casmi.discovery.trajectory-ladder-raw.v1",
        roles=ROLES,
        raw={k: list(observed_issue_release.PINS[k]) for k in ROLES},
        overlap=observed_bridge_channel_release.PINS,
        abi=inputs.binding("receiver"),
        cached=schedule.PIN,
        physical=observed_search.PINS,
        code={
            m.__name__: data.digest(m.__file__)
            for m in (observed_bridge_channel_issue, raw, raw.channel, observed_search, observed_issue_rank)
        },
        issuer=data.digest(__file__),
        allow_evaluation=False,
        allow_promotion=False,
    )


@dataclass(slots=True)
class Axis:
    owners: int
    banned: np.ndarray
    start: np.ndarray
    stop: np.ndarray
    out: np.ndarray
    width: np.ndarray
    choice: np.ndarray
    profiles: raw.Profiles
    overlap: raw.Evidence


def project(panel, layout, grid, values, *, expected=None):
    """Label-free input for the offline and live measured projections."""
    r = panel.routes
    row = layout.routes
    group = r.group[row]
    choice, profiles = raw.profiles(values, grid.formula, r.owner[row], group)
    if expected is not None:
        menu, previous = expected
        keep = previous.position >= 0
        src = previous.position[keep]
        wanted = menu.positions.ravel()[src]
        require(
            np.array_equal(previous.sid[previous.index[keep]], menu.sid.ravel()[src])
            and len(np.unique(wanted)) == len(wanted)
            and np.all(wanted >= 0)
            and np.all(wanted < layout.slot[-1]),
            "bad previous physical order",
        )
        k = np.searchsorted(layout.slot[1:], wanted, side="right")
        require(
            np.all(group[k] == menu.groups.ravel()[src])
            and np.all(layout.owner[k] == src // menu.positions.shape[1]),
            "changed owner or inventory",
        )
        where, old_row = choice[k], np.nonzero(keep)[0]
        pair = np.unique(where.astype(np.int64) * len(previous.owner) + old_row)
        fresh, old = divmod(pair, len(previous.owner))
        require(
            np.array_equal(profiles.values[fresh], previous.values[old])
            and np.array_equal(profiles.heavy[fresh], previous.heavy[old]),
            "changed acquisition",
        )
        order = np.argsort(wanted)
        overlap = raw.Evidence(
            wanted[order], np.flatnonzero(keep)[order], previous.hit_off, previous.hits, previous.isotope
        )
    else:
        overlap = raw.Evidence(
            np.empty(0, np.int64),
            np.empty(0, np.int64),
            np.zeros(1, np.int32),
            np.empty((0, 8), np.uint8),
            np.empty(0, np.uint8),
        )
    return Axis(
        len(panel.ids),
        panel.banned,
        r.start[row],
        r.start[row] + r.size[row],
        layout.slot[:-1],
        r.visible[row],
        choice,
        profiles,
        overlap,
    )


def load(grid, live, role):
    bank, layout, _, menu = observed_issue_rank.open_all(role, *observed_issue_release.PINS[role])
    previous = observed_bridge_channel_issue.load(role)
    require(
        layout.offsets[-1] == ROLES[role] and np.array_equal(previous.source.owners, bank.ids),
        "wrong raw support",
    )
    live[bank.sid] = True
    return project(bank.search, layout, grid, previous.source.values, expected=(menu["evidence"], previous))


def visible(sid, axes):
    """Join roles on physical draws alone, preserving their own exclusions."""
    v = source = offset = hit = 0
    entries = []
    proof = []
    for axis in axes:
        banned = np.searchsorted(sid, axis.banned)
        banned = banned[banned < len(sid)]
        banned = banned[np.isin(sid[banned], axis.banned)]
        first = np.searchsorted(sid, axis.start)
        last = np.searchsorted(sid, axis.stop)
        lanes = np.column_stack((v + axis.choice, first, last, offset + axis.out, axis.width))
        entries.append(raw.addresses(lanes, sid, banned, TILE))
        e = axis.overlap
        proof.append((offset + e.position, source + e.source, hit + e.off[1:], e.hits, e.isotope))
        v += len(axis.profiles.values)
        hit += len(e.hits)
        offset += int(axis.width.sum())
        source += len(e.off) - 1
    e = raw.Evidence(*(np.concatenate(p) for p in zip(*proof, strict=True)))
    e = e._replace(off=np.r_[np.int32(0), e.off])
    values = raw.Profiles(*(np.concatenate(p) for p in zip(*(a.profiles for a in axes), strict=True)))
    entries = np.concatenate(entries)
    require(
        np.all(entries >= 0)
        and entries[:, 3].sum() == offset < 2**31
        and entries[:, 1].max() < len(values.values),
        "wrong joined support",
    )
    return entries[np.argsort(entries[:, 0], kind="stable")], values, e


def cache(sid):
    """One negative pointer per already indexed drawing. Positive slots become local below."""
    fields, _ = inputs.load("receiver", schedule.PIN)
    prior = op.Inventory(fields["cut_off"], fields["code"], fields["signature"])
    bank, _ = catalogue_replay.open_bank(catalogue_replay.RECEIPT_SHA)
    addresses = np.zeros(len(sid), np.int32)
    begin = np.searchsorted(sid, bank.rep_start)
    end = np.searchsorted(sid, bank.rep_start + np.diff(bank.off))
    for i in np.flatnonzero(end > begin):
        sl = slice(begin[i], end[i])
        addresses[sl] = -1 - (sid[sl] - bank.rep_start[i] + bank.off[i])
    return addresses, prior


class Projection:
    def __init__(self, sid, axes, *, profile, previous=True):
        self.profile = profile
        self.entries, self.virtual, self.expected = visible(sid, axes)
        self.owners = sum(a.owners for a in axes)
        self.routes = sum(len(a.choice) for a in axes)
        self.sid = sid
        self.stats = Counter()
        if previous:
            self.slot, self.previous = cache(sid)
        else:
            self.slot, self.previous = np.zeros(len(sid), np.int32), None
        tiles = (int(sid[-1]) // TILE) + 1
        self.bound = np.searchsorted(sid, np.arange(tiles + 1) * TILE)
        self.ptr = np.searchsorted(self.entries[:, 0], np.arange(tiles + 1))
        self.selected = np.flatnonzero(np.diff(self.bound) > 0)
        if profile:
            self.selected = self.selected[self.selected % 41 == 11]
        self.positions = int(
            np.sum(
                (np.add.reduceat(np.append(self.entries[:, 3].astype(np.int64), 0), self.ptr))[self.selected]
            )
        )
        self.draws = int(np.diff(self.bound)[self.selected].sum())

    @classmethod
    def measured(cls, profile):
        grid = observed_search.catalogue()
        live = np.zeros(observed_sites.PHYSICAL, bool)
        axes = []
        for role in ROLES:
            axis = load(grid, live, role)
            print(role, len(axis.choice), len(axis.profiles.values), len(axis.overlap.hits), flush=True)
            axes.append(axis)
        sid = np.flatnonzero(live).astype(np.int32)
        return cls(sid, axes, profile=profile)

    def blocks(self):
        take = self.slot >= 0
        if self.profile:
            mask = np.zeros(len(self.bound) - 1, bool)
            mask[self.selected] = True
            take &= mask[self.sid // TILE]
        fresh = self.sid[take]
        stream = iter(
            observed_sites.ordered(observed_bridge_issue.GRAPH, fresh, observed_bridge_issue.GRAPH_PIN)
        )
        for t in self.selected:
            a, b = self.bound[t : t + 2]
            slot = self.slot[a:b].copy()
            novel = slot >= 0
            columns = None
            if novel.any():
                span, columns = next(stream)
                require(np.array_equal(fresh[span], self.sid[a:b][novel]), "different native tile")
                slot[novel] = np.arange(novel.sum(), dtype=np.int32)
            ranges = self.entries[slice(*self.ptr[t : t + 2]), 1:].copy()
            ranges[:, 1] -= np.int32(a)
            yield t, slot, columns, ranges
        require(next(stream, None) is None, "unconsumed native tile")

    def compute(self, t, slot, columns, ranges):
        before = perf_counter()
        fresh = op.Inventory(np.zeros(1, np.int32), np.empty(0, np.int32), np.empty((0, op.BYTES), np.uint8))
        repair = np.empty((0, 5), np.int32)
        if columns is not None:
            inv, sites, repair = raw.inventory(columns)
            if len(repair):
                repair[:, 0] = self.sid[self.bound[t] : self.bound[t + 1]][slot >= 0][repair[:, 0]]
                print("native endpoint witness", len(repair), repair[:2].tolist(), flush=True)
            fresh = op.compress(np.arange(len(sites), dtype=np.int32), inv, sites)
        pieces = raw.merge(slot, fresh, self.previous)
        drawn = perf_counter()
        arrays, stats = raw.project(pieces, ranges, self.virtual, self.expected)
        done = perf_counter()
        stats.update(
            tiles=1,
            false_cut=len(repair),
            drawings=len(slot),
            reused=int((slot < 0).sum()),
            entries=len(ranges),
            positions=len(arrays["hit_count"]),
            unique_cuts=len(pieces.code),
            signatures=len(pieces.signature),
            groups=len(arrays["moments"]),
            unique_marks=len(arrays["hits"]),
            bytes=sum(v.nbytes for v in arrays.values()),
            graph_s=drawn - before,
            match_s=done - drawn,
        )
        return t, arrays, stats

    def produce(self, consumer=None):
        stream = iter(self.blocks())
        n = Counter(owners=self.owners, routes=self.routes, profiles=len(self.virtual.values))
        start = perf_counter()

        def write(job):
            tile, arrays, stats = job
            n.update(stats)
            before = perf_counter()
            if consumer is not None:
                consumer(tile, arrays, stats)
            n["write_s"] += perf_counter() - before
            if n["tiles"] % 256 == 0:
                print("progress", n["tiles"], n["positions"], n["bytes"], perf_counter() - start, flush=True)

        write(self.compute(*next(stream)))
        n["startup_s"] = perf_counter() - start
        workers = min(grant(), 6)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while tasks := [pool.submit(self.compute, *block) for block in islice(stream, workers + 1)]:
                for job in tasks:
                    write(job.result())
        require(n["positions"] == self.positions and n["drawings"] == self.draws, "missing raw position")
        if not self.profile:
            require(
                n["verified"] == len(self.expected.position) and n["direct"] == len(self.expected.hits),
                "missed original incidence",
            )
        n["elapsed_s"] = perf_counter() - start
        return {k: float(v) if k.endswith("_s") else int(v) for k, v in n.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile",))
    parser.parse_args()
    with usage.Scope() as scope:
        start = perf_counter()
        projection = Projection.measured(True)
        load_s = perf_counter() - start
        stats = projection.produce()
        print(json.dumps(dict(load_s=load_s, stats=stats, process=usage.process(), scope=scope.report())))


if __name__ == "__main__":
    main()
