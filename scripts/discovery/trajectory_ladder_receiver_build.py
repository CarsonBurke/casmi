"""Index every legal TRAIN formula offer. No answer or prediction is opened."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import (
    catalogue_replay,
    ion_bridge,
    observed_bridge_issue,
    observed_sites,
    rel_site_inputs,
)
from scripts.discovery import trajectory_ladder as op
from scripts.discovery import trajectory_ladder_inputs as inputs
from scripts.discovery import trajectory_ladder_marks as marks
from scripts.discovery.refit_model_data import require


@dataclass(slots=True)
class Query:
    owner: int
    out: int
    direct: op.Mark
    moments: np.ndarray
    count: np.ndarray


@dataclass(slots=True)
class Block:
    index: op.Inventory
    alias: np.ndarray
    queries: list[Query]


@njit(cache=True, nogil=True)
def hit_counts(start, code, alias, off):
    """Each occurrence contributes the entire list of hits of its mass class."""
    count = np.empty(len(start) - 1, np.uint16)
    for i in range(len(count)):
        n = 0
        for j in range(start[i], start[i + 1]):
            k = alias[code[j]]
            n += off[k + 1] - off[k]
        if n > 65535:
            raise ValueError("hit count overflow")
        count[i] = n
    return count


def compare(sid, inv, sites, old, old_sites):
    """Compare every native field on the intersection, before compression."""
    a, b = np.searchsorted(old.sid, [sid[0], sid[-1] + 1])
    draw = np.searchsorted(sid, old.sid[a:b])
    local = np.flatnonzero(sid[draw] == old.sid[a:b])
    new = draw[local]
    prior = local + a
    if not len(new):
        return 0
    sizes = inv.cut_off[new + 1] - inv.cut_off[new]
    require(
        np.array_equal(inv.whole[new], old.whole[prior])
        and np.array_equal(sites[new], old_sites.unique[prior])
        and np.array_equal(sizes, old.cut_off[prior + 1] - old.cut_off[prior]),
        "different physical drawing",
    )
    offset = np.cumsum(sizes) - sizes
    seq = np.arange(np.sum(sizes))
    ia = seq + np.repeat(inv.cut_off[new] - offset, sizes)
    ib = seq + np.repeat(old.cut_off[prior] - offset, sizes)
    require(
        np.array_equal(inv.cuts[ia], old.cuts[ib]) and np.array_equal(inv.mask[ia], old.mask[ib]),
        "different native cut sides or atom membership",
    )
    return len(new)


class Projection:
    def __init__(self, profile):
        bank, layout = catalogue_replay.open_bank(catalogue_replay.RECEIPT_SHA)
        b = ion_bridge.load("receiver")
        self.sites = rel_site_inputs.load("receiver")
        require(
            b.role == "receiver"
            and b.sha256 == inputs.binding("receiver")["bridge"]
            and b.index.shape == (len(bank.owners), 128)
            and self.sites.menu == b.menu
            and np.array_equal(b.index, self.sites.index),
            "wrong native alignment",
        )
        self.source = b
        self.bank = bank
        self.layout = layout
        g = bank.group
        self.order = np.argsort(g, kind="stable")
        self.owner_off = np.searchsorted(g[self.order], np.arange(len(bank.formula) + 1))
        selected = np.arange(11, len(bank.formula), 37) if profile else np.arange(len(bank.formula))
        self.owners = int(np.isin(g, selected).sum())
        self.positions = int(np.diff(bank.off)[g[np.isin(g, selected)]].sum())
        length = np.diff(bank.off)[selected]
        self.first = np.cumsum(length) - length
        self.profile = profile
        self.selected = selected
        self.sid = np.empty(length.sum(), dtype=np.int32)
        for start, group, n in zip(self.first, selected, length, strict=True):
            self.sid[start : start + n] = np.arange(n, dtype=np.int32) + np.int32(bank.rep_start[group])
        require(len(self.sid) and np.all(np.diff(self.sid) > 0), "broken physical address order")

    def compute(self, span, columns):
        sid = self.sid[span]
        t0 = perf_counter()
        n = Counter()
        inv, sites = op.inventory(columns)
        n["checked_drawings"] = compare(sid, inv, sites, self.source, self.sites)
        n["native_s"] = perf_counter() - t0
        n["drawings"] = len(sid)
        blocks = []
        breaks = np.searchsorted(self.first, [span.start, span.stop], side="left")
        split = self.first[slice(*breaks)] - span.start
        split = np.r_[0, split[split > 0], len(sid)]
        for a, b in zip(split[:-1], split[1:], strict=True):
            stamp = perf_counter()
            block = np.searchsorted(self.first, span.start + a, side="right") - 1
            group = self.selected[block]
            shift = int(sid[a]) - int(self.bank.rep_start[group])
            require(
                shift >= 0
                and shift + b - a <= self.bank.off[group + 1] - self.bank.off[group]
                and sid[b - 1] - sid[a] == b - a - 1,
                "changed formula interval",
            )
            index = op.compress(np.arange(a, b, dtype=np.int32), inv, sites)
            alias, mass = marks.mass_groups(index.signature)
            # Trim allocations sized to the native occurrences before storing.
            index = op.Inventory(index.start, index.code, index.signature.copy())
            n.update(
                unique_cuts=len(index.code), signatures=len(index.signature), index_s=perf_counter() - stamp
            )
            records = []
            stamp = perf_counter()
            for i in self.order[self.owner_off[group] : self.owner_off[group + 1]]:
                values = self.source.values[i]
                direct = op.direct(mass, values)
                counts = hit_counts(index.start, index.code, alias, direct.start)
                verified = marks.verify_receiver(self.source, i, sid[a], index, alias, direct)
                y, pairs = marks.moments(mass, values)
                n.update(
                    entries=1,
                    positions=len(counts),
                    physical=len(index.code),
                    marks=int(counts.sum()),
                    groups=len(y),
                    unique_marks=len(direct.data),
                    ladder=pairs,
                    verified=int(verified[0]),
                    direct=int(verified[2]),
                )
                records.append(Query(int(i), int(self.layout.scores[i]) + shift, direct, y, counts))
            n["match_s"] += perf_counter() - stamp
            blocks.append(Block(index, alias, records))
        return n, blocks

    def produce(self, sink):
        stream = iter(
            observed_sites.ordered(observed_bridge_issue.GRAPH, self.sid, observed_bridge_issue.GRAPH_PIN)
        )
        n = Counter(owners=self.owners)
        begin = perf_counter()
        first = self.compute(*next(stream))
        n["startup_s"] = perf_counter() - begin
        if not self.profile:
            for field in ("cut_off", "hit_off"):
                sink.write(field, np.zeros(1, np.int32))

        def write(result):
            tally, blocks = result
            n.update(tally)
            if not self.profile:
                stamp = perf_counter()
                for item in blocks:
                    append(sink, item)
                n["write_s"] += perf_counter() - stamp

        write(first)
        del first
        workers = min(grant(), 4)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while tasks := [
                pool.submit(self.compute, span, cols) for span, cols in islice(stream, 2 * workers)
            ]:
                for job in tasks:
                    write(job.result())
        require(n["positions"] == self.positions and n["drawings"] == len(self.sid), "missing offers")
        if not self.profile:
            require(n["checked_drawings"] == len(self.source.sid) - 1, "missing 38698 native drawing")
        n["elapsed_s"] = perf_counter() - begin
        return {k: float(v) if k.endswith("_s") else int(v) for k, v in n.items()}


def append(sink, item):
    n = sink.shape
    index = item.index
    draw = n["cut_off"] - 1
    count = len(index.start) - 1
    sink.write("cut_off", index.start[1:] + np.int32(n["code"]))
    sink.write("code", index.code + np.int32(n["signature"]))
    sink.write("signature", index.signature)
    sink.write("mass", item.alias)
    for q in item.queries:
        row = [q.owner, draw, count, q.out, n["moments"]]
        sink.write("entry", np.array([row], np.int32))
        sink.write("hit_count", q.count)
        sink.write("hit_off", q.direct.start[1:] + np.int32(n["hits"]))
        sink.write("hits", q.direct.data)
        sink.write("moments", q.moments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "issue", "verify"))
    parser.add_argument("--pin")
    a = parser.parse_args()
    inputs.ROOT.mkdir(exist_ok=True, parents=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=inputs.ROOT) as directory:
        if a.mode == "verify":
            _, doc = inputs.load("receiver", a.pin, verify=True)
            print(doc["stats"], usage.process(), scope.report())
            return
        proof = inputs.binding("receiver")
        stage = Path(directory) / "receiver"
        stage.mkdir()
        with inputs.Sink(stage, "receiver") as sink:
            begin = perf_counter()
            projection = Projection(a.mode == "profile")
            load = perf_counter() - begin
            stats = dict(load_s=load, **projection.produce(sink))
        if a.mode == "issue":
            sink.publish(proof, stats, usage.process(), scope.report())
        else:
            print(json.dumps(dict(stats=stats, process=usage.process(), scope=scope.report())))


if __name__ == "__main__":
    main()
