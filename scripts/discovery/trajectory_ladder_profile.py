"""Cost a deterministic physical window spread over the supplied formula archive."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import catalogue_replay, observed_bridge_issue, observed_sites, rel_ions
from scripts.discovery import trajectory_ladder as ladder
from scripts.discovery.refit_model_data import require


def run():
    bank = catalogue_replay.load()
    ions = rel_ions.load_receiver()
    require(np.array_equal(ions.owners, bank.owners), "different receiver ownership")
    order = np.argsort(bank.group)
    query = np.searchsorted(bank.group[order], np.arange(len(bank.formula) + 1))
    selected = np.arange(11, len(bank.formula), 37)
    groups = np.repeat(selected, np.diff(bank.off)[selected])
    ids = np.arange(len(groups), dtype=np.int32)
    sid = (
        bank.rep_start[groups]
        + ids
        - np.repeat(np.r_[0, np.cumsum(np.diff(bank.off)[selected])[:-1]], np.diff(bank.off)[selected])
    )

    def count(span, cols):
        t0 = perf_counter()
        inv, sites = ladder.inventory(cols)
        t1 = perf_counter()
        cluster = groups[span]
        split = np.flatnonzero(cluster[1:] != cluster[:-1]) + 1
        n = np.zeros(7, np.int64)
        dt = 0.0
        for a, b in zip(np.r_[0, split], np.r_[split, len(cluster)], strict=True):
            g = cluster[a]
            t = perf_counter()
            table = ladder.compress(np.arange(a, b, dtype=np.int32), inv, sites)
            dt += perf_counter() - t
            for i in order[query[g] : query[g + 1]]:
                n += ladder.counts(table, ions.values[i])
        return n, np.array((t1 - t0, dt, perf_counter() - t1 - dt))

    workers = min(grant(), 4)
    timings = np.zeros(3)
    counts = np.zeros(7, np.int64)
    it = iter(observed_sites.ordered(observed_bridge_issue.GRAPH, sid, observed_bridge_issue.GRAPH_PIN))
    begin = perf_counter()
    n, first = count(*next(it))
    counts += n
    elapsed = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        from itertools import islice

        while batch := list(islice(it, 2 * workers)):
            jobs = [pool.submit(count, s, b) for s, b in batch]
            for job in jobs:
                n, dt = job.result()
                counts += n
                timings += dt
    require(counts[0] == np.diff(bank.off)[bank.group[np.isin(bank.group, selected)]].sum(), "omitted offers")
    return dict(
        owners=int(np.isin(bank.group, selected).sum()),
        drawings=len(sid),
        counts=counts.tolist(),
        timings=timings.tolist(),
        first=first.tolist(),
        startup_s=elapsed - begin,
        rest_s=perf_counter() - elapsed,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    print(json.dumps(dict(result, process=usage.process(), scope=scope.report())))
