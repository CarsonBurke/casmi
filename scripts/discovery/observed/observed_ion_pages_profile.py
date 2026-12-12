"""Measure the incremental carrier transport and both extra event streams."""

from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import observed_ion_pages as pages
from scripts.discovery import observed_ion_tail_issue as observations
from scripts.discovery import observed_two_channel_issue as issue
from scripts.discovery.refit_model_data import require


def open_pages(role):
    v = issue.resolve.load(role)["products"]
    inv = pages.paired.load(role, "products", v)
    x, batch, owners = observations.observed(role)
    require(np.array_equal(owners, v.source.owners), "changed physical owners")
    plan = pages.plan(v, batch, x)
    return v, inv, x, plan


def profile(role):
    v, inv, x, axis = open_pages(role)
    cost = np.count_nonzero(axis.index, 1) * np.count_nonzero(axis.occurrences[axis.page] >= 0, 1)
    ids = np.linspace(0, len(cost) - 1, 192, dtype=np.int32)
    ids[0] = np.argmax(cost)
    print(
        role,
        len(axis.page),
        len(axis.measured),
        np.count_nonzero(axis.index),
        cost.sum(),
        int(cost[ids].sum()),
        int(np.diff(x.offsets)[v.owner].sum()),
        np.unique(np.stack([axis.origin, axis.page]), axis=1).shape[1],
        flush=True,
    )
    previous = perf_counter()
    for take in np.array_split(ids, 3):
        first, second = pages.events(v, inv, axis, take)
        stamp = perf_counter()
        print(
            "sample",
            role,
            len(take),
            int(cost[take].sum()),
            len(first[1]),
            len(second[1]),
            stamp - previous,
            flush=True,
        )
        previous = stamp
        del first, second


if __name__ == "__main__":
    with usage.Scope() as scope:
        for role in observations.RAW:
            profile(role)
    print(usage.process(), scope.report(), flush=True)
