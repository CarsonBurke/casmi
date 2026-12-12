"""Direct raw signal preservation on both roles and recovery of repeated FIT coordinates."""

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import (
    acquisition_census,
    fit_projection,
    recurrence_spectra,
    refit_spectra,
    refit_spectra_features,
    view_spectra,
)
from scripts.discovery.energy_moments_issue import roles
from scripts.discovery.refit_spectra import _require


@njit(cache=True)
def retained(old, new):
    """Count exact matches, even when new entries interleave old coordinates."""
    p, i, v = old
    q, j, w = new
    count = 0
    for k in range(len(p) - 1):
        cursor = q[k]
        for a in range(p[k], p[k + 1]):
            while cursor < q[k + 1] and j[cursor] < i[a]:
                cursor += 1
            if cursor >= q[k + 1] or j[cursor] != i[a] or v[a] != w[cursor]:
                raise ValueError("original support was not preserved")
            count += 1
            cursor += 1
    return count


def sparse(x):
    return x.indptr, x.indices, x.values


def identical(old, new):
    _require(
        np.array_equal(old.owners, new.owners)
        and np.array_equal(old.owner_offsets, new.owner_offsets)
        and np.array_equal(old.scan, new.scan),
        "changed measurement axes",
    )
    return retained(sparse(old), sparse(new))


def run():
    new = recurrence_spectra.load_receiver()
    prior = refit_spectra.load().for_fit(roles()["receiver"])
    print("matched receiver", identical(prior, new))
    del prior, new
    inputs = fit_projection.load()
    new = recurrence_spectra.load_fit()
    print("matched fit", identical(inputs.spectra, new))
    views = view_spectra.load_fit()
    _require(all(np.array_equal(v.owners, new.owners) for v in views), "views changed")
    base = refit_spectra_features.BASE
    channels = np.r_[
        np.repeat(np.arange(len(base) - 1), np.diff(base)), np.full(new.width - base[-1], len(base) - 2)
    ]
    counts, power = acquisition_census.count(
        np.argsort(inputs.groups, kind="stable"),
        np.r_[0, np.bincount(inputs.groups).cumsum()],
        tuple(map(sparse, (new, *views))),
        channels,
    )
    multi = np.diff(new.owner_offsets) > 1
    c = counts[multi, :2].sum(1)
    _require(c[:, 0].sum() == 19707998 and c[:, 2].sum() == 11330366, "changed partial evidence")
    print(
        "fine counts",
        c.sum(0).tolist(),
        "owners",
        (c > 0).sum(0).tolist(),
        "mass",
        power[multi, :2].sum((0, 1)).tolist(),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
