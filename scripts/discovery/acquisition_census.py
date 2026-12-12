"""Measure disappearing coordinates on FIT only, using the three existing projections."""

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import fit_projection, refit_spectra_features, view_spectra
from scripts.discovery.refit_model_data import require

CHANNELS = (
    "fine_fragment",
    "fine_loss",
    "nominal_fragment",
    "nominal_loss",
    "mass",
    "isotope",
    "polarity",
    "context",
)
COUNTS = ("partial", "lost", "repeated", "repeated_lost", "exclusive", "exclusive_lost", "full_only")
POWERS = ("power", "lost_power")


@njit(cache=True)
def count(order, offsets, inputs, channels):
    """Build one support mask per owner, test uniqueness without enumerating pairs."""
    width = len(channels)
    n = len(order)
    group_stamp = np.full(width, -1, np.int32)
    witness = np.empty(width, np.int32)
    mask = np.zeros(width, np.uint8)
    used = np.empty(width, np.int32)
    power = np.zeros(width, np.float64)
    counts = np.zeros((n, len(CHANNELS), len(COUNTS)), np.int32)
    energy = np.zeros((n, len(CHANNELS), len(POWERS)), np.float64)
    for g in range(len(offsets) - 1):
        a, b = offsets[g], offsets[g + 1]
        for p in range(a, b):
            i = order[p]
            for ptr, idx, _ in inputs:
                for r in range(ptr[i], ptr[i + 1]):
                    token = idx[r]
                    if group_stamp[token] != g:
                        group_stamp[token] = g
                        witness[token] = i
                    elif witness[token] != i:
                        witness[token] = -1
        for p in range(a, b):
            i = order[p]
            k = 0
            for j, (ptr, idx, val) in enumerate(inputs):
                for r in range(ptr[i], ptr[i + 1]):
                    token = idx[r]
                    if not mask[token]:
                        used[k] = token
                        k += 1
                    mask[token] |= 1 << j
                    if j:
                        power[token] += np.float64(val[r]) ** 2
            for r in range(k):
                token = used[r]
                c = channels[token]
                state = mask[token]
                full = state & 1
                partial = state > 1
                repeated = state >= 6
                exclusive = repeated and b - a > 1 and witness[token] == i
                counts[i, c, 0] += partial
                counts[i, c, 1] += partial and not full
                counts[i, c, 2] += repeated
                counts[i, c, 3] += repeated and not full
                counts[i, c, 4] += exclusive
                counts[i, c, 5] += exclusive and not full
                counts[i, c, 6] += not partial
                energy[i, c, 0] += power[token]
                if not full:
                    energy[i, c, 1] += power[token]
                mask[token] = 0
                power[token] = 0
    return counts, energy


def run():
    data = fit_projection.load()
    x = data.spectra
    views = view_spectra.load_fit()
    require(all(np.array_equal(v.owners, x.owners) for v in views), "changed owner order")
    inputs = tuple((v.indptr, v.indices, v.values) for v in (x, *views))
    order = np.argsort(data.groups, kind="stable")
    offsets = np.r_[0, np.bincount(data.groups).cumsum()]
    channels = np.repeat(np.arange(len(CHANNELS)), np.diff(refit_spectra_features.BASE))
    counts, power = count(order, offsets, inputs, channels)
    multi = np.diff(x.owner_offsets) > 1
    require(
        multi.sum() == 69114
        and np.allclose(power.sum(axis=1)[:, 0], 2, rtol=1e-6)
        and np.array_equal((counts[:, :, 0] - counts[:, :, 1] + counts[:, :, 6]).sum(1), np.diff(x.indptr))
        and np.array_equal((counts[:, :, 0] + counts[:, :, 2]).sum(1), sum(np.diff(v.indptr) for v in views))
        and not counts[~multi][:, :, (1, 3, 5, 6)].any(),
        "unexpected support or power",
    )
    peers = np.diff(offsets)[data.groups] > 1
    print("multiscan", int(multi.sum()), "also with peers", int((multi & peers).sum()))
    print("channels, token totals, owners with each event, view power", COUNTS, POWERS)
    for name, take in (("all", slice(None)), ("fine", slice(2)), *[(k, [j]) for j, k in enumerate(CHANNELS)]):
        z = counts[multi][:, take].sum(1)
        print(name, z.sum(0).tolist(), (z > 0).sum(0).tolist(), power[multi][:, take].sum((0, 1)).tolist())


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
