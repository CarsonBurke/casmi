"""Independent direct-path verification of raw K2 event order in ordinary carriers."""

from dataclasses import replace

import numpy as np

from casmi import usage
from scripts.discovery import observed_two_channel as channel
from scripts.discovery import observed_two_channel_issue as issue
from scripts.discovery.refit_model_data import require


def _check(v, inputs):
    unshifted = np.flatnonzero((v.heavy.max(axis=1) == 0) & v.index.any(axis=1))
    count = np.diff(inputs.off[:: v.index.shape[1]])
    require(len(unshifted) > 0, "no unshifted carrier")
    rows = np.unique(
        np.r_[
            unshifted[np.linspace(0, len(unshifted) - 1, 12, dtype=np.int64)],
            unshifted[count[unshifted].argmax()],
        ]
    )
    direct = channel.raw.assign(replace(v, index=v.index[rows], values=v.values[rows]), inputs)
    reference = np.diff(inputs.off).reshape(v.index.shape)[rows]
    require(np.array_equal(np.diff(direct.off), reference.ravel()), "different ordinary per-slot support")
    size = v.index.shape[1]
    for j, i in enumerate(rows):
        old = slice(inputs.off[i * size], inputs.off[(i + 1) * size])
        test = slice(direct.off[j * size], direct.off[(j + 1) * size])
        require(
            np.array_equal(inputs.hits[old], direct.hits[test]) and not np.any(inputs.isotope[old]),
            "changed direct event",
        )
    return dict(rows=len(rows), placements=int(np.count_nonzero(v.index[rows])), events=len(direct.hits))


def verify():
    for role in issue.ROLES:
        both = issue.resolve.load(role)
        for policy, v in both.items():
            x = channel.load(role, policy, v)
            require(x.menu == v.menu and x.bridge == v.sha256, "wrong role context")
            print(role, policy, x.sha256, len(x.hits), _check(v, x), flush=True)
            del x, v
        del both


if __name__ == "__main__":
    with usage.Scope() as scope:
        verify()
    print(usage.process(), scope.report(), flush=True)
