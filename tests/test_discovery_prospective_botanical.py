import numpy as np
import pytest

from scripts.discovery import prospective_botanical_guard as guard
from scripts.discovery import prospective_physical_guard as scans


def signal(pmz, mode=1, dx=0):
    n = 8
    return scans.verify(
        scans.Peaks(
            np.array([pmz], float),
            np.array([mode], np.int8),
            np.array([0, n], np.int64),
            np.arange(n, dtype=float) + 30 + dx,
            np.ones(n, np.float32),
        )
    )


@pytest.mark.slow(reason="initial Numba compile of shifted-copy scan")
def test_adduct_or_unknown_mode_cannot_obscure():
    q = signal(301)
    for delta, mode, dx, copy in [
        (0, 1, 0, True),
        (1.4, 0, 0, True),
        (0, -1, 0, False),
        (0, 1, 1.7, False),
        (scans.shifts(1)[1], 1, 0, True),
    ]:
        r = signal(301 + delta, mode, dx)
        selected = scans.support(q, r.pmz, r.mode)
        hits, _ = scans.compare(q, r, scans.index(r))
        assert bool(hits[0]) == copy
        assert not copy or bool(selected[0])


def test_default_deny_and_cluster_contact():
    denied, summary = guard.veto(
        np.array([0, 0, 1, 2]),
        np.array([0, 0, 0, 0], bool),
        np.array([0, 0, 1, 0], bool),
        np.array([0, 1, 2, 3, 0]),
        np.array([0, 0, 0, 0, 1], bool),
    )
    assert denied.all() and summary["approved"] == 0
    assert summary["potential"] == 1 and summary["potential_scans"] == 1
