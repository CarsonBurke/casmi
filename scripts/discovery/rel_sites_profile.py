"""Check the local adjacency compiler on physical receiver menus, before any grading."""

from __future__ import annotations

import hashlib
import json
from time import perf_counter, process_time

import numpy as np

from casmi import cache, usage
from casmi.structure.graph import graph_cache
from scripts.discovery import rel_issue, rel_sites


def verify(row, packed, columns):
    """Independent inverse of the four local chemistry bytes and edge lists."""
    a, b = columns["atom_off"][row : row + 2]
    c, d = columns["bond_off"][row : row + 2]
    h = packed[packed[:, 0] > 0].astype(np.int16)
    assert len(h) == min(len(packed), b - a)
    if len(h) < b - a:
        return False
    raw = columns["atom"][a:b]
    atoms = np.column_stack(
        (
            h[:, 0] - 1,
            h[:, 2] % 8,
            h[:, 1] % 8,
            h[:, 1] // 8 - 8,
            (h[:, 2] // 8) % 2,
            (h[:, 2] // 16) % 4,
            h[:, 3] % 16,
            h[:, 3] // 16,
        )
    )
    assert np.array_equal(atoms, raw[:, :8])
    if (h[:, 2] & 64).any():
        return False
    expected = set()
    for (u, v), kind in zip(columns["bond"][c:d], columns["bond_feat"][c:d, 0], strict=True):
        expected.update(((int(u), int(v), int(kind)), (int(v), int(u), int(kind))))
    got = {
        (i, int(edge % 64) - 1, int(edge // 64) + 1) for i, site in enumerate(h) for edge in site[4:] if edge
    }
    assert got == expected
    return True


def profile():
    menu = rel_issue.load_receiver()
    pool = np.unique(menu.sid[menu.sid >= 0])
    regions = np.linspace(0, len(pool) - 8192, 16, dtype=int)
    rows = np.concatenate([pool[i : i + 8192] for i in regions])
    rows = np.r_[np.int32(-1), rows[::256], rows]
    stats = {}
    wall, cpu = perf_counter(), process_time()
    packed = rel_sites.read(rows, stats=stats)
    stats.update(
        elapsed=perf_counter() - wall,
        cpu=process_time() - cpu,
        unique_input=len(pool),
        menu=menu.sha256,
        sample=hashlib.sha256(rows).hexdigest(),
        packed=hashlib.sha256(packed).hexdigest(),
    )
    assert not packed[0].any() and np.array_equal(packed[1:513], packed[513::256])
    assert stats["unique"] == 131072 and stats["slots"] == 131584
    n = np.count_nonzero(packed[513:, :, 0], axis=1)
    stats.update(excess_24=int((n > 24).sum()), excess_32=int((n > 32).sum()))
    columns = graph_cache().columns()
    for value in columns.values():
        cache.random_access(value)
    stats["exact_checked"] = sum(verify(rows[i], packed[i], columns) for i in range(513, len(rows), 128))
    return stats


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = profile()
    print(json.dumps(dict(result, process=usage.process(), scope=scope.report()), allow_nan=False, indent=2))
