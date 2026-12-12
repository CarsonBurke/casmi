from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_early_apply as apply
from scripts.discovery import observed_issue


def axis(sid):
    ids = np.array(["x", "q", "none"])
    groups = np.array([0, 1, 0])
    routes = SimpleNamespace(
        owner=np.array([0, 0, 1]),
        group=groups,
        visible=np.array([2, len(sid) - 2, 2]),
        active=np.ones(3, bool),
    )
    bank = SimpleNamespace(
        ids=ids,
        search=SimpleNamespace(ids=ids, routes=routes),
        selected=routes.active,
        group=np.arange(2),
        off=np.array([0, 2, len(sid)]),
        sid=np.asarray(sid, np.int32),
        bits=np.ones(len(sid)),
    )
    table = np.arange(3 * apply.early.VOCAB, dtype=np.float32).reshape(3, -1)
    return apply.Axis(bank.sid, observed_issue.Layout(bank), table)


@pytest.mark.parametrize("tile", [1, 3, 7, 21])
def test_sparse_union_gaps_and_owner_copies(tile):
    axes = {"a": axis([0, 1, 9, 14, 18]), "b": axis([3, 13, 14, 15])}

    def read(root, pins, terms, prepare, consumer, *, workers):
        nc = ns = 0
        for left in reversed(range(0, 20, tile)):
            rows, spans = prepare(left, min(left + tile, 20))
            codes = (left + rows[:, None]).astype(np.int16)
            nc += consumer(
                left, rows, codes, np.ones(len(rows), np.uint8), codes[:, 0].astype(np.float32), spans
            )
            ns += len(rows)
        return dict(physical=ns, exposures=nc)

    res, pub, _ = apply.project(axes, np.zeros(12), None, None, workers=1, n=20, tile=tile, read=read)
    for role, x in axes.items():
        np.testing.assert_array_equal(pub[x.sid], x.sid)
        np.testing.assert_array_equal(res[role], np.r_[x.sid, x.sid[:2] + apply.early.VOCAB])


def test_validate_sorted_and_full_footprint():
    x = axis([1, 2, 7])
    x.sid[1] = 7
    with pytest.raises(ValueError, match="unaligned"):
        apply.Tiles(x, n=8, tile=4)
    with pytest.raises(ValueError, match="incomplete"):
        apply.project(
            {"a": axis([1, 2, 7])},
            np.zeros(12),
            None,
            None,
            workers=1,
            n=8,
            tile=4,
            read=lambda *args, **kwargs: dict(physical=3, exposures=5),
        )
