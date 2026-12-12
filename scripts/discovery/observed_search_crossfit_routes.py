"""Authenticate incremental owner/formula pricing on the measured FIT routes.

load(data, pin) returns one excluded-family products-only increment per physical
route. The same absolute log score applies to every structure of that route.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from scripts.discovery import fit_routes
from scripts.discovery import observed_search_crossfit as cf
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

FIT = "61ed0367be05f2a825313d6763c30cb9dd2ee694b518fe21d994e69dd23a8d38"
ROOT = cf.ROOT / "orders"
SCOPE = "casmi.discovery.crossfit.extended.v1"


def binding():
    return dict(
        schema=SCOPE,
        fit=FIT,
        fit_code=cf.proof(),
        routes=fit_routes.binding(),
        adapter=data.digest(__file__),
        allow_promotion=False,
    )


def columns():
    """Read authenticated axes and contexts only. No fit targets."""
    root, doc = cf.issued.receipt("fit")

    def read(name, dtype):
        path = root / name
        require(data.digest(path) == doc["files"][name], "different FIT inputs")
        return np.memmap(path, mode="r", dtype=dtype)

    return SimpleNamespace(
        counts=read("counts", "<i4"),
        group=read("group", "<i4"),
        visible=read("visible", "<i4"),
        evidence=read("evidence", "<f4"),
        context=read("context", "<f4").reshape(-1, 10),
    )


def coordinates(x):
    return {
        k: data.sha(np.asarray(v))
        for k, v in dict(
            owners=x.owners,
            rows=x.rows,
            group=x.routes.group,
            owner=x.routes.owner,
            visible=x.routes.visible,
            banned=x.banned,
            evidence=x.routes.evidence,
            channels=x.routes.channels,
        ).items()
    }


def subset(new, old):
    """Transfer prior complete owners only when every physical route is unchanged."""
    at = np.searchsorted(new.rows, old.rows)
    require(
        (at < len(new.rows)).all()
        and np.array_equal(new.rows[at], old.rows)
        and np.array_equal(new.owners[at], old.owners)
        and np.array_equal(new.banned, old.banned),
        "not a nested FIT extension",
    )
    covered = np.zeros(len(new.rows), bool)
    covered[at] = True
    copy = covered[new.routes.owner]
    require(
        np.array_equal(new.routes.owner[copy], at[old.routes.owner])
        and all(
            np.array_equal(getattr(new.routes, k)[copy], getattr(old.routes, k))
            for k in ("group", "visible", "channels", "evidence")
        ),
        "changed older inventory",
    )
    return covered


def known(x, current, public):
    """Return positions of declared roots in the original OOF increment array."""
    r = x.routes
    fresh = ~current[r.owner]
    addresses = np.flatnonzero(fresh & r.declared)
    q = x.rows[~current]
    counts = public.counts[q].astype(np.int64)
    first = np.r_[0, public.counts.cumsum()][q]
    slots = np.arange(counts.sum()) + np.repeat(first - (counts.cumsum() - counts), counts)
    require(
        len(slots) == len(addresses)
        and np.array_equal(x.rows[r.owner[addresses]], np.repeat(q, counts))
        and np.array_equal(r.group[addresses], public.group[slots])
        and np.array_equal(r.visible[addresses], public.visible[slots])
        and np.array_equal(r.evidence[addresses].astype(np.float32), public.evidence[slots]),
        "declared roots do not match authenticated FIT rows",
    )
    return addresses, slots, np.flatnonzero(fresh & ~r.declared)


def receipt(pin):
    require(
        isinstance(pin, str) and len(pin) == 64 and all(c in "0123456789abcdef" for c in pin),
        "invalid price pin",
    )
    root = ROOT / pin
    path = root / "receipt.json"
    require(
        root.resolve() == root.absolute() and not path.is_symlink() and data.digest(path) == pin,
        "wrong OOF receipt",
    )
    doc = json.loads(path.read_bytes())
    require(doc["binding"] == binding(), "different physical price policy")
    return doc, root


def load(table, pin):
    doc, root = receipt(pin)
    path = root / "products.npy"
    require(
        table.sha256 == doc["input"]
        and doc["axes"] == coordinates(table)
        and not path.is_symlink()
        and data.digest(path) == doc["sha256"],
        "wrong measured training projection or prices",
    )
    result = np.load(path, allow_pickle=False, mmap_mode="r")
    require(
        result.dtype == np.float32 and result.shape == table.routes.owner.shape and np.isfinite(result).all(),
        "incomplete price tape",
    )
    return result


def previous(table, pin, grid):
    if pin is None:
        return np.zeros(len(table.rows), bool), None
    doc, _ = receipt(pin)
    old = fit_routes.load(doc["input"], grid)
    return subset(table, old), load(old, pin)
