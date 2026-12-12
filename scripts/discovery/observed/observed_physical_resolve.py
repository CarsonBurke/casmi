"""Reconstruct complete K1 conditioned menus from three disjoint pair projections.

No drawing, channel assignment or ion match is recomputed. The returned
conditional tables share one dictionary of physical structures and distinguish
the original acquisition under .source.values from carrier-corrected .values.
Only virtual .hits and .hit_off carry valid incidence.
"""

from __future__ import annotations

import numpy as np

from scripts.discovery import (
    observed_bridge as bridge,
)
from scripts.discovery import (
    observed_bridge_channel as channel,
)
from scripts.discovery import (
    observed_bridge_channel_issue as initial,
)
from scripts.discovery import (
    observed_physical_extend as ext,
)
from scripts.discovery import (
    observed_physical_products as products,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery.refit_model_data import require

PIN = "d82b0c4c5bba49162d1862cbb00da2253899d8c399f280312f150568fc597b24"


def inverse(layer, start):
    live = layer.position >= 0
    ids = np.zeros(layer.source.index.shape, np.int32) - 1
    ids.ravel()[layer.position[live]] = np.flatnonzero(live) + start
    return ids


def addresses(layers, maps):
    base, extra, novel = layers
    old = inverse(base, 0)

    def append(layer, offset, mapping, earlier):
        audit = inverse(layer, offset)
        shared = np.take_along_axis(earlier, np.maximum(mapping, 0), axis=1)
        return np.where(mapping >= 0, shared, audit)

    full = append(extra, base.index.size, maps[0], old)
    third = append(novel, base.index.size + extra.index.size, maps[1], np.concatenate((full, old), axis=1))
    return dict(full=full, products=third)


def gather(take, parts):
    widths = np.concatenate([np.diff(p.hit_off) for p in parts])
    off = np.r_[np.int32(0), widths.cumsum(dtype=np.int32)]
    width = np.where(take >= 0, widths[take], 0)
    dest = np.r_[np.int32(0), width.cumsum(dtype=np.int32)]
    idx = np.arange(dest[-1]) + np.repeat(off[take] - dest[:-1], width)
    hits = np.concatenate([p.hits for p in parts])[idx]
    isotope = np.concatenate([p.isotope for p in parts])[idx]
    return dest, hits, isotope


def resolve(m, raw, take, layers):
    n, k = take.shape
    source = np.concatenate([v.sid[v.index].ravel() for v in layers])
    require(
        np.array_equal(take >= 0, m.sid >= 0)
        and np.array_equal(np.where(take >= 0, source[take], -1), m.sid),
        "different physical support",
    )

    def column(name):
        return np.concatenate([getattr(v, name) for v in layers])

    channels = column("channel")
    virtual_owner = column("owner")
    valid = take >= 0
    oldrow = take // k
    require(np.array_equal(virtual_owner[oldrow[valid]], np.nonzero(valid)[0]), "owner changed")
    # The first occurrence of each measured carrier defines its lexicographic
    # order. Repeated peaks with that carrier share its assignment.
    _, first, count = channel._axis(raw.values)
    choice = channels[oldrow[:, :, None], first[:, None, : int(count.max())]]
    owner, position, index, _ = channel._pack(raw.index, choice)
    live = position >= 0
    flat = np.where(live, take.ravel()[position], -1)
    row = np.where(live[:, 0], flat[:, 0] // k, np.searchsorted(layers[0].owner, owner))
    require(
        np.array_equal(virtual_owner[row], owner)
        and np.array_equal(channels[flat[live] // k], channels[row[np.nonzero(live)[0]]]),
        "mixed channel profile",
    )
    off, hits, isotope = gather(flat.ravel(), layers)
    v = channel.Conditional(
        raw,
        owner,
        position,
        index,
        column("values")[row],
        channels[row],
        column("heavy")[row],
        isotope,
        off,
        hits,
    )
    require(np.array_equal(v.restore(index), raw.index), "changed restoration")
    return v


def load(role):
    require(role in ext.ROLES, "development role only")
    previous = initial.load(role)
    old = previous.source
    early = ext.load(products.EXTENDED)[0][role]
    novel = products.load(PIN)[0][role]
    orders, doc = products.menus()
    q = orders[role]
    require(
        data.sha(old.owners) == doc["reports"][role]["owners"]
        and np.array_equal(old.sid[old.index], q["late"].sid),
        "different raw order",
    )
    layers = (previous, early[1], novel[1])
    mapping = addresses(layers, (early[0], novel[0]))
    sid = np.unique(np.r_[-1, q["full"].sid.ravel(), q["products"].sid.ravel()]).astype(np.int32)
    inv = ext.inventory(sid, [v.source for v in layers])
    out = {}
    for policy, take in mapping.items():
        m = q[policy]
        index = np.searchsorted(sid, m.sid).astype(np.int32)
        raw = bridge.Inputs(
            **vars(inv),
            index=index,
            values=old.values,
            hit_off=None,
            hits=None,
            role=role,
            owners=old.owners,
            policy=policy,
            sha256=PIN,
            menu=ext.EARLY if policy == "full" else products.PRODUCTS,
            scores=m.scores,
            native=m.native,
            groups=m.groups,
        )
        out[policy] = resolve(m, raw, take, layers)
    return out


if __name__ == "__main__":
    from casmi import usage

    with usage.Scope() as scope:
        for role in ext.ROLES:
            both = load(role)
            for p, v in both.items():
                print(role, p, len(v.sid), v.index.shape, len(v.hits), data.sha(v.index), data.sha(v.hits))
            del both, v
    print(usage.process(), scope.report())
