"""Reuse compiled circuit fragments when the ordered graph is identical."""

import json

import numpy as np

from casmi import usage
from scripts.discovery import cluster_build as build
from scripts.discovery import cluster_held as held
from scripts.discovery import cluster_release as release

PIN = "45df6ea1ffa421aabe99dc5f02e241870345a19683b7628e0138d6514a382891"


def keys(x):
    src, dst, order = map(memoryview, (x.src, x.dst, x.order))
    for j in range(len(x.position)):
        a, b = x.atom_off[j : j + 2]
        i, k = x.bond_off[j : j + 2]
        yield bytes(order[a:b]), bytes(src[i:k]), bytes(dst[i:k])


def subset(x, idx):
    keep = np.zeros(len(x.position), bool)
    keep[idx] = True

    def project(off):
        n = np.diff(off)
        return np.r_[np.int32(0), np.cumsum(n[idx], dtype=np.int32)], np.repeat(keep, n)

    a, am = project(x.atom_off)
    b, bm = project(x.bond_off)
    return type(x)(x.position[idx], a, b, x.src[bm], x.dst[bm], x.order[am], x.width[idx])


def main():
    path = build.ROOT / "release.json"
    assert build.digest(path) == PIN and json.loads(path.read_bytes())["binding"] == release.binding()
    proof = dict(parent=PIN, held=held.PIN, builder=build.digest(__file__))
    with usage.Scope() as scope:
        x = held.load()
        assert max(x.width) <= 3
        db = {}
        roles = build.order.ROLES
        for role in roles:
            data = build.order.load(role)
            for j, key in enumerate(keys(data)):
                if data.width[j] <= 3:
                    db.setdefault(key, (roles.index(role), j))
        fresh = []
        loc = []
        for j, key in enumerate(keys(x)):
            if key not in db:
                db[key] = len(roles), len(fresh)
                fresh.append(j)
            loc.append(db[key])
        sub = subset(x, np.array(fresh))
        chosen = np.zeros(len(loc), bool)
        chosen[fresh] = True
        assert list(keys(sub)) == [k for j, k in enumerate(keys(x)) if chosen[j]]
        index = build.ROOT / "held_index.npy"
        np.save(index, np.array(loc, np.int32))
        blocks = [build.batch("held", sub, i, proof) for i in range(0, len(fresh), build.BLOCK)]
        print(np.bincount(np.array(loc)[:, 0]), len(fresh), np.max([b["quantiles"][-1] for b in blocks], 0))
    target = build.ROOT / "held.json"
    with target.open("x") as f:
        json.dump(
            dict(
                binding=proof,
                index=build.digest(index),
                blocks=blocks,
                scope=scope.report(),
                process=usage.process(),
            ),
            f,
        )
    print(build.digest(target), scope.report(), usage.process())


if __name__ == "__main__":
    main()
