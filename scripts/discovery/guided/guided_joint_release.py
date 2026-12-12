"""Join frozen FIT-only labels to already resolved cross-source identities."""

from dataclasses import fields

import numpy as np

from casmi import usage
from scripts.discovery import guided_joint_alias as alias
from scripts.discovery import guided_joint_store as store
from scripts.discovery.refit_model_data import digest, require

ROOT = store.ROOT
PIN = "31b98ead1f24ee6d613b00b69418fb27d633a5c1583e2683f06a2b6564ba766d"


def validate(b):
    y = b.original
    row = np.arange(len(y))
    require(
        b.train.sum() == 61952
        and b.validation.sum() == 4008
        and np.array_equal(b.train | b.validation, y < 128),
        "inherited support changed",
    )
    for j in range(28):
        token = b._classes[:, j]
        old = (token > 0) & (token <= 128)
        require(np.array_equal(b._truth[old, j], y[old] == token[old] - 1), "DB alias conflict")
        equal = (token[:, None] == b._classes[:, :j]) & (token[:, None] > 0)
        require(not np.any(equal & (b._truth[:, j, None] != b._truth[:, :j])), "changed generated class")
    counts = []
    for k in range(16):
        v = b.view(k)
        db = (y < 128) & (y != k - 1)
        expected = np.where(db, y - ((k > 0) & (y >= k)), 144)
        live = v.target < 144
        require(
            np.array_equal(v.target < 128, db)
            and np.array_equal(v.target[db], expected[db])
            and np.array_equal(v.target, b.target(k))
            and v.valid[row[live], v.target[live]].all()
            and np.array_equal(v.valid[:, :128].sum(1), b._count.astype(int) - int(k > 0))
            and (v.position[~v.valid] == -1).all()
            and ((v.position[:, 128:136] % 160 < 140) | ~v.valid[:, 128:136]).all()
            and ((v.position[:, 136:] % 160 >= 144) | ~v.valid[:, 136:]).all(),
            "bad intervention",
        )
        counts.append(
            dict(
                k=k,
                slots=int(v.valid.sum()),
                h=int(v.valid[:, 128:136].sum()),
                g=int(v.valid[:, 136:].sum()),
                payable=int(live.sum()),
            )
        )
        del v
    target = b.target(np.where(y < 15, y + 1, 0))
    stats = {}
    for name, mask in dict(
        withdrawn=y < 15, leader=y == 0, natural=~b.indexed, miss=(y == 128) & b.indexed, intact=y == 128
    ).items():
        for suffix, take in (("", mask), ("_held", b.held & mask)):
            stats[name + suffix] = dict(
                n=int(take.sum()),
                hit=int(((target < 144) & take).sum()),
                h=int(((target >= 128) & (target < 136) & take).sum()),
                g=int(((target >= 136) & (target < 144) & take).sum()),
            )
    print(counts[0], counts[1], stats, flush=True)
    require(stats["withdrawn"]["hit"] == 9236 and stats["natural"]["hit"] == 133, "recovery union changed")
    return counts, stats


def issue(scope):
    x = alias.load(PIN)
    h = store.guided.original.load(store.H)
    g = store.guided.load(store.G)
    common = ("owners", "family", "folds", "train", "validation", "held", "original", "indexed")
    require(all(np.array_equal(getattr(h, k), getattr(g, k)) for k in common), "crossed owners")
    active = np.column_stack((h._classes[:, 16:], g._classes[:, 16:])) > 0
    require(np.array_equal(active, x.token > 0), "eligibility changed")
    native = np.column_stack((h._native[:, 16:], g._native[:, 16:]))
    tie = np.argsort(np.argsort(-native, axis=1, kind="stable"), axis=1).astype(np.uint8)
    b = store.Bank(
        **{k: getattr(h, k) for k in common},
        _count=x.count,
        _classes=x.token,
        _tie=tie,
        _truth=np.column_stack((h._truth[:, 16:], g._truth[:, 16:])),
    )
    counts, stats = validate(b)
    payload = alias.io.save(ROOT / "bank.npz", **{f.name: getattr(b, f.name) for f in fields(b)})
    alias.io.publish(
        ROOT / "release.json",
        scope,
        program=digest(__file__),
        adapter=digest(store.__file__),
        aliases=PIN,
        H=store.H,
        G=store.G,
        fit_only=True,
        menu=store.guided.blind.MENU,
        stride=store.STRIDE,
        width=store.WIDTH,
        bank=payload,
        counts=counts,
        stats=stats,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
