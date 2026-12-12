"""Join metric answers after sealing ranked, rendered and independently deduplicated offers."""

import argparse
import dataclasses
import json

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import guided_fit_materialize as source
from scripts.discovery import guided_fit_store as store
from scripts.discovery import rival_mask_release as labels
from scripts.discovery.refit_model_data import digest, require

ROOT = store.ROOT
io = store.io
geo = source.draw.p.geo


def validate(b):
    i = np.arange(len(b.owners))
    for k in range(16):
        view = b.view(k)
        y = b.target(k)
        db = (b.original < 15) if not k else (b.original < 16) & (b.original != k - 1)
        slot = view.position[:, 15:] % 144 - 128
        require(
            np.array_equal(y < 15, db)
            and view.valid[:, :15].all()
            and not view.position[~view.valid].any()
            and ((slot[view.valid[:, 15:]] // 8) == int(k == 1)).all(),
            "invalid intervention",
        )
    k = np.where(b.original < 15, b.original + 1, 0)
    v = b.view(k)
    y = b.target(k)
    live = y < 23
    j = np.minimum(y, 22)
    rival = v.valid & (v.groups == v.groups[i, j, None]) & (np.arange(23) != y[:, None])
    win = v.native[i, j, None] > np.where(rival, v.native, -np.inf)
    out = {}
    for key, mask in dict(
        withdrawn=b.original < 15,
        first=b.original == 0,
        other=(b.original > 0) & (b.original < 15),
        miss=(b.original >= 15) & b.indexed,
        natural=~b.indexed,
    ).items():
        for suffix, take in (("", mask), ("_held", mask & b.held)):
            hit = take & live
            out[key + suffix] = dict(
                n=int(take.sum()),
                hit=int(hit.sum()),
                db=int((hit & win[:, :15].all(1)).sum()),
                generated=int((hit & win[:, 15:].all(1)).sum()),
                both=int((hit & win.all(1)).sum()),
                same_anchor=int(
                    (
                        take
                        & (b.original < 15)
                        & (b._groups[i, np.minimum(b.original, 14)] == v.groups[:, 0])
                    ).sum()
                ),
            )
    u = b.view()
    pressure = np.where(u.valid[:, 15:], u.native[:, 15:], -np.inf).max(1) > np.where(
        u.groups[:, :15] == u.groups[:, :1], u.native[:, :15], -np.inf
    ).max(1)
    out["pressure"] = dict(
        valid=int(u.valid[:, 15:].sum()), first=int(pressure.sum()), held=int((pressure & b.held).sum())
    )
    print(out, flush=True)
    return out


def run(scope, physical, alias):
    geometry = source.read("physical", physical)
    a = source.read("alias", alias)
    require(a["render"] == geometry["render"], "changed rendering")
    render = source.read("render", a["render"])
    d, rank = source.draw.load(render["draw"])
    g = io.load(ROOT / "render.npz", render["payload"])
    tokens = io.load(ROOT / "alias.npz", a["payload"])
    h = io.load(ROOT / "graphs.npz", geometry["graphs"]).index
    r = source.draw.rank.load(rank)
    m = store.blind.menus.load(store.blind.MENU)
    require(
        np.array_equal(d.sid, m.sid[:, :16])
        and np.array_equal(h > 0, tokens.tokens[:, 16:] > 0)
        and np.isfinite(r.native).all(),
        "different slots",
    )
    data = dict(
        owners=m.owners,
        _classes=tokens.tokens,
        _native=np.column_stack((m.native[:, :16], np.where(h > 0, r.native, 0))),
        _groups=np.column_stack((m.groups[:, :16], np.repeat(m.groups[:, :2], 8, axis=1))),
        _price=m.scores[:, :16].copy(),
    )
    del m
    doc = json.loads(checked(ROOT / "geometry.json", source.draw.p.PIN).read_bytes())
    sim = io.load(ROOT / "geometry.npz", doc["payload"]).similarity.reshape(len(h), 2, 12)
    eq = r.equation.reshape(len(h), 2, 8)
    actual = np.take_along_axis(sim, np.maximum(eq, 0), axis=2).reshape(h.shape)
    require(
        (actual[h > 0] >= 0).all() and (r.equation[h > 0] >= 0).all() and (r.witness[h > 0] > 0).all(),
        "bad witness",
    )
    base, checks = labels.label(tokens, d, g, data)
    bank = store.Bank(
        **{f.name: getattr(base, f.name) for f in dataclasses.fields(base)},
        _equation=r.equation,
        _similarity=actual,
        _witness=r.witness,
        _combined=r.combined,
        _evidence=r.evidence,
    )
    stats = validate(bank)
    payload = io.save(ROOT / "bank.npz", **{f.name: getattr(bank, f.name) for f in dataclasses.fields(bank)})
    io.publish(
        ROOT / "release.json",
        scope,
        program=digest(__file__),
        adapter=digest(store.__file__),
        inherited=digest(store.original.__file__),
        base=store.geometry.binding(),
        fit_only=True,
        evaluation=False,
        menu=store.blind.MENU,
        target=labels.base.TARGET,
        physical=physical,
        alias=alias,
        bank=payload,
        checks=checks,
        stats=stats,
        render_payload=render["payload"],
        rank=rank,
        **{k: geometry[k] for k in ("graphs", "bridges", "pairs", "render", "drawings")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("physical")
    parser.add_argument("alias")
    args = parser.parse_args()
    with usage.Scope() as scope:
        run(scope, args.physical, args.alias)
