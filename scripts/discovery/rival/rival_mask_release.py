"""Seal exact FIT-only outcomes after the independent physical and alias issues."""

import dataclasses

import numpy as np

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.structure.digests import DigestStore
from scripts.discovery import atom_menu_inputs as base
from scripts.discovery import fit_routes_target as target
from scripts.discovery import rival_mask_alias as alias
from scripts.discovery import rival_mask_physical as physical
from scripts.discovery import rival_mask_store as store
from scripts.discovery.refit_model_data import digest, require

ROOT = store.ROOT
blind = store.blind
PHYSICAL = "c266a1fb66d9e0db728114296646eccbd1046d46eef29b20bcb2e74803ca12eb"
ALIAS = "7102ff4f087b8360f44171cc10861432b0c6fa1e0c7c5be81beda64a6014cbba"


def inputs():
    geo = physical.load(PHYSICAL)
    a, raw = alias.read(ALIAS)
    require(raw == geo["render"], "different drawing axes")
    g = alias.render.read(raw, "render")
    d = alias.draw.load(alias.render.PIN)
    r, _ = alias.draw.rank.load(alias.draw.PIN)
    h = blind.io.load(ROOT / "graphs.npz", geo["graphs"]).index
    m = blind.menus.load(blind.MENU)
    require(
        np.array_equal(m.sid[:, :16], d.sid)
        and (d.sid >= 0).all()
        and not h[:, 12:].any()
        and np.array_equal(h[:, :12] > 0, a.tokens[:, 16:] > 0),
        "foreign source",
    )
    native = r.scores[:, :, :4].reshape(len(d.sid), 12)
    data = dict(
        owners=m.owners,
        _classes=a.tokens,
        _native=np.column_stack((m.native[:, :16], np.where(h[:, :12] > 0, native, 0))),
        _groups=np.column_stack((m.groups[:, :16], np.repeat(m.groups[:, :3], 4, axis=1))),
        _price=m.scores[:, :16].copy(),
    )
    require(np.isfinite(data["_native"]).all(), "unpriced graph")
    return geo, a, d, g, data


def label(a, d, g, data):
    m, y = base.fit()
    z = target.load(base.TARGET)
    require(
        np.array_equal(m.owners, data["owners"])
        and np.array_equal(m.price[:, :16], data["_price"].astype(np.float32))
        and np.array_equal(m.native[:, :16], data["_native"][:, :16]),
        "changed base menus",
    )
    rows, words = target.addresses(m.owners)
    ds = DigestStore()
    ds.check()
    skeleton = ds.skeleton[rows]
    require(skeleton.all() and (words != b"").all(), "absent true key")
    match = (np.r_[np.uint64(0), d.sk][d.index] == skeleton[:, None]) & (a.tokens[:, 16:] > 0)
    ids = np.unique(d.index[match])
    need = ids[a.words[ids] == b""]
    print("possible", len(ids), "extra", len(need), flush=True)
    counts = {}
    if len(need):
        a.words[need] = chem.MetricKeys().keys(alias.names(g, need), workers=grant(), chunk=16, counts=counts)
    require((a.words[ids] != b"").all(), "unresolved witness")
    generated = match & (a.words[d.index] == words[:, None])
    labels = np.column_stack((z.target[:, None] == np.arange(16), generated))
    bank = store.Bank(
        **data,
        _truth=labels,
        original=z.target.astype(np.int64),
        family=y.family,
        folds=y.folds,
        indexed=z.indexed,
        train=y.train,
        validation=y.validation,
        held=y.held,
    )
    return bank, dict(checked=len(ids), extra=len(need), counts=counts)


def validate(b):
    stats = []
    for k in range(16):
        view = b.view(k)
        y = b.target(k)
        a = b.original < 15
        if k:
            a = (b.original < 16) & (b.original != k - 1)
        require(
            np.array_equal(y < 15, a)
            and view.valid[:, :15].all()
            and not view.position[~view.valid].any()
            and (view.position[view.valid] % 144 < 140).all(),
            "changed assignment",
        )
        if k:
            require((view.position[:, :15] % 144 != k - 1).all(), "leaked omitted position")
        stats.append(
            dict(
                listed=int(a.sum()),
                generated=int(((y >= 15) & (y < 23)).sum()),
                active=int(view.valid[:, 15:].sum()),
            )
        )
    k = np.where(b.original < 15, b.original + 1, 0)
    v = b.view(k)
    t = b.target(k)
    valid = t < 23
    i = np.arange(len(t))
    j = np.minimum(t, 22)
    own = v.native[i, j]
    rivals = v.valid & (v.groups == v.groups[i, j, None]) & (np.arange(23) != t[:, None])
    beaten = own[:, None] > np.where(rivals, v.native, -np.inf)
    summary = {}
    for key, group in dict(
        withdrawn=b.original < 15,
        first=b.original == 0,
        miss=(b.original >= 15) & b.indexed,
        natural=~b.indexed,
    ).items():
        for suffix, mask in (("", group), ("_held", group & b.held)):
            ok = valid & mask
            summary[key + suffix] = dict(
                n=int(mask.sum()),
                hit=int(ok.sum()),
                versus_db=int((ok & beaten[:, :15].all(1)).sum()),
                versus_h=int((ok & beaten[:, 15:].all(1)).sum()),
                both=int((ok & beaten.all(1)).sum()),
            )
    print(summary, flush=True)
    return dict(views=stats, summary=summary)


def run(scope):
    geo, a, d, g, data = inputs()
    bank, labels = label(a, d, g, data)
    stats = validate(bank)
    payload = blind.io.save(
        ROOT / "bank.npz", **{f.name: getattr(bank, f.name) for f in dataclasses.fields(bank)}
    )
    blind.io.publish(
        ROOT / "release.json",
        scope,
        program=digest(__file__),
        adapter=digest(store.__file__),
        base=store.geometry.binding(),
        fit_only=True,
        evaluation=False,
        menu=blind.MENU,
        target=base.TARGET,
        physical=PHYSICAL,
        alias=ALIAS,
        bank=payload,
        checks=labels,
        stats=stats,
        **{k: geo[k] for k in ("graphs", "bridges", "pairs", "render", "drawings")},
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
