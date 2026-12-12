"""Identify every possible cross-bank equivalence on answer-free FIT geometry."""

import json
from pathlib import Path

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.structure.digests import DigestStore
from scripts.discovery import guided_fit_materialize as source
from scripts.discovery import rival_mask as blind
from scripts.discovery.refit_model_data import digest, require

ROOT = Path("data/tmp/discovery_guided_joint_20261212")
io = blind.io
H = "7102ff4f087b8360f44171cc10861432b0c6fa1e0c7c5be81beda64a6014cbba"
G = "e715e45a7bae04e7ed089ef489c7bb6afdf529aa60854a427883cc3e7cc7d516"


def public():
    m = blind.menus.load(blind.MENU)
    return m.sid.copy()


def active(name):
    if name == "H":
        a, _ = source.alias.read(H)
        d = source.render.draw.load(source.render.PIN)
    elif name == "G":
        ref = source.read("alias", G)
        a = io.load(source.ROOT / "alias.npz", ref["payload"])
        d, _ = source.draw.load(source.read("render", ref["render"])["draw"])
    else:
        raise ValueError(name)
    index = np.where(a.tokens[:, 16:] > 0, d.index, 0)
    return index, np.r_[np.uint64(0), d.sk][index], d.sid, a.words


def collisions(sid, old, new):
    h = np.zeros(new.shape, bool)
    db = np.zeros(sid.shape, bool)
    for i in range(0, len(new), 1024):
        s = slice(i, i + 1024)
        a = new[s]
        same = (a[:, :, None] == old[s, None, :]) & (a[:, :, None] != 0)
        db[s] = same.any(1)
        repeats = (a[:, :, None] == a[:, None, :]).sum(2) > 1
        h[s] = same.any(2) | (repeats & (a > 0))
    return np.unique(sid[db]), h


def load(pin):
    d = json.loads(checked(ROOT / "candidates.json", pin).read_bytes())
    require(
        d["program"] == digest(__file__)
        and d["h"] == H
        and d["g"] == G
        and d["menu"] == blind.MENU
        and not d["promotion"],
        "wrong sources",
    )
    return io.load(ROOT / "candidates.npz", d["payload"])


def run(scope):
    sid = public()
    hi, hs, hp, hw = active("H")
    gi, gs, gp, gw = active("G")
    require(
        np.array_equal(hp, gp)
        and np.array_equal(hp, sid[:, :16])
        and hi.shape == (len(sid), 12)
        and gi.shape == (len(sid), 16),
        "different sources",
    )
    ds = DigestStore()
    ds.check()
    old = np.where(sid >= 0, ds.skeleton[np.maximum(sid, 0)], 0)
    require(np.array_equal(old > 0, sid >= 0), "unknown DB skeleton")
    db, take = collisions(sid, old, np.column_stack((hs, gs)))
    h = np.unique(hi[take[:, :12]])
    g = np.unique(gi[take[:, 12:]])
    stats = dict(
        public=len(db), h=len(h), g=len(g), h_need=int((hw[h] == b"").sum()), g_need=int((gw[g] == b"").sum())
    )
    print(stats, flush=True)
    ROOT.mkdir(exist_ok=True)
    payload = io.save(ROOT / "candidates.npz", db=db, H=h, G=g, hi=hi, gi=gi)
    io.publish(
        ROOT / "candidates.json",
        scope,
        program=digest(__file__),
        menu=blind.MENU,
        h=H,
        g=G,
        stats=stats,
        payload=payload,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
