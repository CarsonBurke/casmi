"""Skip metric-key work when identical generated certificates are the only possible overlap."""

import json

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.structure.digests import DigestStore
from scripts.discovery import guided_joint_candidates as plan
from scripts.discovery.refit_model_data import digest, require

ROOT = plan.ROOT
io = plan.io
source = plan.source
PIN = "2d3f6eccdcb01d0bfe535e4d07f268c66a87cf61c4af37718a6b3e23a1516573"


def load(pin):
    d = json.loads(checked(ROOT / "keys.json", pin).read_bytes())
    require(d["program"] == digest(__file__) and d["plan"] == PIN and not d["promotion"], "changed key plan")
    return io.load(ROOT / "keys.npz", d["payload"])


def run(scope):
    x = plan.load(PIN)
    sid = plan.public()
    ds = DigestStore()
    ds.check()
    old = np.where(sid >= 0, ds.skeleton[np.maximum(sid, 0)], 0)
    a = source.render.draw.load(source.render.PIN)
    b, _ = source.draw.load(source.read("render", source.read("alias", plan.G)["render"])["draw"])
    shared, ia, ib = np.intersect1d(a.keys, b.keys, return_indices=True)
    require(np.array_equal(np.diff(a.off)[ia], np.diff(b.off)[ib]), "digest conflict")

    def words(d, i):
        n = np.diff(d.off)[i]
        addr = np.repeat(d.off[i] - n.cumsum() + n, n) + np.arange(n.sum())
        return d.raw[addr]

    for j in range(0, len(ia), 8192):
        s = slice(j, j + 8192)
        require(np.array_equal(words(a, ia[s]), words(b, ib[s])), "unequal graphs")

    def join(name):
        return np.column_stack(
            [np.r_[np.uint64(0), getattr(d, name)][ix] for d, ix in ((a, x.hi), (b, x.gi))]
        )

    sk, key = join("sk"), join("keys")
    mask = np.zeros(sk.shape, bool)
    for j in range(0, len(sid), 1024):
        s = slice(j, j + 1024)
        dup = (sk[s, :, None] == sk[s, None, :]) & (key[s, :, None] != key[s, None, :])
        mask[s] = (sk[s] > 0) & (dup.any(2) | (sk[s, :, None] == old[s, None, :]).any(2))
    h = np.unique(x.hi[mask[:, :12]])
    g = np.unique(x.gi[mask[:, 12:]])
    require(np.isin(h, x.H).all() and np.isin(g, x.G).all(), "changed union")
    stats = dict(h=len(h), g=len(g), verified=len(shared))
    print(stats, flush=True)
    payload = io.save(ROOT / "keys.npz", db=x.db, H=h, G=g, key=key)
    io.publish(ROOT / "keys.json", scope, program=digest(__file__), plan=PIN, stats=stats, payload=payload)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
