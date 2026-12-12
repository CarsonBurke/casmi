"""Source geometry of ranked products, no truth access. W1 diagnostic uses different references."""

import hashlib
import json

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import guided_fit_rank as rank
from scripts.discovery import valence_guided
from scripts.discovery.refit_model_data import digest, require

PIN = "e4f71c9093e64a11bd2d2c0ce08804044fda253a8ee4de174243e74f42e73b4d"
ROOT = rank.ROOT
io = rank.io


def packed(ids):
    r = json.loads(checked(ROOT / "rank.json", PIN).read_bytes())
    proof = json.loads(checked(ROOT / "prices.json", r["prices"]).read_bytes())
    d = json.loads(checked(ROOT / "bits.json", proof["bits"]).read_bytes())
    require(ids.min() >= 0 and ids.max() < d["n"], "foreign product")
    h = hashlib.sha256()
    out = np.empty((len(ids), 256), np.uint8)
    buf = np.empty((65536, rank.ev.bits.WIDTH), np.uint8)
    with (ROOT / "bits.u8").open("rb") as f:
        for i in range(0, d["n"], len(buf)):
            block = buf[: d["n"] - i]
            require(f.readinto(block) == block.nbytes, "truncated byte stream")
            h.update(block)
            a, b = np.searchsorted(ids, [i, i + len(block)])
            out[a:b] = block[ids[a:b] - i, :256]
        require(not f.read(1) and h.hexdigest() == d["fingerprints"], "foreign byte stream")
    return out


def run(scope):
    x = rank.load(PIN)
    plan = rank.ev.p.geo.near.plan
    source = plan.blind.load(plan.PLAN)
    ids, back = np.unique(source.sid[:, :2].ravel(), return_inverse=True)
    ref = valence_guided.packed(plan.cat.ISO / "fp.npy", ids, plan.cat.PINS["fp"]).view(np.uint8)
    targets = np.unique(np.r_[x.control.ravel(), x.product.ravel()])
    bits = packed(targets[targets >= 0])
    stats = {}
    for name, z in (("native", x.control), ("coupled", x.product.reshape(-1, 8))):
        live = z >= 0
        rows, loc = np.nonzero(live)
        address = np.searchsorted(targets[targets >= 0], z[live])
        sim = np.empty(len(address), np.float32)
        for i in range(0, len(address), 32768):
            s = slice(i, i + 32768)
            a, b = ref[back[rows[s]]], bits[address[s]]
            sim[s] = np.bitwise_count(a & b).sum(1) / np.bitwise_count(a | b).sum(1)
        for kind, mask in (("first", loc == 0), ("all", loc >= 0), ("intact", rows % 2 == 0)):
            v = sim[mask]
            stats[name + "_" + kind] = dict(
                n=len(v),
                quantile=np.percentile(v, [10, 25, 50, 75, 90]).tolist(),
                identical=int((v == 1).sum()),
            )
    print(stats, flush=True)
    io.publish(ROOT / "similarity.json", scope, program=digest(__file__), rank=PIN, stats=stats)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
