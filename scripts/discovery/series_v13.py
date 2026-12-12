"""Precommit exact graph agreement and position-preserving historical permutations."""

import json
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import series_products as products
from scripts.discovery import valence_guided_v13 as matching

io = products.io
ROOT = products.ROOT
PIN = "27b4a41837ca7c43f15d5fa901e5835e96ebc4402a7bf2c9f4a365c8f95e0554"


def prepare():
    receipt = json.loads(checked(ROOT / "products.json", PIN).read_bytes())
    io.require(
        receipt["offers"] == products.PIN
        and receipt["program"] == io.digest(products.__file__)
        and receipt["arms"] == list(products.ARMS),
        "foreign assembly",
    )
    _, offers = products.offers()
    panel = products.issue.inputs.raw("history")
    io.require(
        receipt["axes"] == offers["axes"] and panel.sha256 == receipt["axes"]["history"],
        "wrong measured axis",
    )
    x = io.load(ROOT / "products.npz", receipt["payload"])
    valid = x.idx[:, : len(panel)] >= 0
    arm, q, _ = np.nonzero(valid)
    key = (q.astype(np.int64) << 32) + x.idx[:, : len(panel)][valid]
    key, back = np.unique(key, return_inverse=True)
    table = SimpleNamespace(owner=key >> 32, slots=key & 0xFFFFFFFF, digest=x.digest, off=x.off)
    votes = np.zeros((len(key), 2), np.int32)
    np.add.at(votes, (back.ravel(), arm), 1)
    return panel.ids, table, x.raw, votes


def issue(owner, base, tie, hyp, votes):
    old = np.lexsort((tie, -base, owner))
    yield "v13", old

    def permute(score):
        changed = old.copy()
        live = old[hyp[old]]
        changed[hyp[old]] = live[np.lexsort((-score[live], owner[live]))]
        return changed

    log = np.log1p(votes[:, 0])
    for scale in (0.25, 0.75, 1.5):
        yield f"fixed_{scale}", permute(base + scale * log)
    yield "binary", permute(base + 0.5 * (log > 0))
    yield "standalone", permute(log)
    yield "exchange", permute(base + 0.75 * np.log1p(votes[:, 1]))
    yield "uncensored", np.lexsort((tie, -(base + 0.75 * log), owner))


def run(scope):
    ids, table, words, votes = prepare()
    m = matching.menu.w1()
    owners, rows, drawings, loc, _ = matching.menu.literal(("member", "written", "score"))
    io.require(
        np.array_equal(owners, ids)
        and np.array_equal(owners, m.owners)
        and np.array_equal(m.sid[loc], drawings),
        "wrong recipient",
    )
    owner = loc[0]
    hyp = ~(rows["member"] & ~rows["written"]).to_numpy()
    idx, report = matching.resolve(m, loc, np.ones(len(owner), bool), table, words)
    actual = np.where((idx >= 0)[:, None], votes[idx], 0)
    base = rows["score"].to_numpy().astype(float)
    tie = rows["ik14"].to_numpy().astype("S14")
    orders = {}
    for name, pos in issue(owner, base, tie, hyp, actual):
        if name != "v13":
            old = orders["v13"]
            io.require(np.array_equal(owner[pos], owner[old]), "wrong owner")
            if name != "uncensored":
                io.require(
                    np.array_equal(hyp[pos], hyp[old]) and np.array_equal(pos[~hyp[pos]], old[~hyp[old]]),
                    "crossed member",
                )
        orders[name] = pos.astype(np.int32)
    print(report, flush=True)
    payload = io.save(ROOT / "v13.npz", votes=actual, hyp=hyp, **orders)
    io.publish(
        ROOT / "v13.json",
        scope,
        payload=payload,
        report=report,
        program=io.digest(__file__),
        issuer=PIN,
        order=list(orders),
        owners=io.sha(owners),
        owner=io.sha(owner),
        tie=io.sha(tie),
        score=io.sha(base),
        physical=matching.store.PINS["w1"],
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
