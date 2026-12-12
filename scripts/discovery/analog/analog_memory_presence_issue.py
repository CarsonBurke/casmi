"""Bind all prices before the exposed grading reader can be opened."""

from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import analog_memory_presence as policy
from scripts.discovery import analog_memory_presence as source
from scripts.discovery import inverse_writer as io
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "ded391d7473b7c2ae630eb44a2651c864b23cbe215ecc2a48cb97596774bb42b"
ROOT = source.ROOT
ARMS = source.ARMS
POLICIES = policy.POLICIES


def binding():
    return dict(
        priors=PIN,
        sources=source.binding(),
        policies=list(POLICIES),
        model=io.digest(policy.__file__),
        issuer=io.digest(__file__),
        promotion=False,
    )


def prepare(x):
    return policy.Inventory(x.prior, x.before, x.alias, x.index, x.gain, x.increment)


def projections(roster, x):
    for arm, db, delta in zip(ARMS, x.db, x.delta, strict=True):
        for name, price in roster.price(db, delta):
            yield arm, name, price


def check_old(roster, x, views, delta):
    gaps = {}
    reference = source.frozen.ARMS
    require(np.array_equal(views["owners"], x.owners), "different original owner")
    for name, z in roster.price(views["db"], delta):
        if name not in ("c", "w", "cw", "all", "split", "raw"):
            continue
        old = views["logits"][reference.index(name)]
        new = z[:, roster.w :]
        require(np.allclose(new, old, rtol=0, atol=1e-10), "invalid K2 restoration " + name)
        live = np.isfinite(old)
        gaps[name] = float(np.max(np.abs(new[live] - old[live]), initial=0))
    return gaps


def active(z):
    generated = z[:, 128:]
    top = generated.max(1) > z[:, :128].max(1)
    return dict(
        scores=io.sha(z),
        offers=int(np.isfinite(generated).sum()),
        first=int(top.sum()),
        route_first=np.bincount(generated[top].argmax(1) // 128, minlength=3).tolist(),
    )


def issue():
    t = perf_counter()
    proof = binding()
    c, h, w = source.cbase, source.hbase, source.wbase
    old = [k[0] for k in (c.price.load(c.EFFECTS), h.pricing.load(h.PRICES), w.shift.load(w.PIN))]
    reports = {}
    for (role, x), (control, views) in zip(
        source.load(PIN), source.frozen.load(source.layout.AUTHORITY), strict=True
    ):
        require(role == control, "bad panel")
        start = perf_counter()
        roster = prepare(x)
        old_effect = np.concatenate([v[role][c.price.ARMS.index("independent")] for v in old], axis=1)
        reference = check_old(roster, x, views, old_effect)
        ready = perf_counter()
        current = {key: {} for key in ARMS}
        for key, name, z in projections(roster, x):
            current[key][name] = active(z)
        eligible = roster.present
        reports[role] = dict(
            owners=io.sha(x.owners),
            reference=reference,
            pricing=current,
            taxed=int((roster.budget < -1e-10).sum()),
            measured=int(eligible.sum()),
            budget_mean=float(np.exp(roster.budget[eligible]).mean()),
            setup_s=ready - start,
            issue_s=perf_counter() - ready,
        )
        print(
            role,
            reports[role]["taxed"],
            reference,
            {k: v["first"] for k, v in current[ARMS[0]].items()},
            flush=True,
        )
    return dict(binding=proof, reports=reports, elapsed=perf_counter() - t)


def load(pin):
    doc = read_receipt(ROOT / "presence.json", pin)
    require(doc["binding"] == binding(), "changed source evidence")
    for role, x in source.load(PIN):
        control = doc["reports"][role]
        require(io.sha(x.owners) == control["owners"], "changed exposed roster")
        yield role, x, control["pricing"]


def read(x, control):
    roster = prepare(x)
    for arm, name, price in projections(roster, x):
        require(io.sha(price) == control[arm][name]["scores"], "unverified proposal")
        yield arm, name, price


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k not in ("reports", "binding")})
    io.stamp(ROOT / "presence.json", doc)
