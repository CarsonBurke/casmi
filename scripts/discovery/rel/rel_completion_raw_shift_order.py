"""One source competition for issued catalogue, completion and exchange positions."""

from time import perf_counter

import numpy as np
from scipy.special import logit

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import completion_hazard as law
from casmi.inverse.completion_raw_rank import PRIORS
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion_raw_k2_rank as base
from scripts.discovery import rel_completion_raw_shift_effect as pricing
from scripts.discovery import rel_completion_raw_shift_identity as inventory
from scripts.discovery.frontier_real import require

PRICES = "1dfc47b7da150579585dd326bcd22ea6a6c36e435b7c39f31c7d6451e38209e1"
SKELETON = "26a54391c15be83c8ab2a14b00ce13791fba43f0effe1c8856b01981b1ee338e"
PRIOR = "cd60390690ef57c1a3e931f895f5c7bb205f4550c9c341c8930e1b79cde908ad"
ROOT = pricing.ROOT
projection = pricing.projection
ROLES = projection.ROLES
ARMS = ("completion", "flat", "count", "volume", "contact", "preserve", "p15", "split", "separate")


def binding():
    return dict(
        code=grammar.digest(__file__),
        effects=PRICES,
        skeleton=SKELETON,
        prior=PRIOR,
        arms=list(ARMS),
        odds=list(PRIORS),
        operator=grammar.digest(law.__file__),
        oracle_inventory=False,
        allow_promotion=False,
    )


def resolve(role, prior, h, m, skel, old_sk, shared):
    v, slots, names = projection.k1.load(projection.k2.K1, role)
    require(np.array_equal(prior["slots"], slots), "inconsistent completion")
    old = v.source.index
    old_id = v.sid
    del v
    index = np.column_stack((old, np.where(h["index"], h["index"] + len(names), 0)))
    words = np.concatenate((names, h["names"]))
    sk = np.r_[np.uint64(0), old_sk[old_id[1:]], skel[h["sid"][1:]]]
    require(sk[1:].all() and np.array_equal((index[:, :128] > 0), slots >= 0), "missing skeleton")
    return base.old.identities(m.sid, index, words, sk, shared)


def price(m, catalogue, earlier, alias, new, physical):
    n, w = m.sid.shape
    require(
        w == 128
        and np.array_equal(earlier["sid"], m.sid)
        and np.array_equal(earlier["db"], np.where(m.valid[None], catalogue, -np.inf)),
        "different control",
    )
    novel = alias[:, w:]
    db, scores = base.competition(m, catalogue[:1], physical[:1], novel, new["before"] + logit(PRIORS[0]))
    previous = earlier["logits"][base.ARMS.index("independent.free.train")]
    out = np.full((len(ARMS), n, 2 * w), -np.inf)
    out[0, :, :w] = previous
    out[1:5, :, w:] = scores[4:]
    out[5, :, w:] = scores[3]
    out[6, :, w:] = scores[7] + logit(PRIORS[1]) - logit(PRIORS[0])
    # Recovery through two different proposal routes gets one price.
    for i in range(n):
        out[8, i] = law.distinct(np.r_[previous[i], scores[7, i]], alias[i])
    out[7] = out[8] - np.log(2.0)
    require(not np.isfinite(out[:, alias < 0]).any(), "unresolved alias with an active price")
    return dict(
        db=db[0],
        logits=out,
        alias=alias,
        sid=m.sid,
        groups=np.column_stack((earlier["group"], new["group"])),
        h=new["slots"],
        old=earlier["slots"],
    )


def issue():
    refs = base.references()
    fixed = base.load(PRIOR)
    effects, receipt = pricing.load(PRICES)
    physical_pin = receipt["binding"]["projection"]
    selected = inventory.load(SKELETON)
    earlier = base.old.prior
    old_sk = earlier.ids.load(earlier.SKELETON)
    shared = earlier.rank.catalogue._read("skel")
    for name, pin in earlier.rank.KEY_TABLES.items():
        require(
            earlier.rank.catalogue.sha(earlier.rank.catalogue.ISO / f"{name}.npy") == pin, "changed aliases"
        )
    decisions = {}
    reports = {}
    for role in ROLES:
        t = perf_counter()
        m, catalogue, owner = refs[role]
        old = {k.removeprefix(role + "_"): v for k, v in fixed.items() if k.startswith(role + "_")}
        h = projection.metadata(physical_pin, role)
        require(
            owner == grammar.sha(h["owners"]) == receipt["reports"][role]["owners"]
            and grammar.sha(h["slots"]) == receipt["reports"][role]["slots"],
            "wrong receiver order",
        )
        alias, stats = resolve(role, old, h, m, selected, old_sk, shared)
        resolved = perf_counter()
        out = price(m, catalogue, old, alias, h, effects[role])
        stats.update(
            resolve_s=resolved - t,
            issue_s=perf_counter() - resolved,
            owners=owner,
            distinct=np.isfinite(out["logits"]).sum((1, 2)).tolist(),
        )
        decisions.update({role + "_" + k: v for k, v in out.items()})
        reports[role] = stats
        print(role, stats, flush=True)
    path = ROOT / "ordered.npz"
    with path.open("xb") as f:
        np.savez(f, **decisions)
    return dict(binding=binding(), sha=grammar.digest(path), reports=reports)


def load(pin):
    doc = source.read_receipt(ROOT / "ordered.json", pin)
    require(doc["binding"] == binding(), "foreign order")
    with np.load(checked(ROOT / "ordered.npz", doc["sha"]), allow_pickle=False) as f:
        return dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), usage=usage.process())
    print(doc["usage"], doc["scope"])
    grammar.stamp(ROOT / "ordered.json", doc)
