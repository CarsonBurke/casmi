"""Seal measured-menu competition, including exact aliases and missing catalogue formulas."""

from time import perf_counter

import numpy as np
from scipy.special import logit

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import novel_competition as policy
from casmi.inverse.completion_raw_rank import PRIORS
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_physical_effect as shift
from scripts.discovery import rel_completion_raw_k2_rank as base
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "e8f30876273302c21edf6b307b0b2c8cd3fdbeb3a5fbb565e7312b0e8c4b2a87"
ROOT = shift.ROOT
projection = shift.projection
ROLES = projection.ROLES
ARMS = (*projection.ARMS, "preserve", "f15", "neutral", "raw")
catalogue = base.old.prior.rank.catalogue


def binding():
    return dict(
        corrections=PIN,
        arms=list(ARMS),
        priors=list(PRIORS),
        catalogue=catalogue.PINS["skel"],
        keys=base.old.prior.rank.KEY_TABLES,
        pricing=io.digest(policy.__file__),
        aliases=io.digest(base.old.__file__),
        reader=io.digest(base.__file__),
        operator=io.digest(__file__),
        allow_promotion=False,
        oracle_inventory=False,
    )


def controls(m, db, before, delta, alias, corrected, preserved):
    """Validate against the original single-candidate-set rule away from empty reference sets."""
    chosen = np.flatnonzero(m.valid.any(1))[::53]
    for i in chosen:
        live = m.valid[i]
        for a in range(len(before)):
            expected = base.policy.compete(db[i, live], m.scores[i, live], before[a, i], delta[i], alias[i])
            require(
                np.allclose(expected[0], preserved[a, i], rtol=0, atol=1e-10)
                and np.array_equal(expected[1], corrected[a, i]),
                "different control competition",
            )
    return len(chosen)


def run():
    refs = base.references()
    effects, receipt = shift.load(PIN)
    _, rows = projection.rank.load(projection.PIN)
    shared = catalogue._read("skel")
    for name, pin in base.old.prior.rank.KEY_TABLES.items():
        require(catalogue.sha(catalogue.ISO / f"{name}.npy") == pin, "changed metric evidence")
    result, reports = {}, {}
    first = 0
    for role in ROLES:
        t = perf_counter()
        m, catalog, owner = refs[role]
        h = projection.metadata(receipt["binding"]["projection"], role)
        slots, idx, sid = h["slots"], h["index"], h["sid"]
        pos = np.nonzero(slots >= 0)
        require(
            owner == io.sha(h["owners"]) == receipt["reports"][role]["owners"]
            and io.sha(slots) == receipt["reports"][role]["slots"]
            and np.array_equal(slots >= 0, idx > 0)
            and np.array_equal(np.searchsorted(rows["ptr"][1:], slots[pos], side="right"), first + pos[0])
            and np.array_equal(rows["slots"][slots[pos]], sid[idx[pos]]),
            "different physical positions",
        )
        sk = np.r_[np.uint64(0), rows["skeleton"][sid[1:]]]
        alias, stats = base.old.identities(m.sid, idx, h["names"], sk, shared)
        resolved = perf_counter()
        d = base.price.ARMS.index("independent")
        prior = np.where(m.valid, m.scores, -np.inf)
        db = np.where(m.valid, catalog[d], -np.inf)
        before = h["before"] + logit(PRIORS[0])
        delta = effects[role][d]
        old, free, preserve = policy.compete(prior, db, before, delta, alias)
        check = controls(m, db, before, delta, alias, free, preserve)
        k = projection.ARMS.index("pair")
        repeated = np.stack(
            [preserve[k], free[k] + (logit(PRIORS[1]) - logit(PRIORS[0])), free[k] - logit(PRIORS[0]), old[k]]
        )
        logits = np.concatenate([free, repeated], axis=0)
        require(
            len(logits) == len(ARMS) and not np.isfinite(logits[:, alias < 0]).any(),
            "unauthorized physical entry",
        )
        data = dict(
            owners=h["owners"],
            db=db,
            prior=prior,
            sid=m.sid,
            alias=alias,
            slots=slots,
            logits=logits,
            groups=h["group"],
            db_groups=m.groups,
        )
        result.update({role + "_" + name: v for name, v in data.items()})
        stats.update(
            owners=owner,
            resolve_s=resolved - t,
            price_s=perf_counter() - resolved,
            empty=int((~m.valid.any(1)).sum()),
            checked=check,
            supported=np.isfinite(logits).sum((1, 2)).tolist(),
        )
        print(role, stats, flush=True)
        reports[role] = stats
        first += len(slots)
    require(first == len(rows["ptr"]) - 1, "incomplete owner order")
    path = ROOT / "ordered.npz"
    with path.open("xb") as f:
        np.savez(f, **result)
    return dict(binding=binding(), reports=reports, sha=io.digest(path))


def load(pin):
    doc = read_receipt(ROOT / "ordered.json", pin)
    require(doc["binding"] == binding(), "changed policy")
    with np.load(checked(ROOT / "ordered.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(scope=scope.report(), process=usage.process())
    print(result["process"], result["scope"])
    io.stamp(ROOT / "ordered.json", result)
