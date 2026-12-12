"""Hold the calibrated prior and every sealed alias fixed while changing physical evidence."""

import numpy as np
from scipy.special import logsumexp

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import completion_hazard as policy
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import rel_completion_raw_hazard_rank as old
from scripts.discovery import rel_completion_raw_k2_price as price
from scripts.discovery.frontier_real import require

EFFECTS = "24ec386373b7e3b8724c457e626370453b4f601325c04ba2a888fe08f236a9e0"
ORDER = "527ee1c5858dcc2ed2989229547db26d7819ebdc37e9747740c60aa11dfd95dd"
ROOT = price.ROOT
PRIOR = old.PRIOR
ARMS = tuple(f"{reader}.{mode}.{rate}" for reader in price.ARMS for mode in policy.MODES for rate in PRIOR)


def binding():
    return dict(
        effects=EFFECTS,
        order=ORDER,
        direct=grammar.digest(direct.__file__),
        code=grammar.digest(__file__),
        operator=grammar.digest(policy.__file__),
        policies=list(ARMS),
        oracle_inventory=False,
        allow_promotion=False,
    )


def groups(menu, slots, local):
    """Recover physical formula through the emitted position, independent of labels."""
    live = slots >= 0
    req = np.searchsorted(menu["ptr"][1:], slots[live], side="right")
    require(np.array_equal(menu["owner"][req], local[np.nonzero(live)[0]]), "misrouted positions")
    out = np.full(slots.shape, -1, np.int32)
    out[live] = menu["group"][req]
    return out


def competition(m, catalogue, delta, alias, before):
    """Correct observed and generated cells using one shared evidence scale."""
    db = np.where(m.valid[None], catalogue, -np.inf)
    generated = np.full((len(catalogue), len(policy.MODES), *before.shape), -np.inf)
    for i, live in enumerate(m.valid):
        if not np.isfinite(before[:, i]).any():
            continue
        for j, writer in enumerate(before[:, i]):
            for a in range(len(catalogue)):
                generated[a, :, j, i] = policy.compete(
                    db[a, i, live], m.scores[i, live], writer, delta[a, i], alias[i]
                )
    out = generated.reshape(-1, *alias.shape)
    require(not np.isfinite(out[:, alias < 0]).any(), "blocked key received a price")
    return db, out


def references():
    """39213/14 used the direct product release, with its own publisher proof."""
    trial = price.observed_event.trial("path_reader_issue")
    output, menus, doc = direct.prices(trial, price.HAZARD, price.CONTROL)
    return {
        role: (
            menus[role]["products"],
            np.stack([output[role]["products"][arm] for arm in price.ARMS]),
            doc["reports"][role]["owners"],
        )
        for role in price.ROLES
    }


def issue():
    effects, report = price.load(EFFECTS)
    previous = old.load(ORDER)
    controls = references()
    rates = old.prior.order.load(old.prior.RANKED)
    menu, _, _, ptr = old.prior.order.prices.load(old.prior.order.COSTS)
    result = {}
    start = 0
    for role in price.ROLES:
        m, catalogue, owner = controls[role]
        slots = previous[role + "_slots"]
        alias = previous[role + "_alias"]
        stop = start + len(m.sid)
        local = np.arange(start, stop)
        require(
            grammar.sha(slots) == report["reports"][role]["slots"]
            and owner == report["reports"][role]["owners"]
            and np.array_equal(previous[role + "_sid"], m.sid)
            and np.array_equal(np.isfinite(previous[role + "_db"]), np.isfinite(catalogue) & m.valid[None])
            and not np.isfinite(previous[role + "_logits"][:, alias < 0]).any(),
            "different physical addresses",
        )
        group = groups(menu, slots, local)
        prior = logsumexp(rates["joint"][local], axis=1)
        before = np.where(slots >= 0, rates["scores"][6:8, slots] - prior[:, None], -np.inf)
        db, out = competition(m, catalogue, effects[role], alias, before)
        result.update(
            {
                role + "_" + k: v
                for k, v in dict(db=db, logits=out, slots=slots, sid=m.sid, alias=alias, group=group).items()
            }
        )
        start = stop
    require(start == len(ptr) - 1, "incomplete menu")
    path = ROOT / "ordered.npz"
    with path.open("xb") as f:
        np.savez(f, **result)
    return dict(binding=binding(), sha=grammar.digest(path))


def load(pin):
    doc = source.read_receipt(ROOT / "ordered.json", pin)
    require(doc["binding"] == binding(), "foreign reader decision")
    with np.load(checked(ROOT / "ordered.npz", doc["sha"]), allow_pickle=False) as f:
        return dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), usage=usage.process())
    print(doc)
    grammar.stamp(ROOT / "ordered.json", doc)
