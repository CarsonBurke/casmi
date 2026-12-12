"""Freeze mixed product and generated ranks after physical projection and metric identity checks."""

from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_hazard as policy
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion_raw_hazard_price as price
from scripts.discovery import rel_completion_raw_lex as supply
from scripts.discovery.frontier_real import require

EFFECTS = "2eac6061e1d7e35d1b5b39a9c198e868532504c72797ef68eac78790d5fcccfb"
ROOT = price.ROOT
PRIOR = ("train", "p15")
ARMS = tuple(f"{reader}.{mode}.{rate}" for reader in price.ARMS for mode in policy.MODES for rate in PRIOR)
prior = price.physical.prior


def binding():
    return dict(
        effects=EFFECTS,
        code=grammar.digest(__file__),
        operator=grammar.digest(policy.__file__),
        policies=list(ARMS),
        oracle_inventory=False,
        allow_promotion=False,
    )


def identities(sid, index, words, skel, shared):
    """Assign catalogue precedence by resolved key, then collapse novel aliases per treatment."""
    active = index > 0
    resolution = []
    old, new = set(), set()
    for db, idx in zip(sid, index, strict=True):
        p = db[db >= 0]
        candidates = idx[idx > 0]
        query, novel = prior.law.ambiguous(p, shared[p], candidates, skel[candidates])
        old.update(query)
        new.update(novel)
        resolution.append((query, novel))
    print("ambiguous", len(old), len(new), flush=True)
    candidates = np.asarray(sorted(old), np.int32)
    known = dict(zip(candidates, prior.rank.witnesses(candidates), strict=True)) if len(candidates) else {}
    new = sorted(new)
    fresh = dict(
        zip(new, chem.metric_keys([words[k - 1].decode() for k in new], workers=grant()), strict=True)
    )
    aliases = np.where(active, index, -1).copy()
    for i, (queries, proposals) in enumerate(resolution):
        reserved = {known[s] for s in queries}
        seen = {}
        for p in proposals:
            key = fresh[p]
            rep = -1 if not key or key in reserved else seen.setdefault(key, p)
            aliases[i, index[i] == p] = rep
    return aliases, dict(
        indexed=len(known),
        novel=len(new),
        suppressed=int(((aliases < 0) & active).sum()),
        merged=int(((aliases != index) & (aliases >= 0)).sum()),
    )


def prices(controls, report, role, local, rates, delta, menu, skel, shared):
    m, catalogue, owners = controls[role]
    v, slots, names = price.physical.load(report["binding"]["inputs"], role)
    index = v.source.index
    sid = v.source.sid
    visible = index > 0
    require(
        grammar.sha(v.source.owners) == owners == report["reports"][role]["owners"]
        and grammar.sha(slots) == report["reports"][role]["slots"]
        and slots.shape == m.sid.shape
        and delta.shape[1:] == slots.shape
        and np.array_equal(sid[index[visible]], menu["slots"][slots[visible]]),
        "different physical addresses",
    )
    del v
    alias, audit = identities(m.sid, index, names, skel[sid], shared)
    db = np.where(m.valid[None], catalogue, -np.inf)
    generated = np.full((len(price.ARMS), len(policy.MODES), len(PRIOR), *slots.shape), -np.inf)
    for i, k in enumerate(local):
        if not visible[i].any():
            continue
        prev = logsumexp(rates["joint"][k])
        live = m.valid[i]
        for j in range(len(PRIOR)):
            writer = np.where(visible[i], rates["scores"][6 + j, slots[i]] - prev, -np.inf)
            for a in range(len(price.ARMS)):
                generated[a, :, j, i] = policy.compete(
                    db[a, i, live], m.scores[i, live], writer, delta[a, i], alias[i]
                )
    out = generated.reshape(len(ARMS), *slots.shape)
    require(not np.isfinite(out[:, alias < 0]).any(), "blocked key received a price")
    return dict(db=db, logits=out, slots=slots, sid=m.sid, alias=alias), audit


def issue():
    effects, report = price.load(EFFECTS)
    controls = price.controls()
    rates = prior.order.load(prior.RANKED)
    menu, _, _, ptr = prior.order.prices.load(prior.order.COSTS)
    skel = prior.ids.load(prior.SKELETON)
    shared = prior.rank.catalogue._read("skel")
    for key, pin in prior.rank.KEY_TABLES.items():
        require(prior.rank.catalogue.sha(prior.rank.catalogue.ISO / f"{key}.npy") == pin, "changed identity")
    start = 0
    result = {}
    decisions = {}
    for role in supply.ROLES:
        stop = start + len(controls[role][0].sid)
        before = perf_counter()
        parts, stats = prices(
            controls, report, role, np.arange(start, stop), rates, effects[role], menu, skel, shared
        )
        stats.update(time=perf_counter() - before)
        print(role, stats, flush=True)
        result[role] = stats
        decisions.update({f"{role}_{k}": v for k, v in parts.items()})
        start = stop
    require(start == len(ptr) - 1, "partial ranking")
    path = ROOT / "ordered.npz"
    with path.open("xb") as f:
        np.savez(f, **decisions)
    return dict(binding=binding(), sha=grammar.digest(path), reports=result)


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
