"""Freeze inventory evidence from unrelated nominal masses before reading outcomes."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import chem, usage
from casmi.eval.transfer import checked
from scripts.discovery import atom_literal_issue as literals
from scripts.discovery import atom_measurement_release as physical
from scripts.discovery import inventory_sim as sim
from scripts.discovery import source_selection_grade as old
from scripts.discovery.refit_model_data import digest, require, sha

model = sim.model
ROOT = model.ROOT
raw = model.build.prior
io = raw.io
SIM = "a085edda5238f8f42e83c126f4237aa3d5ca94353f7c4b402ea1673a7cbd2059"
STRATA = (
    "752c96a472e43b5daee72b6cf0229421029499a476e0d2ce6fdb890179c6cf47",
    "325863460ed024dbd708fd0ce009f159288530eb2e9c242dd8b8b4df5ff23f31",
)
ARMS = ("conditional", "double", "absolute", "static", "shuffle", "natural")


def backgrounds(mask):
    if not mask:
        return model.background()
    grid = model.observed_search.catalogue()
    root = model.observed_search.CATALOGUE
    rows, start = [
        np.load(checked(root / f"strata_{k}.npy", pin), mmap_mode="r")
        for k, pin in zip(("rows", "start"), STRATA, strict=True)
    ]
    blocked, _ = raw.pub.mask_rows()
    out = []
    for j, (name, pins) in enumerate(model.BG.items()):
        group, off = [
            np.load(checked(root / f"strata_{k}_{name}.npy", pin), mmap_mode="r")
            for k, pin in zip(("group", "off"), pins, strict=True)
        ]
        ids = rows[start[j] : start[j + 1]]
        require(off[-1] == len(ids), "bad stratum")
        pos = np.searchsorted(ids, blocked)
        removed = pos[(pos < len(ids)) & (ids[pos.clip(max=len(ids) - 1)] == blocked)]
        n = np.diff(off)
        np.add.at(n, np.searchsorted(off, removed, side="right") - 1, -1)
        require((n >= 0).all(), "mask underflow")
        mass = grid.mass[group]
        keep = (mass >= model.LO) & (mass <= model.HI) & (n > 0)
        out.append((mass[keep], n[keep] / n[keep].sum()))
    return out


def inputs(name):
    frame = raw.axes(name)
    if name == "w1":
        x = physical.load("history")
        owners, slots, _, _ = raw.archive.axes()
        require(
            np.array_equal(owners, x.owners)
            and slots.select("qid", "ik14").equals(frame.select("qid", "ik14")),
            "owner order drift",
        )
        axis = slots["owner"].to_numpy()
    else:
        doc = model.read_receipt(literals.data.ROOT / "inputs.json", literals.INPUT)
        x = io.load(literals.data.ROOT / (name + ".npz"), doc["files"][name])
        axis = x.owner
        require(np.array_equal(x.owners[axis], frame["qid"].to_numpy()), "slot order drift")
    adduct = [chem.parse_adduct(k) for k in model.observed_search.inverse_live.adducts()]
    mass = np.array(
        [
            adduct[i].neutral_mass(v) if adduct[i] is not None else np.nan
            for i, v in zip(x.adduct, x.pmz, strict=True)
        ]
    )
    neutral = np.array(
        [
            np.nanmedian(mass[a:b]) if b > a else np.nan
            for a, b in zip(x.owner_offsets[:-1], x.owner_offsets[1:], strict=True)
        ]
    )
    return frame, axis, neutral


def posterior(query, mass, density, fake, background):
    active = (query >= model.LO) & (query <= model.HI) & (np.abs(query - np.rint(query)) <= 0.48)
    m = query[active]
    fold = model.split(m)
    sensor = model.Instrument.build(mass, density, background)
    lik = sensor.likelihood(m)
    pi, static = model.estimate(lik, fold, sensor.training)
    p = pi[fold]
    null = model.Instrument.build(mass, fake, [])
    likelihood = np.column_stack([null.likelihood(m)[:, :-1], lik[:, -3:]])
    training = np.column_stack([null.training[:, :-1], sensor.training[:, -3:]])
    q, _ = model.estimate(likelihood, fold, training)
    test = 1 - sensor.training[fold]
    ll = np.log((lik * p).sum(1) / (lik @ static) * (test @ static) / (test * p).sum(1))
    which = np.zeros(len(query), np.int64)
    which[active] = fold
    return (
        active,
        which,
        static[:-3],
        pi[:, :-3],
        q[:, :-3],
        dict(n=len(query), used=len(m), mix=p.mean(0).tolist(), log=float(ll.mean()), folds=pi.tolist()),
    )


def prices(frame, owner, neutral, active, universe):
    word, mass, density, fake, bg = universe
    valid, fold, prior, pi, null, report = posterior(neutral, mass, density, fake, bg)
    order = word.argsort()
    keys = frame["ik14"].to_numpy().astype("S14")
    loc = order[np.searchsorted(word[order], keys).clip(max=len(order) - 1)]
    selected = active & valid[owner] & (keys == word[loc])
    ix = loc[selected]
    who = fold[owner[selected]]

    def price(d, p):
        score = np.zeros(len(keys))
        score[selected] = np.log1p(len(word) * np.sum(d[ix] * p, axis=1))
        return score

    fixed = price(density, prior)
    inferred = price(density, pi[who])
    shuffled = price(fake, null[who]) - price(fake, prior)
    change = inferred - fixed
    report.update(
        slots=int(selected.sum()),
        owners=len(np.unique(owner[selected])),
        active=int(active.sum()),
        axis=raw.binding(frame),
        neutral=sha(neutral),
    )
    return dict(
        conditional=0.5 * change,
        double=change,
        absolute=0.5 * inferred,
        static=0.5 * fixed,
        shuffle=0.5 * shuffled,
    ), report


def main(scope):
    doc = json.loads(checked(ROOT / "simulation.json", SIM).read_bytes())
    require(
        doc["model"] == digest(model.__file__) and doc["program"] == digest(sim.__file__),
        "changed instrument",
    )
    frame, member, names = model.inventory()
    require(names == doc["names"], "different sources")
    words = frame["ik14"].to_numpy().astype("S14")
    mass = frame["mono"].to_numpy()
    bins = frame["synonyms"].to_numpy() >= 20
    banned = old.issue.mask(raw.index())
    reports = {}
    for masked, panels in ((True, ("w1",)), (False, ("h1", "np500"))):
        keep = ~np.isin(words, banned) if masked else np.ones(len(words), bool)
        D = model.frequencies(member[keep], bins[keep])
        null = sim.shuffled(D, 2 * (mass[keep] // 100) + bins[keep], np.random.default_rng(73097))
        universe = words[keep], mass[keep], D, null, backgrounds(masked)
        for name in panels:
            parent, proof = old.release(name)
            require(sha(banned) == proof["block"], "mask drift")
            frame, axis, neutral = inputs(name)
            scores, report = prices(frame, axis, neutral, parent.active, universe)
            scores["natural"] = parent.natural
            require(
                report["axis"] == proof["axes"][name]
                and all(np.isfinite(v).all() and not v[~parent.active].any() for v in scores.values()),
                "crossed candidate",
            )
            report["payload"] = io.save(ROOT / (name + ".npz"), active=parent.active, **scores)
            reports[name] = report
            print(name, report["used"], report["slots"], report["log"], report["mix"], flush=True)
    io.publish(
        ROOT / "issue.json",
        scope,
        program=digest(__file__),
        parent=SIM,
        control=old.PIN,
        arms=ARMS,
        issues=reports,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        main(scope)
