"""Historical cross-projection judge. The scorer never sees the answer or roster."""

import json

import numpy as np

from casmi import usage
from casmi.eval.replay import require, roster
from casmi.eval.transfer import checked
from scripts.discovery import challenge_live as issue
from scripts.discovery import choice_observations, common_e
from scripts.discovery import inverse_live_crossings as origin
from scripts.discovery import inverse_live_inputs as physical
from scripts.discovery import inverse_live_rotate_grade as reference
from scripts.discovery import system_grade as judge
from scripts.posterior import domains
from scripts.v33.masked_policy import population
from scripts.v34 import slate_prior

PIN = "e1edf2ee3b104a2d3d853fbcc2f8ff14d28aa91b4d53c263388648f68a9bd33e"
CONTROL = "905bf0a95afc3af4dadd438f4119285ad8c15d9a8b54b7c1e367223d7f51bc60"
CROSSINGS = "be9e6d07b0d7f972dd26f6db7281fe736c92b0ba56f55479f5c8b489352ae6a5"


def release(root, pin, names, fit, loader):
    doc = json.loads(checked(root / "receipt.json", pin).read_bytes())
    require(
        doc["fit"] == fit
        and doc["loader"] == loader
        and doc["issuer"] == common_e.sha(issue.__file__)
        and doc["features"] == issue.observations.FEATURES
        and doc["tail"] == issue.inputs.TAIL
        and doc["retained"] == common_e.SLOTS
        and doc["arms"] == list(names)
        and doc["axes"] == list(issue.AXES)
        and doc["allow_promotion"] is False,
        "different fitted population or score axes",
    )
    x = np.load(checked(root / "energies.npy", doc["sha256"]), allow_pickle=False)
    require(
        x.shape == (len(names), 3, issue.N)
        and x.dtype == np.float32
        and np.isfinite(x).all()
        and np.allclose(x[:, 0], x[:, 1] + x[:, 2], rtol=1e-6, atol=2e-5),
        "invalid coordinate decomposition",
    )
    return {
        (name if j == 0 else f"{name}/{component}"): x[i, j]
        for i, name in enumerate(names)
        for j, component in enumerate(issue.AXES)
    }


def menus(scores):
    ids, owner, tab = physical.offers()
    keys = tab["mk"].to_numpy()
    doc = json.loads(checked(physical.ROOT / "rotation.json", reference.PIN).read_bytes())
    require(
        doc["slots"] == judge.SLOTS
        and doc["tail"] == issue.inputs.TAIL
        and doc["features"] == issue.observations.FEATURES,
        "changed control",
    )
    with np.load(checked(physical.ROOT / "rotation.npz", doc["sha256"]), allow_pickle=False) as f:
        scores["rot_pair"] = f["rot_pair"]
    tail = json.loads(checked(physical.ROOT / "tail.json", issue.inputs.TAIL).read_bytes())
    with np.load(issue.inputs.load_tail(), allow_pickle=False) as f:
        group, unused = f["owner"], f["keys"]
        require(
            choice_observations.slot_hash(ids.gather(group), unused) == tail["slots"],
            "different unused support",
        )
        with np.load(checked(choice_observations.TARGET, judge.OBSERVATIONS), allow_pickle=False) as primary:
            require(primary["slots"].item() == judge.SLOTS, "different main support")
            scores["spec2fp"] = np.r_[primary["direct"][:, 0], f["spec2fp"]]
    # Full candidate order for each fixed scorer is decided before reading labels.
    full_owner = np.r_[owner, group]
    full_keys = np.r_[keys, unused].astype("U14")
    rendered = {}
    for name, size in (("retained", len(owner)), ("expanded", len(full_owner))):
        o = full_owner[:size]
        k = full_keys[:size]
        perm = np.argsort(o, kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(o[perm]) != 0])
        rendered[name] = {key: judge.order(starts, k[perm], v[:size][perm]) for key, v in scores.items()}
    return ids, owner, keys, group, rendered


def nearest(owner, keys, truth):
    f = json.loads(checked(physical.ROOT / "features.json", issue.observations.FEATURES).read_bytes())
    with np.load(checked(physical.ROOT / "features.npz", f["sha256"]), allow_pickle=False) as z:
        require(np.array_equal(z["owner"], owner), "wrong neighbor projection")
        fp = z["bits"][z["drawing"], :256].copy().view(np.uint64)
    hit = keys == truth[owner]
    available = np.bincount(owner[hit], minlength=len(truth)) > 0
    index = np.zeros(len(truth), int)
    index[owner[hit]] = np.flatnonzero(hit)
    target = fp[index[owner]]
    overlap = np.bitwise_count(fp & target).sum(1) / np.bitwise_count(fp | target).sum(1)
    best = np.zeros(len(truth))
    np.maximum.at(best, owner, np.where(~hit & available[owner], overlap, 0))
    require(
        available.sum() == 792 and (best >= 0.65).sum() == 649 and (best >= 0.8).sum() == 300,
        "different nearest rivals",
    )
    return dict(supported=available, far=available & (best < 0.65), near65=best >= 0.65, near80=best >= 0.8)


def inference(family, masked, rr, names, baseline):
    """One family draw across both classes and every individual hypothesis."""
    _, g = np.unique(family, return_inverse=True)
    count = g.max() + 1
    random = np.random.default_rng(20261211)
    draws = random.multinomial(count, np.full(count, 1 / count), size=judge.DRAWS).astype(float)
    values = np.column_stack(list(rr.values()))
    order = list(rr)
    result = {}
    samples = []
    for label, mask in (("members", ~masked), ("masked", masked)):
        block = np.zeros((count, values.shape[1] + 1))
        np.add.at(block, g[mask], np.c_[values[mask], np.ones(mask.sum())])
        x = np.vstack((block.sum(axis=0), draws @ block))
        require((x[:, -1] > 0).all(), "missing bootstrap class")
        samples.append(x[:, :-1] / x[:, [-1]])
        result[label] = dict(zip(order, samples[-1][0].tolist(), strict=True))
    mixed = 0.85 * samples[0] + 0.15 * samples[1]
    result["mixed"] = dict(zip(order, mixed[0].tolist(), strict=True))
    groups = dict(
        primary=[(arm, baseline) for arm in names],
        components=[(arm + "/" + term, arm) for arm in names for term in issue.AXES[1:]],
    )
    for label, pairs in groups.items():
        contrasts = {}
        for a, b in pairs:
            dx = mixed[:, order.index(a)] - mixed[:, order.index(b)]
            p = 0.025 / len(pairs)
            lo, ci_lo, ci_hi, hi = np.quantile(dx[1:], [p, 0.025, 0.975, 1 - p])
            contrasts[a + " - " + b] = dict(delta=float(dx[0]), ci95=[ci_lo, ci_hi], simultaneous95=[lo, hi])
        result[label] = contrasts
    return result


def evaluate(scores, names, *, baseline="rot_pair"):
    ids, owner, keys, group, rendered = menus(scores)
    d = slate_prior.load(judge.PRIOR)
    require(np.array_equal(owner, d["owner"]), "different candidate origin")
    panel, masks = roster(physical.base.DATA)
    frame, qids = domains._design(physical.base.DATA, panel, masks)
    pop = population(physical.base.DATA).sort("uid")
    require(ids.equals(pop["uid"]), "different development population")
    truth = pop["truth_key"].to_numpy()
    family = frame[qids]["family"].to_numpy()
    c3 = pop["masked_c3"].to_numpy()
    outside = origin.untouched(pop, family)
    cohorts = nearest(owner, keys, truth)
    rr = {menu: {key: judge.paid(v, truth) for key, v in ranks.items()} for menu, ranks in rendered.items()}
    parts = {}
    for arm in names:
        values = np.column_stack(
            (scores[baseline][: len(owner)], np.zeros(len(owner)), scores[arm][: len(owner)])
        )
        credit, paid, _, _ = origin.bookkeeping(owner, keys, truth, d["generated"], values)
        require(
            np.array_equal(paid["bits"], rr["retained"][arm])
            and np.array_equal(paid["spec2fp"], rr["retained"][baseline]),
            "movement accounting changed ordering",
        )
        parts[arm] = credit
    results = {}
    for label, active in (("full", np.ones(len(ids), bool)), ("no_known_contact_family", outside)):
        report = dict(
            n=int(active.sum()), families=int(np.unique(family[active]).size), masked=int((active & c3).sum())
        )
        for menu, values in rr.items():
            result = inference(
                family[active], c3[active], {k: v[active] for k, v in values.items()}, names, baseline
            )
            result["hits"] = {
                k: dict(
                    first=int((v[active] == 1).sum()),
                    top25=int((v[active] > 0).sum()),
                    wins=int((v[active] > values[baseline][active]).sum()),
                    losses=int((v[active] < values[baseline][active]).sum()),
                )
                for k, v in values.items()
            }
            result["retained_cohorts"] = {
                key: dict(
                    n=int((active & mask).sum()),
                    scores={k: float(v[active & mask].mean()) for k, v in values.items()},
                )
                for key, mask in cohorts.items()
            }
            report[menu] = result
        w = 0.85 * (active & ~c3) / (active & ~c3).sum() + 0.15 * (active & c3) / (active & c3).sum()
        report["retained_origin_credit"] = {
            k: {name: float(w @ v) for name, v in moves.items()} for k, moves in parts.items()
        }
        report["tail"] = reference.judge_direction(scores, owner, keys, group, truth, active)
        results[label] = report
    control = json.loads(checked(physical.ROOT / "rotation_grade.json", CONTROL).read_bytes())
    prior = json.loads(checked(physical.ROOT / "crossings.json", CROSSINGS).read_bytes())
    for key in ("rot_pair", "spec2fp"):
        for label in results:
            require(
                results[label]["retained"]["mixed"][key] == prior[label]["mixed"][key],
                "changed retained control",
            )
        require(
            results["full"]["expanded"]["mixed"][key] == control["full"]["scores"]["exact"]["expanded/" + key]
            and results["full"]["tail"][key] == control["full"]["direction"][key],
            "different tail control",
        )
    return results


def main():
    with usage.Scope() as scope:
        prices = release(issue.ROOT / "issue", PIN, issue.ARMS, issue.FIT, issue.LOADER)
        result = evaluate(prices, issue.ARMS)
    result.update(
        issue=PIN,
        grade=common_e.sha(__file__),
        rotation_grade=CONTROL,
        prior=CROSSINGS,
        draws=judge.DRAWS,
        usage=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    path = issue.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(common_e.sha(path), result["usage"], result["scope"])
    for tag in ("full", "no_known_contact_family"):
        for name in ("retained", "expanded"):
            print(tag, name, result[tag][name]["mixed"])
    print(result["full"]["retained"]["primary"])


if __name__ == "__main__":
    main()
