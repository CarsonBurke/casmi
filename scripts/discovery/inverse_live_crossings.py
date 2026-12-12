"""Decompose frozen rank changes by origin for the open development sample."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.replay import require, roster
from casmi.eval.transfer import checked
from scripts.discovery import choice_observations, common_e
from scripts.discovery import inverse_live_exposure as contacts
from scripts.discovery import inverse_live_rotate_grade as grade
from scripts.discovery import system_grade as judge
from scripts.posterior import domains
from scripts.v33.masked_policy import population
from scripts.v34 import slate_prior

ROOT = grade.ROOT
EXPOSURE = "c3f1bcda4728df037e04cf601b845d226c6343b267423fdb0b491649816fa64c"


def untouched(pop, groups):
    proof = json.loads(checked(ROOT / "incumbent_exposure.json", EXPOSURE).read_bytes())
    require(
        proof["issuer"] == common_e.sha(contacts.__file__)
        and not (proof["real_scans"] or proof["teacher_scans"]),
        "different contact policy",
    )
    lookup = contacts.aliases(pop)
    keys = np.array(sorted(lookup), dtype="S14")
    included = np.zeros(len(keys), bool)
    for k, pin in proof["pins"].items():
        if k.endswith("ik14.npy"):
            mem = np.load(checked(Path(k), pin), allow_pickle=False, mmap_mode="r")
            for start in range(0, len(mem), 1 << 18):
                included |= np.isin(keys, mem[start : start + (1 << 18)])
        elif k.endswith(".parquet"):
            raw = (
                pl.scan_parquet(checked(Path(k), pin))
                .select(pl.col("top1_ik14").str.slice(0, 14))
                .filter(pl.col("top1_ik14").is_in(keys.astype(str).tolist()))
                .collect()
            )
            included |= np.isin(keys, raw["top1_ik14"].to_numpy().astype("S14"))
    exposed = np.zeros(len(pop), bool)
    for key in keys[included]:
        exposed[lookup[key.decode()]] = True
    keep = ~np.isin(groups, groups[exposed])
    require(exposed.sum() == 48 and keep.sum() == 656, "wrong eligibility")
    return keep


def bookkeeping(owner, keys, truth, generated, scores):
    hit = keys == truth[owner]
    n = len(truth)
    positive = np.flatnonzero(hit)
    ref = np.zeros(n, int)
    ref[owner[positive]] = positive
    seen = np.bincount(owner[positive], minlength=n) > 0
    require(seen.sum() == hit.sum() == 792, "unexpected retained support")
    route = generated[ref]

    def counts(v):
        off = ref[owner]
        ahead = (v > v[off]) | ((v == v[off]) & (keys < keys[off]))
        return tuple(np.bincount(owner[ahead & (generated == k)], minlength=n) for k in (False, True))

    def paid(db, gen):
        rank = 1 + db + gen
        return np.where(seen & (rank <= judge.DEPTH), 1 / rank, 0.0)

    a, b = counts(scores[:, 0])
    c, d = counts(scores[:, 2])
    full = paid(a, b)
    bits = paid(c, d)
    db_first = paid(c, b)
    gen_first = paid(a, d)
    db = 0.5 * ((db_first - full) + (bits - gen_first))
    gen = 0.5 * ((gen_first - full) + (bits - db_first))
    components = {}
    for label, is_gen in (("db", False), ("generated", True)):
        for rival, move in (("db", db), ("generated", gen)):
            components[label + "_answer_vs_" + rival] = np.where(route == is_gen, move, 0)
    require(
        np.allclose(sum(components.values()), bits - full, atol=1e-12, rtol=0), "incomplete contributions"
    )
    return components, dict(bits=bits, spec2fp=full), seen, route


def summarize(family, c3, rr, parts, seen, route):
    count = np.unique(family).size
    _, labels = np.unique(family, return_inverse=True)
    draws = (
        np.random.default_rng(20261211)
        .multinomial(count, np.full(count, 1 / count), size=judge.DRAWS)
        .astype(float)
    )
    values = {**rr, **parts, "bits_minus_spec2fp": rr["bits"] - rr["spec2fp"]}
    x = np.column_stack(list(values.values()))
    rows = []
    doc = {}
    for name, mask in (("members", ~c3), ("masked", c3)):
        sums = np.zeros((count, x.shape[1] + 1))
        np.add.at(sums, labels[mask], np.c_[x[mask], np.ones(mask.sum())])
        samples = np.vstack([sums.sum(axis=0), draws @ sums])
        samples = samples[:, :-1] / samples[:, [-1]]
        rows.append(samples)
        doc[name] = dict(zip(values, samples[0].tolist(), strict=True))
    mixed = 0.85 * rows[0] + 0.15 * rows[1]
    doc["mixed"] = dict(zip(values, mixed[0].tolist(), strict=True))
    doc["ci95"] = dict(zip(values, np.quantile(mixed[1:], [0.025, 0.975], axis=0).T.tolist(), strict=True))
    doc["sizes"] = dict(
        owners=len(family),
        families=int(count),
        masked=int(c3.sum()),
        database=int((seen & ~route).sum()),
        generated=int((seen & route).sum()),
    )
    return doc


def run():
    ids, owner, keys, _, ranking, _, _ = grade.menu()
    prior = slate_prior.load(judge.PRIOR)
    require(np.array_equal(prior["owner"], owner), "changed route alignment")
    with np.load(checked(choice_observations.TARGET, judge.OBSERVATIONS), allow_pickle=False) as z:
        require(z["slots"].item() == judge.SLOTS, "wrong incumbent release")
        old = z["direct"]
    panel, masks = roster(contacts.history.DATA)
    frame, qids = domains._design(contacts.history.DATA, panel, masks)
    pop = population(contacts.history.DATA).sort("uid")
    require(pop["uid"].equals(ids), "wrong exposed roster")
    family = frame[qids]["family"].to_numpy()
    keep = untouched(pop, family)
    truth = pop["truth_key"].to_numpy()
    c3 = pop["masked_c3"].to_numpy()
    parts, rr, seen, route = bookkeeping(owner, keys, truth, prior["generated"], old)
    for name, ranks in ranking.items():
        r = judge.paid(ranks, truth)
        if name in rr:
            require(np.array_equal(rr[name], r), "different historical head")
        rr[name] = r
    for name, idx in (("cosine", 1), ("bits", 2), ("soft_tanimoto", 3)):
        r = judge.paid(judge.order(prior["start"], keys, old[:, idx]), truth)
        if name in rr:
            require(np.array_equal(rr[name], r), "different historical component")
        rr[name] = r
    out = {}
    for tag, use in (("full", np.ones(len(ids), bool)), ("no_known_contact_family", keep)):
        out[tag] = summarize(
            family[use],
            c3[use],
            {k: v[use] for k, v in rr.items()},
            {k: v[use] for k, v in parts.items()},
            seen[use],
            route[use],
        )
    return out


def main():
    with usage.Scope() as scope:
        result = run()
    result.update(
        issuer=common_e.sha(__file__),
        prior=EXPOSURE,
        rotation=grade.PIN,
        draws=judge.DRAWS,
        allow_promotion=False,
        usage=usage.process(),
        scope=scope.report(),
    )
    path = ROOT / "crossings.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(common_e.sha(path), result["scope"], result["usage"])
    for key in ("full", "no_known_contact_family"):
        print(key, result[key]["sizes"], result[key]["mixed"])
        print({k: v for k, v in result[key]["ci95"].items() if "_answer_" in k or "minus" in k})


if __name__ == "__main__":
    main()
