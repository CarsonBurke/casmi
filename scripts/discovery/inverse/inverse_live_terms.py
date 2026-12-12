"""Do the individual Spec2FP heads help on held proposals outside the selected menu?"""

import json

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.replay import paired, require, roster
from casmi.eval.transfer import checked
from scripts.discovery import choice_inputs, choice_observations, common_e, shortlist
from scripts.discovery import inverse_live_rotate as rotate
from scripts.discovery import inverse_live_rotate_grade as old
from scripts.discovery import system_grade as judge
from scripts.posterior import domains
from scripts.v34 import slate_prior

ROOT = rotate.ROOT
PRIOR = "905bf0a95afc3af4dadd438f4119285ad8c15d9a8b54b7c1e367223d7f51bc60"
TERMS = ("spec2fp", "cosine", "bits", "soft_tanimoto")
PAIRS = [(k, "spec2fp") for k in TERMS[1:]] + [("bits", "rot_" + k) for k in rotate.NAMES]


def support():
    ids, slate, keys, tab, _ = choice_inputs.inputs()
    d = slate_prior.load(judge.PRIOR)
    o = slate.owner[slate.retain]
    kept = keys[slate.retain]
    require(
        choice_observations.slot_hash(tab["uid"], kept) == judge.SLOTS and np.array_equal(o, d["owner"]),
        "changed retained slots",
    )
    tail = shortlist.align(ids, slate, keys)
    with np.load(rotate.load_tail(), allow_pickle=False) as z:
        owner = z["owner"]
        mk = z["keys"]
        fp = z["bits"][z["drawing"], :256].copy()
        old_score = z["spec2fp"]
    raw = pl.DataFrame({"query_id": ids.gather(owner), "mk": mk}).join(
        tail.select("query_id", "mk", "s_ret", "is_c3"),
        on=["query_id", "mk"],
        how="left",
        maintain_order="left",
        validate="1:1",
    )
    require(
        np.array_equal(raw["s_ret"].to_numpy(), old_score) and not raw["is_c3"].null_count(),
        "wrong sampled tails",
    )
    with np.load(checked(choice_observations.TARGET, judge.OBSERVATIONS), allow_pickle=False) as z:
        primary = z["direct"][:, :4].copy()
    path = checked(
        choice_inputs.base.DATA / "tmp/v32_full_slates_20261211/spec2fp_query_cache_1012q.npz",
        choice_observations.ENC,
    )
    with np.load(path, allow_pickle=False) as z:
        enc = dict(z)
    mapping = {int(v): i for i, v in enumerate(enc["mol_ids"])}
    computed = []
    for i, ii in enumerate(np.split(np.arange(len(owner)), np.flatnonzero(np.diff(owner)) + 1)):
        require(np.all(owner[ii] == i), "missing owner")
        z = mapping[int(ids[i].split(":")[1])]
        computed.append(choice_observations.inverse(fp[ii], z, enc)[:, :4])
    extra = np.vstack(computed)
    error = float(np.max(np.abs(extra[:, 0] - old_score)))
    require(error < 0.0001, "wrong historical scorer")
    detail = dict(max_abs_error=error, tau=float(enc["tau_joint"][0]), nb_coeff=float(enc["nb_coeff"][0]))
    extra[:, 0] = old_score
    data = np.vstack((primary, extra))
    scores = {k: data[:, i] for i, k in enumerate(TERMS)}
    doc = json.loads(checked(ROOT / "rotation.json", old.PIN).read_bytes())
    with np.load(checked(ROOT / "rotation.npz", doc["sha256"]), allow_pickle=False) as z:
        scores.update(dict(z))
    return (
        ids,
        np.r_[o, owner],
        np.r_[kept, mk],
        scores,
        np.r_[d["generated"], raw["is_c3"].cast(pl.Boolean).to_numpy()],
        detail,
    )


def diagnostic(owner, keys, truth, scores, generated):
    n = len(truth)
    hit = keys == truth[owner]
    retained = np.arange(len(owner)) < common_e.N
    rows = np.flatnonzero(hit & retained)
    selected = owner[rows]
    ref = np.zeros(n, int)
    ref[selected] = rows
    require(len(rows) == 792 and len(np.unique(selected)) == 792, "wrong original support")
    front = retained & ~hit
    other = ~retained & ~hit

    def totals(values):
        return np.bincount(owner, weights=values, minlength=n)

    budget = np.minimum(totals(front), totals(other)).astype(int)

    def choose(values):
        idx = np.flatnonzero(other)
        perm = idx[np.lexsort((keys[idx], -values[idx], owner[idx]))]
        first = np.cumsum(totals(other)) - totals(other)
        take = (np.arange(len(perm)) - first[owner[perm]]) < budget[owner[perm]]
        out = np.zeros(len(hit), bool)
        out[perm[take]] = True
        require(np.array_equal(totals(out), budget), "unmatched rival sets")
        return out

    modes = dict(
        retained=front,
        unused=other,
        uniform=choose(np.random.default_rng(20261211).random(len(hit))),
        full_selected=choose(scores["spec2fp"]),
    )
    result = {}
    for db in (False, True):
        for name, eligible in modes.items():
            mask = eligible & ~generated if db else eligible
            groups = selected[~generated[rows]] if db else selected
            count = totals(mask)
            active = groups[count[groups] > 0]
            doc = dict(owners=len(active), rivals=int(count[active].sum()))
            for k, v in scores.items():
                delta = v[ref[owner]] - v
                win = (delta > 0) + 0.5 * (delta == 0)
                beats = (delta < 0) | ((delta == 0) & (keys < keys[ref[owner]]))
                rank = 1 + totals(mask & beats)[active]
                doc[k] = dict(
                    rr=float(np.where(rank <= 25, 1 / rank, 0).mean()),
                    win=float(np.mean(totals(mask * win)[active] / count[active])),
                    head=int((rank == 1).sum()),
                )
            result[("database/" if db else "") + name] = doc
    return result


def grade():
    prior = json.loads(checked(ROOT / "rotation_grade.json", PRIOR).read_bytes())
    ids, owner, keys, scores, generated, detail = support()
    perm = np.argsort(owner, kind="stable")
    group = owner[perm]
    start = np.flatnonzero(np.r_[True, np.diff(group) != 0])
    ranks = {k: judge.order(start, keys[perm], v[perm]) for k, v in scores.items()}
    panel, masks = roster(choice_inputs.base.DATA)
    frame, qids = domains._design(choice_inputs.base.DATA, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    pop = panel.filter(pl.Series(exact))
    require(ids.equals(pop["uid"]), "different census")
    truth = pop["truth_key"].to_numpy()
    family = frame[qids]["family"].to_numpy()
    rr = {k: judge.paid(pred, truth) for k, pred in ranks.items()}
    cells = {k: masks[k][exact] for k in old.contacts.VIEWS}
    expanded = paired(family, cells, rr, PAIRS, draws=judge.DRAWS)
    for k in ("spec2fp", "rot_catalogue", "rot_pair"):
        require(
            expanded["scores"]["exact"][k] == prior["full"]["scores"]["exact"]["expanded/" + k],
            "different expanded policy",
        )
    return dict(**detail, expanded=expanded, contrasts=diagnostic(owner, keys, truth, scores, generated))


def main():
    with usage.Scope() as scope:
        result = grade()
    result.update(
        issuer=common_e.sha(__file__),
        prior=PRIOR,
        scope=scope.report(),
        usage=usage.process(),
        allow_promotion=False,
    )
    path = ROOT / "terms.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(common_e.sha(path), result["usage"], result["scope"], result["max_abs_error"])
    print(result["expanded"]["scores"]["exact"])
    for k, row in result["expanded"]["contrasts"].items():
        print(k, row["exact"])
    for k, row in result["contrasts"].items():
        print(
            k,
            row["owners"],
            row["rivals"],
            [(v, tuple(round(row[v][c], 5) for c in ("rr", "win"))) for v in TERMS],
        )


if __name__ == "__main__":
    main()
