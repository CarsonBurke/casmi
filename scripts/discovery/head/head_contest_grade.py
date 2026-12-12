"""Grade exposed pair decisions, preserving every other slot."""

import json
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from scripts.discovery import head_contest as data
from scripts.discovery.challenger_stress import (
    credit,
    intervals,
    minimize,
    read_receipt,
    threadpool_limits,
    usage,
)
from scripts.discovery.refit_model_data import digest, require, sha

PINS = dict(
    w1="8c105c6c757c0d8dac136b3e5a7ae269a71981aac78a52d300c3a7b69dba7ffd",
    h1="6c3d0267820086ae98af2ae750457b80a6440ae31304d655f7d8a367a8c266a2",
    np500="1e639b1c3d6bfb0a37295049358808d930d9b458ebb11aba59abe39968c4e1ce",
)
RANK = np.arange(1, 16)


def load(panel):
    item = read_receipt(data.ROOT / (panel + ".json"), PINS[panel])
    require(item["program"] == digest(data.__file__) and item["parent"] == data.PINS[panel], "source drift")
    path = data.ROOT / (panel + ".npz")
    require(item["sha256"] == digest(path), "changed payload")
    with np.load(path, allow_pickle=False) as f:
        d = dict(f)
    require(all(sha(d[k]) == v for k, v in item["pins"].items()), "changed evidence")
    return d


def signed(a):
    both = np.isfinite(a) & np.isfinite(a[:, :1])
    return np.where(both, (a > a[:, :1]).astype(float) - (a < a[:, :1]), 0.0)


def controls(d):
    diff = {
        k: signed(d[k])
        for k in (*data.COLUMNS, "race", "grounded", "count", "global_match", "local", "decoy", "explained")
    }
    diff["e2e"] = diff["e2e_v2_score"]
    diff["tree"] = np.sign(diff["tc_v3_rag"] + diff["tc_v3_norag"])
    diff["forward"] = np.sign(diff["fwd45_tta_ll"] + diff["fwd5_lce_bilat"] + diff["fwd6_lce_bilat"])
    diff["physical"] = diff["e2e"] + diff["tree"] + diff["forward"]
    diff["peak"] = np.sign(d["strong"] - d["opposed"])
    diff["new"] = diff["race"] + diff["grounded"]
    gap = d["v13"][:, :1] - d["v13"]
    same_route = d["member"] == d["member"][:, :1]
    available = d["valid"] & (RANK > 1)
    eligible = available & d["same"] & same_route
    return diff, gap, same_route, available, eligible


def decisions(diff):
    votes = {k: v > 0 for k, v in diff.items()}
    unanimity = diff["physical"] == 3
    majority = diff["physical"] >= 2
    stronger = diff["new"] == 2
    peak = (diff["peak"] > 0) & votes["explained"]
    votes.update(
        unanimous=unanimity,
        majority=majority,
        both=stronger,
        peak_support=peak,
        anti_prior=majority & (diff["prior"] < 0),
        pro_prior=majority & votes["prior"],
        multi=unanimity & stronger,
        multi_weak=majority & stronger,
        prior_both=votes["prior"] & stronger,
        prior_peak=votes["prior"] & peak,
        forward_peak=peak & votes["forward"],
        peak_both=peak & stronger,
        inverse_prior=votes["s2"] & votes["prior"],
        inverse_both=votes["s2"] & stronger,
    )
    return votes


def design(d, diff, gap):
    base = dict(
        const=np.ones_like(gap),
        gap=gap.clip(0, 8),
        rank=np.broadcast_to(np.log(RANK), gap.shape),
        member=d["member"],
    )
    old = {
        k: diff[k] for k in ("s", "s2", "prior", "q", "pmi", "release", "a", "f0", "e2e", "tree", "forward")
    }
    new = {k: diff[k] for k in ("race", "grounded", "local")}
    structure = dict(
        environment=d["environment"],
        side=d["side"],
        shared=d["shared"],
        changed=d["changed"],
        excess=diff["explained"],
        strong=diff["peak"],
        sides=np.sign(d["bridges"] - d["bridges"][:, :1]),
        new_shared=diff["new"] * d["changed_any"],
        local_shared=diff["local"] * d["changed_any"],
        phys_shared=diff["physical"] * d["changed_any"],
        phys_prior=diff["physical"] * diff["prior"],
        phys_new=diff["physical"] * diff["new"],
        local_ambiguous=diff["local"] * d["side"],
    )
    model = {}
    features = {}
    for name, block in dict(base=base, legacy=old, augmented=new, structure=structure).items():
        features.update(block)
        model[name] = np.stack(list(features.values()), axis=2)
    return model, list(features)


def fitted(train, y, check):
    def cost(beta):
        z = train @ beta
        value = (np.logaddexp(z, 0) - z * y).sum() + 2 * (beta @ beta)
        return value, train.T @ (expit(z) - y) + 4 * beta

    fit = minimize(cost, np.zeros(train.shape[1]), method="L-BFGS-B", jac=True)
    require(fit.success, fit.message)
    return check @ fit.x, fit.x.tolist()


@dataclass
class Panel:
    d: dict

    def __post_init__(self):
        self.diff, self.gap, self.route, self.available, self.live = controls(self.d)
        self.vote = decisions(self.diff)
        self.model, self.columns = design(self.d, self.diff, self.gap)
        rank = self.d["rank"]
        self.win = self.available & (rank[:, None] == RANK)
        self.head = rank == 1
        self.info = self.live & (self.win | self.head[:, None])
        self.truth = self.win & self.live
        self.w = self.d["weight"]


def decision(p, z):
    probability = np.where(p.live, z, -np.inf)
    first = probability.argmax(1)
    choice = np.where(probability.max(1) > 0, first + 1, 1)
    rank = p.d["rank"]
    shifted = np.where(rank == 1, choice, np.where(rank == choice, 1, rank))
    delta = credit(shifted) - credit(rank)
    return dict(
        n=int((choice > 1).sum()),
        saved=int((delta > 0).sum()),
        spoiled=int((delta < 0).sum()),
        gain=float(p.w @ delta.clip(0)),
        cost=float(p.w @ (-delta).clip(0)),
        rr=float(p.w @ delta),
        by_rank=[
            int(((choice >= a) & (choice <= b) & (delta > 0)).sum()) for a, b in ((2, 2), (3, 5), (6, 15))
        ],
    ), delta


def contrasts(p):
    # Compare each true challenger with correct-head decoys at the same rank, source and margin band.
    d = p.d
    scores = {
        **p.diff,
        "gap": -p.gap,
        "environment": d["environment"],
        "mass": d["side"],
        "changed": d["changed"],
        "shared": d["shared"],
    }
    rows = (p.gap > 0.5).astype(int) + (p.gap > 1.5) + (p.gap > 3)
    cell = RANK + 16 * (rows + 4 * d["member"])
    idx = np.unique(cell[p.truth])
    j, i = np.where(p.truth)
    neg = p.live & p.head[:, None]
    controls = {k: np.where(neg & (cell == k)) for k in idx}
    result = {}
    for name, a in scores.items():
        pos = []
        signed = []
        for r, t in zip(j, i, strict=True):
            reference = a[controls[cell[r, t]]]
            if len(reference):
                pos.append((np.sign(a[r, t] - reference).mean() + 1) * 0.5)
                signed.append(float(a[r, t] > 0) - (reference > 0).mean())
        result[name] = dict(n=len(pos), auc=float(np.mean(pos)), vote_delta=float(np.mean(signed)))
    return result


def groups(p):
    d = p.d
    ss = p.truth
    resp = p.head[:, None] & p.live

    def summarize(mask):
        n = int(mask.sum())
        if not n:
            return dict(n=0)

        def count(v):
            return int((mask & v).sum())

        return dict(
            n=n,
            oracle=float(p.w @ (mask * (1 - 1 / RANK)).sum(1)),
            changed=count(d["changed_any"]),
            changed_strong=count(d["changed_strong"]),
            shared=count(d["shared_any"]),
            equal_sides=count(d["side"] == 1),
            equal_env=count(d["environment"] == 1),
            strong_advantage=count(d["strong"] > d["opposed"]),
            strong_reverse=count(d["strong"] < d["opposed"]),
            strong_neither=count((d["strong"] + d["opposed"]) == 0),
            medians={
                k: float(np.median(d[k][mask]))
                for k in ("environment", "side", "explained", "changed", "shared", "neither", "decoy")
            },
            preference={k: [count(v > 0), count(v < 0)] for k, v in p.diff.items()},
            triggers={k: count(v) for k, v in p.vote.items()},
        )

    out = dict(
        all=p.win,
        eligible=ss,
        same=p.win & d["same"],
        same_origin=p.win & p.route,
        members=ss & d["member"],
        alternatives=ss & ~d["member"],
        head=resp,
        similar=ss & (d["environment"] >= 0.9),
        exclusive_free=ss & ((d["strong"] + d["opposed"]) == 0),
        close=ss & (p.gap <= 1),
        matched_change=ss & d["changed_any"],
    )
    for name, a, b in (("runner", 2, 2), ("early", 3, 5), ("late", 6, 15)):
        out[name] = ss & (a <= RANK) & (b >= RANK)
        out[name + "_head"] = resp & (a <= RANK) & (b >= RANK)
    return {k: summarize(v) for k, v in out.items()}


def grade(p, others):
    d = p.d
    stats = {}
    changes = {}
    for k, v in p.vote.items():
        for suffix, keep in (("", True), ("_runner", RANK == 2), ("_close", p.gap <= 1)):
            stats[k + suffix], changes[k + suffix] = decision(p, (v & keep).astype(float))
    fit = {}
    for k, x in p.model.items():
        train = np.concatenate([q.model[k][q.info] for q in others])
        y = np.concatenate([q.truth[q.info] for q in others])
        z, beta = fitted(train, y, x)
        nll = np.where(p.info, np.logaddexp(z, 0) - p.truth * z, 0.0)
        fit[k] = dict(
            coefficients=dict(zip(p.columns[: len(beta)], beta, strict=True)),
            pairs=int(p.info.sum()),
            nll=float(nll.sum() / p.info.sum()),
            truth_nll=float(nll[p.truth].mean()),
            head_nll=float(nll[p.info & ~p.truth].mean()),
        )
        stats["fit_" + k], changes["fit_" + k] = decision(p, z)
    changes["augment_legacy"] = changes["fit_augmented"] - changes["fit_legacy"]
    changes["structure_legacy"] = changes["fit_structure"] - changes["fit_legacy"]
    ci = intervals(p.w, d["family"], d["c3"], np.stack(list(changes.values()), 1), np.ones(len(p.w), bool))
    return dict(
        head=int(p.head.sum()),
        groups=groups(p),
        contrasts=contrasts(p),
        decisions=stats,
        models=fit,
        intervals=dict(zip(changes, ci, strict=True)),
    )


if __name__ == "__main__":
    pin = digest(__file__)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        panels = {k: Panel(load(k)) for k in PINS}
        report = {k: grade(p, [q for q in panels.values() if q is not p]) for k, p in panels.items()}
    require(pin == digest(__file__), "changed code")
    result = json.dumps(
        dict(
            reports=report,
            code=pin,
            receipts=PINS,
            process=usage.process(),
            scope=scope.report(),
            allow_evaluation=False,
            allow_promotion=False,
        ),
        indent=2,
        allow_nan=False,
    )
    path = data.ROOT / "grade.json"
    with path.open("x") as f:
        f.write(result)
    print(digest(path), usage.process())
