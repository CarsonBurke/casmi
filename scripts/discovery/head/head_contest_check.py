"""Test incumbent-origin arbitration separately from within-formula same-route contests."""

import json

import numpy as np

from scripts.discovery import head_contest_grade as g
from scripts.discovery.refit_model_data import digest, require


def paired(p):
    columns = g.data.COLUMNS[-6:]
    measured = np.logical_and.reduce([np.isfinite(p.d[k]) for k in columns])
    complete = p.live & measured & measured[:, :1]
    info = p.truth & complete
    correct = complete & p.head[:, None]
    keys = (
        "physical",
        "e2e",
        "tree",
        "forward",
        "s2",
        "prior",
        "q",
        "pmi",
        "new",
        "grounded",
        "race",
        "local",
        "peak",
        "explained",
    )
    out = {k: [] for k in keys}
    gap = []
    for i, j in zip(*np.where(info), strict=True):
        d = np.abs(p.gap[:, j] - p.gap[i, j])
        others = np.flatnonzero(correct[:, j] & (p.d["member"][:, j] == p.d["member"][i, j]) & (d <= 0.5))
        if len(others):
            rows = others[d[others].argsort(kind="stable")[:10]]
            for k in keys:
                v = p.diff[k]
                out[k].append(0.5 + 0.5 * np.sign(v[i, j] - v[rows, j]).mean())
            gap.append(0.5 + 0.5 * np.sign(p.gap[rows, j] - p.gap[i, j]).mean())

    def mean(v):
        return float(np.mean(v)) if v else None

    return dict(
        complete=int(info.sum()),
        matched=len(gap),
        gap=mean(gap),
        concordance={k: mean(v) for k, v in out.items()},
    )


def opposite(p):
    live = p.available & p.d["same"] & ~p.route
    first = live & (live.cumsum(1) == 1)
    p.live = first
    p.info = first & (p.win | p.head[:, None])
    p.truth = first & p.win
    # S2 and the member-only engine votes often have no cross-source support.
    for k, arr in p.model.items():
        p.model[k] = np.concatenate((arr, arr[:, :, 1:3] * p.d["member"][:, :, None]), axis=2)
    return live


def fit(x, y, w, z):
    def cost(beta):
        s = x @ beta
        loss = w @ (np.logaddexp(s, 0) - s * y) + 2 * (beta @ beta)
        return loss, x.T @ (w * (g.expit(s) - y)) + 4 * beta

    result = g.minimize(cost, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    require(result.success, result.message)
    return z @ result.x


def summary(p, all_opposite):
    result = {}
    for called, side in (("to_member", p.d["member"]), ("from_member", ~p.d["member"])):

        def mass(mask):
            return float(p.w @ (mask * (1 - 1 / g.RANK)).sum(1))

        able = all_opposite & side & p.win
        target = p.truth & side
        correct = p.head[:, None] & p.live & side

        def stats(mask):
            return dict(
                n=int(mask.sum()),
                rr=mass(mask),
                prior_vote=int((mask & (p.diff["prior"] > 0)).sum()),
                both_vote=int((mask & (p.diff["new"] == 2)).sum()),
                peak_vote=int((mask & (p.diff["peak"] > 0)).sum()),
            )

        result[called] = dict(all=stats(able), first=stats(target), risk=stats(correct))
    return result


def grade():
    panels = {k: g.Panel(g.load(k)) for k in g.PINS}
    reports = {k: dict(matched=paired(p), origin=summary(p, opposite(p))) for k, p in panels.items()}
    source = panels["w1"]
    split = source.d["family"] % 5
    for name, p in panels.items():
        moves = {}
        stats = {}
        for k, features in source.model.items():
            z = np.zeros_like(p.gap)
            for fold in range(5) if p is source else [-1]:
                train = (split != fold)[:, None] & source.info
                test = (split == fold) if p is source else np.ones(len(p.w), bool)
                weights = np.broadcast_to(source.w[:, None] * len(split), train.shape)
                z[test] = fit(features[train], source.truth[train], weights[train], p.model[k][test])
            stats[k], moves[k] = g.decision(p, z)
        interval = g.intervals(
            p.w, p.d["family"], p.d["c3"], np.stack(list(moves.values()), 1), np.ones(len(p.w), bool)
        )
        reports[name].update(fit=stats, intervals=dict(zip(moves, interval, strict=True)))
    return reports


if __name__ == "__main__":
    source = digest(__file__)
    parent = digest(g.__file__)
    previous = g.read_receipt(
        g.data.ROOT / "grade.json", "6fc87885ccf5c89b57b88109dd4dbe3b9e9076488cc5fa09a979d071b352bacb"
    )
    require(previous["code"] == parent, "different grade")
    with g.usage.Scope() as scope, g.threadpool_limits(limits=1):
        report = grade()
    require(source == digest(__file__) and parent == digest(g.__file__), "changed sources")
    output = json.dumps(
        dict(
            program=source,
            parent=parent,
            panels=report,
            process=g.usage.process(),
            scope=scope.report(),
            allow_evaluation=False,
            allow_promotion=False,
        ),
        indent=2,
        allow_nan=False,
    )
    path = g.data.ROOT / "check.json"
    with path.open("x") as f:
        f.write(output)
    print(digest(path), g.usage.process())
