"""Fit nonnegative score updates without the receiving panel and bound common ranking capacity."""

from types import SimpleNamespace

import numpy as np
from scipy import optimize as opt
from scipy.sparse import coo_matrix
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_complement as c
from scripts.discovery.refit_model_data import digest, require

data = c.data
ORDER = tuple(k for k in c.NAMES if k != "trace")
ROOT = data.ROOT
PRIOR = "59fec8e619cabdb16a1c655b6b205ee21a7267431e44ddc5a59fd5063a7897c4"


def prices(p, names):
    g = p.anchor[..., None]
    return np.concatenate([g, g + 0.25 * np.stack([p.scores[k] for k in names], axis=2)], axis=2)


def task(panels, names):
    """Optimistic ties. A true win can be declared only with nonpositive rival margin."""
    dim = len(names) + 1
    n = dim + 1
    row_ids, columns, coefficients, upper = [], [], [], []
    margins = []
    binary = []
    info = []

    def constraint(row, rhs):
        for key, value in row.items():
            if value:
                row_ids.append(len(upper))
                columns.append(key)
                coefficients.append(value)
        upper.append(rhs)

    constraint(dict.fromkeys(range(dim), 1.0), 1.0)
    constraint(dict.fromkeys(range(dim), -1.0), -1.0)
    for p in panels:
        z = prices(p, names)
        base = 0.0
        rows = 0
        benefit = {dim: 1.0}
        upper_owner = 0.0
        for i in np.flatnonzero(p.live):
            u = z[i, p.valid[i]] - z[i, p.y[i]]
            mandatory = (u.min(1) > 0).sum()
            a = u[(u.min(1) <= 0) & (u.max(1) > 0)]
            count = len(a)
            weight = 1000 * p.weight[i]
            low = mandatory + count + 1
            base += weight * (1 / low - p.before[i])
            upper_owner += weight * (1 / (mandatory + 1) - p.before[i])
            if not count:
                continue
            rows += count
            wins = list(range(n, n + count))
            n += count
            for k, row in zip(wins, a, strict=True):
                margin = row / np.abs(row).max()
                M = margin.max()
                constraint({**dict(enumerate(margin)), k: M}, M)
                margins.append(margin)
                binary.append(k)
            if count > 1:
                steps = list(range(n, n + count))
                n += count
                constraint(dict.fromkeys(steps, 1.0) | dict.fromkeys(wins, -1.0), 0.0)
                for k in steps[1:]:
                    constraint({k: 1.0, k - 1: -1.0}, 0.0)
            else:
                steps = wins
            for t, k in enumerate(steps):
                benefit[k] = -weight * (1 / (low - t - 1) - 1 / (low - t))
        constraint(benefit, base)
        info.append(dict(rows=rows, owner_bound=float(upper_owner / 1000)))
    A = coo_matrix((coefficients, (row_ids, columns)), shape=(len(upper), n)).tocsc()
    objective = np.zeros(n)
    objective[dim] = -1
    low = np.zeros(n)
    high = np.ones(n)
    high[dim] = 1000.0
    integral = np.zeros(n, int)
    integral[dim + 1 :] = 1
    return SimpleNamespace(
        dim=dim,
        kw=dict(
            c=objective,
            bounds=opt.Bounds(low, high),
            integrality=integral,
            constraints=opt.LinearConstraint(A, -np.inf, upper),
        ),
        M=np.array(margins),
        binary=np.asarray(binary, int),
        info=info,
    )


def supported(problem, w):
    """Maximize strict separation for wins claimed by the optimistic solver."""
    d = problem.dim
    selected = problem.M[w[problem.binary] > 0.5]
    if not len(selected):
        return w[:d]
    A = np.column_stack([selected, np.ones(len(selected))])
    result = opt.linprog(
        np.r_[np.zeros(d), -1.0],
        A_ub=A,
        b_ub=np.zeros(len(selected)),
        A_eq=np.ones((1, d + 1)) * np.r_[np.ones(d), 0],
        b_eq=[1.0],
        bounds=[(0.0, 1.0)] * d + [(-1.0, 1.0)],
        method="highs",
    )
    require(result.success, "margin solve")
    return result.x[:d]


def solve(panels, names=ORDER):
    problem = task(panels, names)
    print(problem.info, len(problem.kw["c"]), usage.process(), flush=True)
    result = opt.milp(**problem.kw, options=dict(time_limit=20.0, mip_rel_gap=1e-5))
    require(result.status in (0, 1) and result.x is not None, "no integer witness")
    trials = []
    for x in [result.x[: problem.dim], supported(problem, result.x)]:
        x = np.maximum(0, x)
        x = x / x.sum()
        r = []
        for p in panels:
            delta = 0.25 * np.stack([p.scores[name] for name in names], axis=2) @ x[1:]
            rr, _ = c.grade(p, p.anchor + delta)
            r.append(float(p.weight @ (rr - p.before)))
        trials.append(dict(weights=x.tolist(), gain=r, worst=min(r)))
    bound = float(-result.mip_dual_bound / 1000)
    require(max(t["worst"] for t in trials) <= bound + 1e-7, "invalid common bound")
    return dict(
        status=int(result.status),
        nodes=int(result.mip_node_count),
        info=problem.info,
        bound=bound,
        optimistic=float(-result.fun / 1000),
        witness=trials,
    )


def fit(s, k):
    test = s.source == k
    active = s.live & ~np.isin(s.family, s.family[test])
    src = s.source[active]
    w = s.w[active]
    w = w / np.bincount(src, weights=w)[src]
    m = s.x[active]
    g = np.where(s.valid[active], s.g[active], -np.inf)
    y = s.y[active]
    n = len(y)

    def loss(beta):
        score = g + m @ beta
        z = score - score[np.arange(n), y, None]
        p = softmax(z, 1)
        p[np.arange(n), y] -= 1.0
        return w @ logsumexp(z, 1), np.einsum("ij,i,ijk->k", p, w, m)

    d = m.shape[2]
    result = opt.minimize(
        loss,
        np.zeros(d),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * d,
        jac=True,
        constraints=dict(type="ineq", fun=lambda b: 1 - b.sum(), jac=lambda b: -np.ones(d)),
        tol=1e-10,
    )
    require(result.success and result.x.sum() < 1 + 1e-7, "cross-panel optimizer")
    return result.x


def held(panels):
    s = c.stack(panels)
    s.x = np.delete(s.x, c.NAMES.index("trace"), axis=2) * 0.25
    reports = {}
    for k, p in enumerate(panels):
        weights = fit(s, k)
        score = p.anchor + np.stack([p.scores[key] for key in ORDER], axis=2) @ weights * 0.25
        r, nll = c.grade(p, score)
        fixed, _ = c.grade(p, score, True)
        _, before = c.grade(p, p.anchor)
        weak, after = c.grade(p, p.anchor + 0.25 * p.scores["weak"])
        rr = dict(held=r, fixed=fixed, base=p.before, weak=weak)
        _, ci = data.contest.common.intervals(
            "history" if not k else "prospective",
            p.family,
            p.cells,
            rr,
            [("held", "base"), ("held", "weak"), ("fixed", "base")],
        )
        reports[p.name] = dict(
            weights=weights.tolist(),
            nll=float(p.weight @ (before - nll) / p.weight[p.live].sum()),
            vs_weak=float(p.weight @ (after - nll) / p.weight[p.live].sum()),
            ci=ci,
            rescue=int(((r == 1) & (p.before < 1)).sum()),
            spoil=int(((r < 1) & (p.before == 1)).sum()),
        )
    return reports


def run(scope):
    require(data.read_receipt(ROOT / "report.json", PRIOR)["code"] == digest(c.__file__), "changed study")
    panels = data.load()
    require(
        data.census(panels) == data.read_receipt(ROOT / "inputs.json", c.PIN)["stats"], "unexpected tapes"
    )
    reports = held(panels)
    result = solve(panels)
    print(result, usage.process(), flush=True)
    data.archive.publish(
        ROOT / "bound.json",
        scope,
        code=digest(__file__),
        prior=PRIOR,
        order=("unchanged", *ORDER),
        bound=result,
        reports=reports,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(scope)
