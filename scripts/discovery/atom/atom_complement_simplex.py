"""Exposed capacity over convex prices of two weak-peak readers and amplitude."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_complement as c
from scripts.discovery.refit_model_data import digest, require

data = c.data
ORDER = ("weak", "amplitude", "censor")
ROOT = data.ROOT
PIN = "59fec8e619cabdb16a1c655b6b205ee21a7267431e44ddc5a59fd5063a7897c4"


def tape(p):
    return np.stack([p.scores[k] for k in ORDER], axis=2) * 0.25


def intersections(events):
    """Traverse each separating line and the boundary, perturbing each segment to both open sides."""
    axes = np.vstack([np.eye(3), events])
    axes = axes / np.abs(axes).max(1, keepdims=True)
    # Each Cartesian point is homogeneous in the three barycentric coefficients.
    yield np.eye(3)
    for k, line in enumerate(axes):
        meet = np.cross(line, axes)
        scale = meet.sum(1)
        ok = np.abs(scale) > 1e-14
        v = meet[ok] / scale[ok, None]
        v = v[(v >= -1e-13).all(1)]
        if len(v) < 2:
            continue
        dim = np.argmax(np.ptp(v, axis=0))
        v = v[np.argsort(v[:, dim])]
        center = (v[1:] + v[:-1]) * 0.5
        center = center[np.diff(v[:, dim]) > 1e-13]
        if not len(center):
            continue
        if k < 3:
            edge = np.maximum(center, 0.0)
            edge[:, k] = 0
            yield edge / edge.sum(1, keepdims=True)
        normal = line - line.mean()
        den = normal @ axes.T
        for sign in (1, -1):
            for j in range(0, len(center), 256):
                x = center[j : j + 256]
                delta = x @ axes.T
                step = np.divide(
                    -delta, sign * den, out=np.full_like(delta, np.inf), where=np.abs(den) > 1.0e-15
                )
                step[(step <= 1.0e-14) | (np.abs(delta) < 1.0e-14)] = np.inf
                step[:, k] = np.inf
                distance = step.min(1)
                # Only inward perturbations of a boundary segment can be inside.
                distance = np.where(np.isfinite(distance), distance, 1.0)
                points = x + sign * 0.5 * distance[:, None] * normal
                inside = (points > 0).all(1)
                if inside.any():
                    yield points[inside]


def geometry(p, fixed=False):
    a = np.flatnonzero(p.live)
    y = p.y[a]
    z = p.anchor[a, :, None] + tape(p)[a]
    margin = z - z[np.arange(len(a)), y, None]
    use = p.valid[a] & (y[:, None] != c.RANK)
    if fixed:
        use &= p.member[a] == p.member[a, y, None]
    before = y[:, None] > c.RANK
    ahead = ((margin > 0) | ((margin == 0) & before[..., None])) & use[..., None]
    move = ahead.any(-1) & ~ahead.all(-1)
    row, pos = np.where(move)
    known = ahead.all(-1).sum(1)
    group = np.unique(row)
    idx = np.searchsorted(group, row)
    slotmask = p.valid[a]
    if fixed:
        slotmask = slotmask & (p.member[a] == p.member[a, y, None])
    slots = np.sort(np.where(slotmask, c.RANK, 15), axis=1)
    rank = slots[np.arange(len(a)), known]
    gain = p.weight[a] @ (1 / (rank + 1) - p.before[a])

    def value(weights):
        scores = margin[row, pos] @ weights.T
        wins = (scores > 0) | ((scores == 0) & before[row, pos, None])
        counts = np.zeros((len(group), len(weights)), np.int32)
        np.add.at(counts, idx, wins)
        new = slots[group[:, None], known[group, None] + counts]
        change = 1 / (new + 1) - 1 / (rank[group, None] + 1)
        return gain + p.weight[a[group]] @ change

    return margin[row, pos], value


def oracle(panels, fixed=False):
    pairs = [geometry(p, fixed) for p in panels]
    lines = np.concatenate([m for m, _ in pairs])
    best = np.full(4, -1.0)
    where = np.zeros((4, 3))
    balance = np.zeros((4, 3))
    probes = 0
    for points in intersections(lines):
        for start in range(0, len(points), 256):
            t = points[start : start + 256]
            probes += len(t)
            m = np.stack([score(t) for _, score in pairs], axis=1)
            grade = np.c_[m, m.min(1)]
            j = grade.argmax(0)
            current = grade[j, np.arange(4)]
            improve = current > best + 1e-13
            best[improve] = current[improve]
            where[improve] = t[j[improve]]
            balance[improve] = m[j[improve]]
    for w, expected in zip(where, balance, strict=True):
        for p, result in zip(panels, expected, strict=True):
            rr, _ = c.grade(p, p.anchor + tape(p) @ w, fixed)
            require(abs(p.weight @ (rr - p.before) - result) < 1e-9, "inconsistent witness")
    return dict(
        rows=[len(m) for m, _ in pairs],
        probes=probes,
        maxima=best.tolist(),
        coef=where.tolist(),
        gain=balance.tolist(),
    )


def fit(panels, target):
    blocks = []
    for p in panels:
        active = p.live & ~np.isin(c.family(p), c.family(target))
        if active.any():
            w = p.weight[active]
            x = tape(p)[active]
            g = np.where(p.valid[active], p.anchor[active], -np.inf)
            blocks.append((x, g, p.y[active], w / w.sum()))

    def value(beta):
        loss = 0.0
        grad = 0.0
        for x, g, y, w in blocks:
            score = x @ beta + g
            true = score[np.arange(len(y)), y, None]
            cost = score - true
            loss += w @ logsumexp(cost, 1)
            prob = softmax(cost, axis=1)
            prob[np.arange(len(y)), y] -= 1
            grad += np.einsum("i,ij,ijk->k", w, prob, x)
        return loss, grad

    opt = minimize(
        value,
        np.full(3, 1 / 3),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 3,
        constraints=dict(type="eq", fun=lambda x: x.sum() - 1, jac=lambda x: np.ones_like(x)),
        jac=True,
        tol=1e-11,
    )
    require(opt.success, "simplex fit")
    return opt.x


def readout(panels, s, panel_id):
    p = panels[panel_id]
    w = fit(panels, p)
    basis = tape(p)
    a = np.array([2 / 3, 1 / 3, 0])
    weights = dict(
        weak=[1, 0, 0],
        amp=[0, 1, 0],
        censor=[0, 0, 1],
        equal=np.full(3, 1 / 3),
        two=a,
        pair=[0.5, 0.5, 0],
        held=w,
    )
    p.effects = {k: basis @ q for k, q in weights.items()}
    p.effects["original"] = (p.scores["weak"] + p.scores["amplitude"] + p.scores["trace"]) / 12
    test = s.source == panel_id
    train = ~np.isin(s.family, s.family[test])
    for mode in ("dedup", "legacy", "fixed"):
        pred, _ = c.transfer(s, train, test, mode)
        p.effects.update(pred)
    rr = {"base": p.before}
    _, nll = c.grade(p, p.anchor)
    report = {}
    for k, u in p.effects.items():
        key = p.anchor + u
        a, ls = c.grade(p, key)
        b, _ = c.grade(p, key, True)
        rr[k] = a
        report[k] = dict(
            delta=float(p.weight @ (a - p.before)),
            fixed=float(p.weight @ (b - p.before)),
            gain_nll=float((p.weight @ (nll - ls)) / p.weight[p.live].sum()),
            rescue=int(((a == 1) & (p.before < 1)).sum()),
            spoil=int(((a < 1) & (p.before == 1)).sum()),
        )
    pairs = [(k, r) for k in ("equal", "two", "pair", "held") for r in ("base", "weak")]
    _, ci = data.contest.common.intervals(
        "history" if panel_id == 0 else "prospective", p.family, p.cells, rr, pairs
    )
    return dict(
        aliases=float(np.max(abs(p.scores["trace"] - p.scores["weak"]))),
        weight=w.tolist(),
        report=report,
        ci=ci,
        matched=c.matched(p),
    )


def main(scope):
    prior = data.read_receipt(ROOT / "report.json", PIN)
    require(prior["code"] == digest(c.__file__), "different primary")
    panels = data.load()
    require(
        data.census(panels) == data.read_receipt(ROOT / "inputs.json", c.PIN)["stats"], "different inputs"
    )
    s = c.stack(panels)
    s.x = np.delete(s.x, c.NAMES.index("trace"), axis=2)
    reports = {p.name: readout(panels, s, k) for k, p in enumerate(panels)}
    curves = [oracle(panels, v) for v in (False, True)]
    print(curves, usage.process(), flush=True)
    data.archive.publish(
        ROOT / "simplex.json",
        scope,
        code=digest(__file__),
        prior=PIN,
        curves=curves,
        reports=reports,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        main(scope)
