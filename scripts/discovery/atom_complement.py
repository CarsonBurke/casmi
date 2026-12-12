"""Conditional transport and reader set values on exposed, identical finalists."""

import hashlib
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_complement_inputs as data
from scripts.discovery import head_contest_check as previous
from scripts.discovery.refit_model_data import digest, require

PIN = "08b2630831a9f6908f93a5c45152c2b90e033db298739ebdf6268a0af400c602"
NAMES = ("council", *data.PINS)
RANK = np.arange(15)
SIGMA = 0.35


def grade(p, score, fixed=False):
    idx = np.flatnonzero(p.live)
    y = p.y[idx]
    z = score[idx]
    truth = z[np.arange(len(y)), y, None]
    mask = p.valid[idx].copy()
    if fixed:
        mask &= p.member[idx] == p.member[idx, y, None]
    above = mask & ((z > truth) | ((z == truth) & (y[:, None] > RANK)))
    rank = above.sum(1)
    if fixed:
        rank = np.sort(np.where(mask, RANK, 15), axis=1)[np.arange(len(y)), rank]
    out = p.before.copy()
    out[idx] = np.where(rank == y, p.before[idx], 1 / (1 + rank))
    nll = np.zeros(len(p.y))
    nll[idx] = logsumexp(np.where(mask, z - truth, -np.inf), axis=1)
    return out, nll


def line(p, x):
    """Return an additive event stream for the open rank intervals on (-1,1)."""
    rows = np.flatnonzero(p.live)
    y = p.y[rows]
    g = p.anchor[rows, y, None] - p.anchor[rows]
    d = x[rows, y, None] - x[rows]
    ok = p.valid[rows]
    rank = (((g < d) | ((g == d) & ((d < 0) | ((d == 0) & (y[:, None] > RANK))))) & ok).sum(1)
    change = np.divide(-g, d, out=np.full_like(g, np.inf), where=d != 0)
    i, j = np.where(ok & (np.abs(change) < 1))
    t = change[i, j]
    order = np.lexsort((t, i))
    i, j, t = i[order], j[order], t[order]
    step = -np.sign(d[i, j]).astype(int)
    start = np.r_[0, np.cumsum(np.bincount(i, minlength=len(rows)))]
    cum = np.r_[0, step.cumsum()]
    pre = rank[i] + cum[:-1] - cum[start[i]]
    post = pre + step
    require(np.all((post >= 0) & (post < 15)), "rank event out of range")
    jump = p.weight[rows[i]] * (1 / (1 + post) - 1 / (1 + pre))
    base = p.weight[rows] @ (1 / (1 + rank) - p.before[rows])
    return base, t, jump


def frontier(panels, name):
    events = [line(p, p.scores[name]) for p in panels]
    knots = np.unique(np.concatenate([np.array([-1.0, 0.0, 1.0]), *(e[1] for e in events)]))
    scales = np.r_[0.0, knots[:-1] + np.diff(knots) * 0.5]
    # Remove empty representable intervals between adjacent floating-point crossings.
    valid = np.r_[True, (scales[1:] > knots[:-1]) & (scales[1:] < knots[1:])]
    values = []
    for first, t, jump in events:
        at = np.searchsorted(knots, t)
        curve = first + np.bincount(at, weights=jump, minlength=len(knots)).cumsum()[:-1]
        values.append(np.r_[0.0, curve][valid])
    scales, z = scales[valid], np.stack(values, axis=1)
    best = z.min(1).argmax()
    return dict(
        scale=float(scales[best]),
        gain=z[best].tolist(),
        worst=float(z[best].min()),
        maxima=z.max(0).tolist(),
        scales=scales[z.argmax(0)].tolist(),
    )


def family(p):
    # W1 is a separate clustering system from H1/NP500 text family keys.
    return np.array([("W" if p.name == "w1" else "L") + str(v) for v in p.family])


def covariates(p):
    g = p.anchor - p.anchor[:, :1]
    change = p.member.astype(float) - p.member[:, :1]
    shape = np.broadcast_to(np.log1p(RANK), g.shape)
    head = p.member[:, :1]
    f = (~p.same).astype(float)
    controls = np.stack(
        [g.clip(-12, 0), g.clip(-1, 0), shape, change, f, head * g.clip(-6, 0), head * shape, head * change],
        axis=2,
    )
    c = data.route.contest.Panel(p.d)
    votes = [c.diff[k] for k in (*data.route.contest.data.COLUMNS[-6:], "s2", "prior", "race", "grounded")]
    return controls, np.stack(votes, axis=2)


def stack(panels):
    def cat(key):
        return np.concatenate([getattr(p, key) for p in panels])

    no, legacy = zip(*(covariates(p) for p in panels), strict=True)
    source = np.repeat(np.arange(len(panels)), [len(p.y) for p in panels])
    label = np.concatenate([family(p) for p in panels])
    fold = np.array(
        [int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") % 5 for key in label]
    )
    require(len(np.unique(cat("truth"))) == len(label), "linked answer keys require merging families")
    x = cat("x")
    return SimpleNamespace(
        valid=cat("valid"),
        member=cat("member"),
        x=x - x[:, :1],
        g=cat("anchor"),
        y=cat("y"),
        live=cat("live"),
        w=cat("weight"),
        source=source,
        family=label,
        fold=fold,
        ctrl=np.concatenate(no),
        legacy=np.concatenate(legacy),
    )


def fit_offset(feature, g, y, w, first=0):
    """Ridge with fixed total prior variance under training Fisher normalization."""
    n, k, m = feature.shape
    X = feature.reshape(-1, m)
    prior = np.r_[np.full(first, first), np.full(m - first, m - first)] / SIGMA**2
    i = np.arange(n)

    def func(beta):
        z = g + (X @ beta).reshape(n, k)
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        denom = p.sum(1)
        loss = w @ (np.log(denom) - z[i, y]) + 0.5 * (prior * beta) @ beta
        p /= denom[:, None]
        p[i, y] -= 1
        return loss, X.T @ (p * w[:, None]).ravel() + prior * beta

    result = minimize(func, np.zeros(m), method="L-BFGS-B", jac=True, options=dict(ftol=1e-11))
    require(result.success or np.linalg.norm(result.jac) < 0.001, "conditional optimization")
    return result.x


def transfer(s, train, test, mode):
    i = np.flatnonzero(train & s.live)
    y = s.y[i]
    mask = s.valid[i].copy()
    if mode == "fixed":
        mask &= s.member[i] == s.member[i, y, None]
    src = s.source[i]
    weight = s.w[i].copy()
    weight /= np.bincount(src, weights=weight)[src]
    weight *= len(i) / weight.sum()
    g = np.where(mask, s.g[i], -np.inf)
    pr = softmax(g, axis=1)
    root = (pr * weight[:, None] / weight.sum()) ** 0.5

    def white(a):
        x = a[i]
        return ((x - (x * pr[..., None]).sum(1, keepdims=True)) * root[..., None]).reshape(-1, x.shape[-1])

    def norm(a):
        return a / np.maximum(np.linalg.norm(white(a), axis=0), 1.0e-6)

    c = s.ctrl
    if mode == "legacy":
        c = np.concatenate([c, s.legacy], axis=2)
    c = norm(c)
    f = white(c)
    x = norm(s.x)
    projection = np.linalg.lstsq(f, white(x), rcond=1.0e-8)[0]
    residual = norm(x - c @ projection)
    resid = white(residual)
    require(np.abs(f.T @ resid).max() < 1.0e-6, "nonorthogonal residuals")
    shifts = {}
    coef = {}

    def add(key, X):
        beta = fit_offset(X[i], g, y, weight, c.shape[2] if key.endswith("_plus") else 0)
        shifts[key] = X[test] @ beta
        coef[key] = beta.tolist()

    add(mode, residual)
    if mode != "fixed":
        add(mode + "_only", c)
        add(mode + "_plus", np.concatenate((c, residual), axis=2))
    if mode == "raw":
        add("consensus", norm(residual.mean(2, keepdims=True)))
        for j, name in enumerate(NAMES):
            add("single_" + name, residual[:, :, j : j + 1])
    eig = np.linalg.eigvalsh(resid.T @ resid)
    return shifts, dict(
        n=len(i),
        train=np.bincount(src, minlength=3).tolist(),
        test=int(test.sum()),
        effective=float(eig.sum() ** 2 / (eig @ eig)),
        eigen=(eig[::-1] / eig.sum()).tolist(),
        coef=coef,
    )


def predict(panels):
    s = stack(panels)
    out = {}
    summary = {}
    for scope, col, n in [("external", s.source, 3), ("pooled", s.fold, 5)]:
        for k in range(n):
            test = col == k
            train = ~np.isin(s.family, s.family[test])
            require(not (train & test).any(), "leaked label")
            for mode in ("raw", "legacy", "fixed"):
                pred, doc = transfer(s, train, test, mode)
                summary[f"{scope}_{k}_{mode}"] = doc
                for name, x in pred.items():
                    z = out.setdefault(scope + "_" + name, np.full_like(s.g, np.nan))
                    z[test] = x
    require(all(np.isfinite(z).all() for z in out.values()), "nonfinite response")
    for k, p in enumerate(panels):
        p.effects = {key: z[s.source == k] for key, z in out.items()}
        p.effects["equal"] = sum(p.scores[t] for t in ("weak", "amplitude", "trace")) / 12
    return summary


def matched(p):
    c = data.route.contest.Panel(p.d)
    old = previous.paired(c)
    keys = (*data.route.contest.data.COLUMNS[-6:],)
    seen = np.logical_and.reduce([np.isfinite(p.d[k]) for k in keys])
    use = c.live & seen & seen[:, :1]
    eligible = use & c.head[:, None]
    values = dict(physical=c.diff["physical"])
    for k, x in {**p.scores, **p.effects}.items():
        values[k] = x - x[:, :1]
    m = np.stack(list(values.values()), axis=-1)
    scores = []
    for i, j in zip(*np.where(use & c.truth), strict=True):
        dist = np.abs(c.gap[:, j] - c.gap[i, j])
        control = np.flatnonzero(eligible[:, j] & (p.member[:, j] == p.member[i, j]) & (dist <= 0.5))
        chosen = control[dist[control].argsort(kind="stable")[:10]]
        if len(chosen):
            scores.append(0.5 + 0.5 * np.sign(m[i, j] - m[chosen, j]).mean(0))
    result = dict(zip(values, np.mean(scores, axis=0).tolist(), strict=True))
    require(
        len(scores) == old["matched"] and abs(result["physical"] - old["concordance"]["physical"]) < 1e-9,
        "match drift",
    )
    return dict(n=len(scores), auc=result)


def report(p):
    baseline, nll = grade(p, p.anchor)
    require(np.array_equal(baseline, p.before), "base drift")
    _, cond = grade(p, p.anchor, True)
    metrics, prices = {}, dict(base=p.before)
    oracle = p.before.copy()
    fixed = p.before.copy()
    stand = p.before.copy()
    first = []
    idx = np.flatnonzero(p.live)
    same = p.member[idx, p.y[idx]] == p.member[idx, 0]
    listed = p.member[idx, p.y[idx]]

    def record(name, z, hold=False):
        rr, ls = grade(p, z, hold)
        prices[name] = rr
        delta = p.weight * (rr - p.before)
        rescue = (p.before < 1) & (rr == 1)
        spoil = (p.before == 1) & (rr < 1)
        ref = cond if hold else nll
        metrics[name] = dict(
            delta=float(delta.sum()),
            gain_nll=float((p.weight @ (ref - ls)) / p.weight[idx].sum()),
            rescued=int(rescue.sum()),
            spoiled=int(spoil.sum()),
            same=float(delta[idx[same]].sum()),
            cross=float(delta[idx[~same]].sum()),
            listed=float(delta[idx[listed]].sum()),
            generated=float(delta[idx[~listed]].sum()),
        )
        return rr

    for k, v in p.scores.items():
        z = p.anchor + 0.25 * v
        rr = record("issued_" + k, z)
        first.append(rr == 1)
        oracle = np.maximum(oracle, rr)
        fixed = np.maximum(fixed, grade(p, z, True)[0])
        stand = np.maximum(stand, grade(p, v)[0])
    for key, effect in p.effects.items():
        record(key, p.anchor + effect, key.endswith("_fixed"))
    for role in ("external", "pooled"):
        record(role + "_swap", p.anchor + p.effects[role + "_raw"], True)
    record("equal_fixed", p.anchor + p.effects["equal"], True)
    prices.update(
        oracle=oracle, oracle_fixed=fixed, standalone=stand, ceiling=np.where(p.live, 1.0, p.before)
    )
    votes = np.stack(first)
    repairs = (p.before < 1) & votes.any(0)
    harms = (p.before == 1) & ~votes.all(0)
    margins = np.stack([v - v[:, :1] for v in p.scores.values()], axis=-1)
    focus = p.valid & (RANK > 0) & (p.anchor[:, :1] - p.anchor <= 1.5)
    corr = np.corrcoef(margins[focus], rowvar=False)
    require(np.isfinite(corr).all(), "constant score")
    corr_pairs = corr[np.triu_indices_from(corr, 1)]
    tests = ["equal", "equal_fixed"] + [
        s + "_" + k
        for s in ("external", "pooled")
        for k in (
            "raw",
            "consensus",
            "fixed",
            "swap",
            "raw_only",
            "raw_plus",
            "legacy",
            "legacy_only",
            "legacy_plus",
        )
    ]
    pairs = (
        [(k, "base") for k in tests]
        + [
            (s + "_" + k + "_plus", s + "_" + k + "_only")
            for s in ("external", "pooled")
            for k in ("raw", "legacy")
        ]
        + [(s + "_raw", s + "_consensus") for s in ("external", "pooled")]
    )
    subset = {k: prices[k] for k in ["base", *tests]}
    _, ci = data.contest.common.intervals(
        "history" if p.name == "w1" else "prospective", p.family, p.cells, subset, pairs
    )
    aggregate = {
        k: float(p.weight @ (v - p.before))
        for k, v in prices.items()
        if k in ("oracle", "oracle_fixed", "standalone", "ceiling")
    }
    aggregate.update(
        would_rescue=int(repairs.sum()),
        would_spoil=int(harms.sum()),
        single_rescue=int((repairs & (votes.sum(0) == 1)).sum()),
        single_spoil=int((harms & ((~votes).sum(0) == 1)).sum()),
        same_misses=int(((p.y[idx] > 0) & same).sum()),
        cross_misses=int(((p.y[idx] > 0) & ~same).sum()),
        correlations=np.quantile(corr_pairs, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        focus=int(focus.sum()),
    )
    return dict(base=p.expected, metrics=metrics, oracle=aggregate, matched=matched(p), ci=ci)


def main(scope):
    spec = data.read_receipt(data.ROOT / "inputs.json", PIN)
    require(spec["code"] == digest(data.__file__), "census changed")
    panels = data.load()
    require(spec["stats"] == data.census(panels), "input drift")
    fits = predict(panels)
    curves = {}
    for name in NAMES:
        result = frontier(panels, name)
        for i, p in enumerate(panels):
            for t, expect in [
                (result["scale"], result["gain"][i]),
                (result["scales"][i], result["maxima"][i]),
            ]:
                actual = grade(p, p.anchor + t * p.scores[name])[0]
                require(abs(p.weight @ (actual - p.before) - expect) < 1e-9, "line replay " + name)
        curves[name] = result
    reports = {p.name: report(p) for p in panels}
    for name, r in reports.items():
        print(name, r["oracle"], r["metrics"]["external_raw"], flush=True)
    data.archive.publish(
        data.ROOT / "report.json",
        scope,
        pin=PIN,
        code=digest(__file__),
        fits=fits,
        lines=curves,
        reports=reports,
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        main(scope)
