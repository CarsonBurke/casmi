"""Where correct edits are lost as they compete against all other retrieved donors."""

import numpy as np
from scipy.special import logsumexp

from casmi import metric, usage
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import novel_site_mix as mix
from scripts.discovery import rel_completion_branch_scale as scale
from scripts.discovery import rel_completion_placement_grade as earlier
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import require

GRAPH = "179e6614504070857c6cc9af593d172f6843c536c994043cec6c66f481f3e419"
SCALE = "3b4481ae52068dd4c61e4c8fc35cc860481c44fe782609233229a8e937938068"
ARMS = scale.ARMS
PAIR = ARMS.index("paired")
CONTRASTS = [(arm, "native") for arm in ARMS[1:]] + [("paired", "one")]
ROUTES = ("correct", "same roster", "same parent", "same formula", "cross formula")
READ = ("actual", "same formula", "perfect positive")
K = (1, 4, 8, 16, 32)


def expand(head, counts):
    ptr = np.r_[0, counts.cumsum()]
    return ptr, np.repeat(head - ptr[:-1], counts) + np.arange(ptr[-1])


def reconcile(h, q, active, counts, hit, lp):
    """Compare every legal control price, including competitors that are not answers."""
    keys = np.column_stack((h["owner"][q["row"][active]], h["sid"][q["row"][active]], q["rule"][active]))
    look = {tuple(k): i for i, k in enumerate(keys)}
    require(len(look) == len(keys), "duplicate positive operator")
    restored = np.zeros_like(lp, dtype=float)
    seen = np.zeros(len(counts), bool)
    done = np.zeros_like(seen)
    ptr = np.r_[0, counts.cumsum()]
    tape = earlier.receipts()
    cols = [earlier.ARMS.index(a) for a in ARMS]
    for i in range(len(tape)):
        d, z = earlier.roster(tape, i)
        take = np.flatnonzero((d["rule"] >= 0) & d["broad"])
        if not len(take):
            continue
        source = np.column_stack((d["owner"][take], d["parent"][take], d["rule"][take]))
        targets = np.array([look.get(tuple(k), -1) for k in source])
        rows, target = take[targets >= 0], targets[targets >= 0]
        require(
            np.array_equal(d["target"][rows], hit[target])
            and np.array_equal(d["counts"][rows], counts[target])
            and not done[target].any(),
            "different earlier positive roster order or target",
        )
        seen[target] = d["unseen"][rows]
        done[target] = True
        previous = np.r_[0, d["counts"].cumsum()]
        _, src = expand(previous[rows], counts[target])
        _, dst = expand(ptr[target], counts[target])
        restored[dst] = z[src][:, cols]
    require(done.all(), "missing previous control")
    restored -= np.repeat(np.logaddexp.reduceat(restored, ptr[:-1], axis=0), counts, axis=0)
    diff = np.abs(restored - lp)
    drift = dict(
        paired=int(len(counts)),
        choices=len(lp),
        maximum=diff.max(0).tolist(),
        over_1e4=(diff > 1e-4).sum(0).tolist(),
        mean=diff.mean(0).tolist(),
    )
    return seen, drift


def conditional(lp, widths, hit):
    ptr = np.r_[0, widths.cumsum()]
    offsets = ptr[:-1]
    rows = np.repeat(np.arange(len(widths)), widths)
    answer = offsets + hit
    require(
        (widths > 0).all() and (hit >= 0).all() and (hit < widths).all() and ptr[-1] == len(lp),
        "unknown physical choice",
    )
    z = lp.astype(float)
    scores = z[answer]
    above, tied = metric.place(z, scores[rows])
    a, b = (np.add.reduceat(x, offsets, dtype=np.int32, axis=0) for x in (above, tied))
    rr, (first, *reach) = earlier.ranks(a, b)
    p = np.exp(z)
    mass = np.add.reduceat(p, offsets, axis=0)
    require(np.abs(mass - 1).max() < 1e-5, "loss of conditional mass")
    p /= mass[rows]
    top = np.maximum.reduceat(p, offsets, axis=0)
    at = p[answer]
    brier = 1 - 2 * at + np.add.reduceat(p * p, offsets, axis=0)
    values = np.stack((first, rr, -scores, at, brier, top, top - first, *reach), 2)
    cutoff = earlier.retention(p[:, PAIR], rows, ptr, answer)
    return values, a + b, cutoff


def summarize(values, widths, owner, family, keep, cutoff, infer=False):
    owners, inv, counts = np.unique(owner[keep], return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv]
    mean = np.zeros((len(owners), *values.shape[1:]))
    np.add.at(mean, inv, values[keep] * w[:, None, None])
    out = dict(
        n=len(owners),
        families=len(np.unique(family[owners])),
        questions=len(inv),
        width=float(w @ widths[keep] / len(owners)),
        means={
            arm: dict(zip(earlier.METRICS, v.tolist(), strict=True))
            for arm, v in zip(ARMS, mean.mean(0), strict=True)
        },
        p90=(w @ cutoff[keep] / len(owners)).tolist(),
    )
    if infer:
        pairs = np.array([(ARMS.index(a), ARMS.index(b)) for a, b in CONTRASTS])
        delta = mean[:, pairs[:, 0]] - mean[:, pairs[:, 1]]
        _, ci = round_grade.intervals(family[owners], delta.reshape(len(owners), -1, 1), draws=4096)
        ci = ci.reshape((*delta.shape[1:], 2))
        out["intervals"] = {
            f"{a}-{b}": dict(zip(earlier.METRICS, band.tolist(), strict=True))
            for (a, b), band in zip(CONTRASTS, ci, strict=True)
        }
    return out


def proposals(owner, rank, named, cutoff):
    out = {}
    n = len(named)
    best = np.full((n, len(ARMS)), 10000, np.int32)
    np.minimum.at(best, owner, rank)
    p90 = np.zeros(n, bool)
    np.logical_or.at(p90, owner, cutoff[:, 2] != 0)
    out["total"] = int(named.sum())
    out["survived_p90"] = int(p90[named].sum())
    for j, mode in enumerate(ARMS):
        out[mode] = [(best[named, j] <= k).sum().item() for k in K]
    return out


def route(code, truth, same_parent, same_formula):
    if (truth[code]).any():
        return 1
    if (same_parent[code]).any():
        return 2
    if (same_formula[code]).any():
        return 3
    return 4


def credit(logp, correct):
    a, b = metric.place(logp, logp[correct])
    rr = metric.expected_rr(a.sum(), b.sum() - 1)
    return float(rr), float(a.sum() == 0) / b.sum()


def compete(logp, code, owner, same_parent, same_formula, hit, correct, prior, sites):
    """Freeze every other question and give the correct alternatives their full question mass."""
    truth = hit >= 0
    higher = np.flatnonzero(metric.place(logp, logp[correct])[0])
    winner = np.argmax(logp) if len(higher) else correct
    winner_route = route(owner[code == winner], truth, same_parent, same_formula) if winner != correct else 0
    relevant = np.zeros(len(logp), bool)
    relevant[code[same_formula[owner]]] = True
    require(relevant[correct], "answer formula absent")
    target = np.where(relevant, logp, -np.inf)
    positive = truth[owner]
    p = np.exp(prior - logsumexp(prior))
    marginal = np.exp(logp.astype(float))
    graph = code[positive]
    rows = owner[positive]
    local = np.exp(sites.astype(float))
    conditional = np.bincount(rows, weights=local, minlength=len(prior))
    local /= conditional[rows]
    contribution = local * p[rows]
    require(
        abs(contribution[graph == correct].sum() - marginal[correct]) <= 1e-5 * marginal[correct],
        "different graph price for true operators",
    )
    mass = p[truth].sum()
    survive = marginal[correct] / mass
    np.subtract.at(marginal, graph, contribution)
    marginal[correct] = mass
    ideal = np.log(marginal.clip(min=1e-300))
    return dict(
        route=winner_route,
        support=mass,
        retention=survive,
        truth=float(np.exp(logp[correct])),
        credit=np.array([credit(v, correct) for v in (logp, target, ideal)]),
    )


def pressure(q, h, y, starts, site, graph, nominal):
    row = q["row"]
    answers = np.flatnonzero(y["assigned"] >= 0)
    reports = []
    for u in answers:
        lo, hi = q["ptr"][u : u + 2]
        a, b = q["boundary"][u : u + 2]
        p = slice(lo, hi)
        ptr = q["offsets"][lo : hi + 1]
        owners = np.repeat(np.arange(hi - lo), np.diff(ptr))
        children = q["code"][ptr[0] : ptr[-1]] - a
        hit = y["hit"][p]
        positive = np.flatnonzero(hit >= 0)
        donors = h["sid"][row[p]]
        formula = h["target"][row[p]]
        require(
            np.all(formula[positive] == formula[positive[0]])
            and np.all(children[ptr[positive] - ptr[0] + hit[positive]] == y["assigned"][u] - a),
            "inconsistent physical truth",
        )
        _, positions = expand(starts[lo + positive], q["width"][lo + positive])
        reports.append(
            compete(
                graph[a:b],
                children,
                owners,
                np.isin(donors, donors[positive]),
                formula == formula[positive[0]],
                hit,
                y["assigned"][u] - a,
                nominal[p],
                site[positions],
            )
        )
    return dict(owners=answers, **{name: np.stack([r[name] for r in reports]) for name in reports[0]})


def pressure_summary(result, panel, degree, singleton):
    row = result["owners"]
    chosen = panel[row]
    z = result["credit"][chosen]
    out = dict(
        n=len(z),
        credit=dict(zip(READ, z.mean(0).tolist(), strict=True)),
        all_rr=dict(zip(READ, (z[:, :, 0].sum(0) / panel.sum()).tolist(), strict=True)),
        routes=dict(
            zip(ROUTES, np.bincount(result["route"][chosen], minlength=len(ROUTES)).tolist(), strict=True)
        ),
        masses={
            key: np.r_[result[key][chosen].mean(), np.percentile(result[key][chosen], [10, 50, 90])].tolist()
            for key in ("support", "retention", "truth")
        },
    )
    for key, which in dict(one=degree[row] == 1, many=degree[row] > 1, forced=singleton[row]).items():
        use = chosen & which
        if use.any():
            out[key] = dict(
                n=int(use.sum()),
                credit=result["credit"][use].mean(0).tolist(),
                support=float(result["support"][use].mean()),
                truth=float(result["truth"][use].mean()),
            )
    return out


def audit():
    _, ptr, lp = mix.placement.load(mix.SITE)
    _, graph = mix.load(GRAPH)
    _, q = mix.physical.load(mix.PHYSICAL)
    _, h = mix.physical.supply.load(mix.physical.PARENTS)
    _, model = mix.fit.load(mix.OPERATOR)
    z = scale.partition(SCALE)
    require(
        mix.SITE == scale.PRICES and np.array_equal(np.isfinite(z).all(1), np.diff(ptr) > 0),
        "incomplete absolute alternatives",
    )
    del z
    start = mix.axis(q, ptr)
    _, y = mix.fit.labels.load(mix.fit.TARGETS)
    active = np.flatnonzero(y["hit"] >= 0)
    owner, widths, hit = q["owner"][active], q["width"][active], y["hit"][active]
    _, ix = expand(start[active], widths)
    eligible = lp[ix]
    seen, drift = reconcile(h, q, active, widths, hit, eligible)
    values, rank, cutoff = conditional(eligible, widths, hit)
    degree = np.where(y["assigned"] >= 0, q["degree"][y["assigned"]], 0)
    singleton = np.ones(len(degree), bool)
    singleton[owner[widths > 1]] = False
    require(
        np.array_equal(np.flatnonzero(degree > 0), np.unique(owner))
        and np.array_equal(h["owner"][q["row"][active]], h["who"][owner]),
        "missing owner or support",
    )
    prior = dict(reference=q["reference"], uniform=model["score"][mix.PARENTS.index("uniform") - 1])
    pressure_by_method = {}
    for key, nominal in prior.items():
        col = mix.ARMS.index((key, "paired"))
        pressure_by_method[key] = pressure(q, h, y, start, lp[:, PAIR], graph[:, col], nominal)
    reports = {}
    for kind, panel in dict(natural=~y["indexed"], omitted=y["indexed"]).items():
        chosen = panel[owner]
        nontrivial = chosen & (widths > 1)
        out = reports[kind] = dict(
            reached=int((panel & (degree > 0)).sum()),
            multiple=int((panel & (degree > 1)).sum()),
            retention=proposals(owner, rank, panel, cutoff),
            pressure={
                key: pressure_summary(a, panel, degree, singleton) for key, a in pressure_by_method.items()
            },
        )
        for name, keep in dict(
            all=chosen, primary=nontrivial, unseen=nontrivial & seen, observed=nontrivial & ~seen
        ).items():
            if keep.any():
                out[name] = summarize(values, widths, owner, y["family"], keep, cutoff, name == "primary")
        print(
            kind,
            out["primary"]["n"],
            {k: round(v["rr"], 6) for k, v in out["primary"]["means"].items()},
            out["primary"]["intervals"]["paired-native"]["rr"],
            out["retention"],
            flush=True,
        )
        print(kind, out["pressure"]["reference"]["routes"], out["pressure"]["reference"]["credit"])
    return dict(
        prices=mix.SITE,
        scales=SCALE,
        graph=GRAPH,
        truth=mix.fit.TARGETS,
        model=mix.binding(),
        interpretation=grammar.digest(__file__),
        controls=drift,
        budgets={str(k): int(np.minimum(q["width"], k).sum()) for k in K},
        reports=reports,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    dest = scale.ROOT.parent / "grade.json"
    require(not dest.exists(), "duplicate conditional grade")
    with usage.Scope() as scope:
        result = audit()
    print(result["controls"], usage.process(), scope.report())
    grammar.stamp(dest, dict(**result, usage=usage.process(), scope=scope.report()))
