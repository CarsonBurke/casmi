"""Plan new development comparisons from published aggregate paired uncertainties.

No owner scores or public targets enter the calculation. A target is a positive
paired change in mean RR@25. The success event is a strictly positive lower
endpoint of a two-sided interval. Planning holds the menu and the variance
profile fixed. Neither assumption makes a reused panel independent.
"""

from __future__ import annotations

import json
from collections import defaultdict
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from casmi.eval import cumulative
from casmi.eval.replay import require
from casmi.usage import process

POSTERIOR = "tmp/rival_attention_20261211/canonical/leaderboard.json"
POSTERIOR_SHA = "ae5b04406c4ca32d1188470703e813aef71fb3a64eb33a6bc7e95d3791cd3720"
HISTORICAL = "tmp/paired_deltas_20261211/report.json"
HISTORICAL_SHA = "d2b87a65afd0be58f3daf49642b6b123baf8be5d20c84243f4daadedac1c311a"
EFFECT = np.array([0.005, 0.01, 0.03, 0.06])
WEIGHTS = (0.15, 0.39)
Z80 = ndtri(0.8)
Z95 = ndtri(0.975)
MEMBER = "v13_C1C2"
CONTROL = "fit/source_open"


def _aggregate(path, sha):
    raw = path.read_bytes()
    require(cumulative.digest(raw) == sha, f"changed aggregate {path}")
    return json.loads(raw)


def _errors(se):
    values = np.asarray(se, float)
    require(np.isfinite(values).all() and (values >= 0).all(), "invalid paired SE")
    return values


def plan(se, critical, families, residual=0.0):
    """A fixed adverse shift consumes part of the effect, even with infinite data."""
    s = _errors(se)
    require(s.ndim == 1 and families > 0 and critical > 0 and residual >= 0, "invalid plan")
    s = s[s > 0]
    result = {"usable": len(s), "constant": len(se) - len(s)}
    if not len(s):
        return result
    mde = (critical + Z80) * s
    typical, upper = np.quantile(mde, [0.5, 0.9])
    effective = EFFECT - residual
    p = ndtr(effective[:, None] / s - critical)

    def required(threshold):
        return [int(np.ceil(families * (threshold / d) ** 2)) if d > 0 else None for d in effective]

    return dict(
        **result,
        mde80_median=float(typical + residual),
        mde80_p90=float(upper + residual),
        power_median=np.median(p, axis=1).tolist(),
        n_power80=(p >= 0.8).sum(axis=1).tolist(),
        families_at_median=required(typical),
        families_at_p90=required(upper),
    )


def joint_bounds(se, critical):
    """Bound simultaneous detection for each row without assuming independent endpoints."""
    s = _errors(se)
    require(s.ndim == 2 and s.shape[1] >= 2 and critical > 0, "missing paired endpoints")
    s = s[(s > 0).all(axis=1)]
    if not len(s):
        return dict(usable=0)
    p = ndtr(EFFECT[:, None, None] / s - critical)
    lower = np.maximum(0, 1 - (1 - p).sum(axis=-1))
    upper = p.min(axis=-1)
    return dict(
        usable=len(s),
        median_lower=np.median(lower, axis=1).tolist(),
        median_upper=np.median(upper, axis=1).tolist(),
        n_power80_lower=(lower >= 0.8).sum(axis=1).tolist(),
        n_power80_upper=(upper >= 0.8).sum(axis=1).tolist(),
    )


def mixture_se(member, masked, exact, weight):
    """Recover cross-stratum covariance from three SEs on the same family draws."""
    a, b, c = _errors([member, masked, exact])
    require(0 <= weight <= 1, "invalid masked share")
    cov = (c**2 - (0.85 * a) ** 2 - (0.15 * b) ** 2) / (2 * 0.85 * 0.15)
    require(np.all(abs(cov) <= a * b + 1e-13), "incompatible bootstrap variances")
    v = ((1 - weight) * a) ** 2 + (weight * b) ** 2 + 2 * weight * (1 - weight) * cov
    return np.sqrt(np.maximum(0, v))


def allocate(scales, critical, weights=WEIGHTS, *, required_endpoints=1):
    """Minimize the worst projected variance with independent member and masked families.

    For member share x, total families times variance at masked weight w is
    ((1-w) A)^2 / x + (w B)^2 / (1-x). This is convex in w, so only the two
    endpoints matter. Their envelope minimizes at a stationary point of one
    curve or at the interior crossing. Round the two family quotas up separately.
    """
    a, b = _errors(scales)
    low, high = weights
    require(
        0 < low <= high < 1 and a > 0 and b > 0 and critical > 0 and required_endpoints >= 1,
        "unsupported design",
    )

    def worst(x):
        return max(((1 - w) * a) ** 2 / x + (w * b) ** 2 / (1 - x) for w in weights)

    x_candidates = [(1 - w) * a / ((1 - w) * a + w * b) for w in weights]
    x_candidates.append((2 - low - high) * a**2 / ((2 - low - high) * a**2 + (low + high) * b**2))
    x = min(x_candidates, key=worst)
    # If every endpoint must pass, bound their combined failure probability
    # without assuming independence between prior views or class mixtures.
    per_endpoint = 1 - 0.2 / required_endpoints
    size = worst(x) * ((critical + ndtri(per_endpoint)) / EFFECT) ** 2
    return dict(
        required_endpoints=required_endpoints,
        marginal_power=per_endpoint,
        member_fraction=float(x),
        member_families=np.ceil(size * x).astype(int).tolist(),
        masked_families=np.ceil(size * (1 - x)).astype(int).tolist(),
        cost_ratio_vs_85_15=float(worst(x) / worst(0.85)),
    )


def _posterior(board, history, design, future):
    """Match the 118 journal entries to their fixed-slate multi-endpoint grades."""
    trials = board["candidates"]
    critical = board["joint_critical95"]
    families = board["n_families"]
    require(
        board["all_registered_scores_complete"]
        and board["all_sealed_grades_verified"]
        and len(trials) == board["n_choices"] == 40
        and board["n_fits"] == 41
        and families == len(np.unique(design.families)),
        "posterior coverage changed",
    )
    matched = {}
    for name, grades in trials.items():
        for label, mode, ref in (
            ("v32", "full", "v32"),
            ("source", "full", "source_open"),
            ("source cleared", "cleared", "source_open"),
        ):
            if name == CONTROL and ref == "source_open":
                continue
            key = f"{name} vs {label}"
            matched[key] = {k: v[ref] for k, v in grades[mode].items()}
            require(
                abs(matched[key]["exact"]["delta"] - history["prefix"][key]["delta"]) < 1e-10,
                "different posterior contrast",
            )
    require(matched.keys() == history["prefix"].keys(), "incomplete posterior menu")
    cells = next(iter(matched.values())).keys()
    errors = {k: np.array([entry[k]["se"] for entry in matched.values()]) for k in cells}
    n = [len(np.unique(design.families[g])) for g in (design.member, ~design.member)]
    scales = [
        float(s.max() * sqrt(count)) for s, count in zip((errors[MEMBER], errors["c3"]), n, strict=True)
    ]
    a, b = (np.array([v[k]["delta"] for v in matched.values()]) for k in (MEMBER, "c3"))
    mixed = {}
    for w in WEIGHTS:
        s = mixture_se(errors[MEMBER], errors["c3"], errors["exact"], w)
        mixed[str(w)] = dict(
            **plan(s, critical, families),
            reversed_vs_exact=int((((1 - w) * a + w * b) * (0.85 * a + 0.15 * b) < 0).sum()),
        )

    def paired(key):
        return [
            [v[mode][key]["source_open"]["se"] for mode in ("full", "cleared")]
            for name, v in trials.items()
            if name != CONTROL
        ]

    # These use the 8,192 draws that set the journal cutoff. The separate
    # joint diagnostic above used 16,384 draws and a different random stream.
    registered_pairs = [
        [history["prefix"][f"{name} vs {ref}"]["paired_se"] for ref in ("source", "source cleared")]
        for name in trials
        if name != CONTROL
    ]
    return dict(
        choices=len(trials),
        fits=board["n_fits"],
        counts=board["n_by_cell"],
        joint_critical=critical,
        simultaneous_tests=board["joint_tests"],
        # Class comparisons use the wider, archived all-slice cutoff.
        by_cell={key: plan(s, critical, families) for key, s in errors.items()},
        absent_mix=mixed,
        matched_full_and_cleared={k: joint_bounds(paired(k), critical) for k in ("exact", "v13_C2", "c3")},
        matched_exact_at_live_cutoff=joint_bounds(registered_pairs, history["critical95"]),
        families_present=n,
        shared_families=sum(n) - families,
        worst_se_times_sqrt_families=scales,
        independent_family_design={
            "standard": allocate(scales, future, (WEIGHTS[0], WEIGHTS[0])),
            "either_mixture": allocate(scales, future),
            "both_mixtures": allocate(scales, future, required_endpoints=2),
            "both_mixtures_and_priors": allocate(scales, future, required_endpoints=4),
            "fresh_pair_both_mixtures_and_priors": allocate(scales, Z95, required_endpoints=4),
        },
    )


def _historical(archive):
    pairs = archive["pairs"]
    names = {name for p in pairs for name in p["pair"]}
    distinct = {frozenset(p["pair"]) for p in pairs}
    require(
        len(names) == 22 and len(pairs) == len(distinct) == 231 and all(len(p) == 2 for p in distinct),
        "incomplete historical menu",
    )
    crit = ndtri(1 - 0.025 / len(pairs))
    within = np.array([p["block"][0] == p["block"][1] for p in pairs])
    # Only the reported offline interval widths are used. These are percentile
    # bands on a different closure, so width / 3.92 is a proxy for SE.
    widths = np.array([p["cells"]["exact"][2] - p["cells"]["exact"][1] for p in pairs])
    se = widths / (2 * Z95)
    return dict(
        normal_bonferroni=float(crit),
        families=archive["n_families"],
        all=plan(se, crit, archive["n_families"]),
        within_lineage=plan(se[within], crit, archive["n_families"]),
    )


def journal(history, families):
    """Keep every issued comparison, including those with zero bootstrap variance."""
    groups = defaultdict(list)
    grades = {}
    for name, v in history["prefix"].items():
        groups["posterior/" + name.rsplit(" vs ", 1)[1]].append(v["paired_se"])
        grades[name] = v
    for run, meta in history["runs"].items():
        for key, v in meta["scores"].items():
            groups[f"{meta['kind']}/{key}"].append(v["paired_se"])
            grades[f"{run}/{key}"] = v
    require(len(grades) == history["contrasts"] > 0, "incomplete journal")
    c = history["critical95"]
    enlarged = len(grades) + 30 * (len(cumulative.MENUS[cumulative.ISSUE]) + len(cumulative.MENUS["panel"]))
    future = float(ndtri(1 - 0.025 / enlarged))
    se = np.array([v["paired_se"] for v in grades.values()])
    return dict(
        as_of=history["as_of"],
        contrasts=len(grades),
        live_critical=c,
        enlarged_contrasts=enlarged,
        enlarged_normal_bonferroni=future,
        positive=sum(v["simultaneous95"][0] > 0 for v in grades.values()),
        negative=sum(v["simultaneous95"][1] < 0 for v in grades.values()),
        single=plan(se, Z95, families),
        live=plan(se, c, families),
        enlarged=plan(se, future, families),
        by_reference={k: plan(s, c, families) for k, s in groups.items()},
        adverse_residual={str(r): plan(se, c, families, r) for r in (0.0025, 0.005, 0.01, 0.03)},
        # If d > 2 c s, the entire central 95% max-t event leaves
        # d + noise - c s positive under a fixed additive translation.
        n_inside_empirical_95_event=((EFFECT[:, None] > 2 * c * se) & (se > 0)).sum(axis=1).tolist(),
        intervals=grades,
    )


def report(data):
    design, _, _ = cumulative.load_design(data / cumulative.ROOT / cumulative.PREFIX)
    history = cumulative.history(data)
    families = len(np.unique(design.families))
    result = journal(history, families)
    board = _aggregate(data / POSTERIOR, POSTERIOR_SHA)
    return dict(
        scope="Fixed development contrasts, normal power for positive lower bounds. No transfer guarantee.",
        allow_promotion=False,
        effects=EFFECT.tolist(),
        families=families,
        owners=len(design.member),
        sources={
            POSTERIOR: POSTERIOR_SHA,
            HISTORICAL: HISTORICAL_SHA,
            cumulative.PREFIX: cumulative.PREFIX_SHA,
            "script": cumulative.digest(Path(__file__).read_bytes()),
        },
        journal=result,
        posterior=_posterior(board, history, design, result["enlarged_normal_bonferroni"]),
        historical_width_proxy=_historical(_aggregate(data / HISTORICAL, HISTORICAL_SHA)),
        usage=process(),
    )


if __name__ == "__main__":
    print(json.dumps(report(Path("data")), allow_nan=False, indent=2))
