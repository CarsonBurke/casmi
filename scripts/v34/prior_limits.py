"""Retrospective limits on prior and likelihood corrections, fixed Direct support.

This is an answer-consuming diagnostic. It cannot issue a ranking or choose
an operating point. The original development slate was selected using spectra.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import paired, require
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.usage import Scope, process
from scripts.v34 import prior_limits_solver as solver
from scripts.v34 import slate_prior as prior
from scripts.v34 import slate_prior_route as clean

PRIOR = "e1b477c981dcf444223bc7ff10d2451b9b55b800482afeea90fa260fe2a614d6"
ROUTE = "fbbbedfa021b6f728b81e8dbdb46bd64a3e549405424f7113a44229f7ce2ad6d"
OUTPUT = Path("data/tmp/v34_prior_limits_20261211/report.json")
GRID = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)


def factors(d):
    """Decompose database weights, proposal multiplicity, and measured evidence.

    A shared canonical slot belongs to two routes. Sum its probability before
    taking a logarithm. The writer has no search observation. In both likelihood
    interventions its prior mass and its conditional distribution stay fixed.
    """
    start, owner = d["start"], d["owner"]
    c, ll = d["catalogue"], d["ll_E"]
    generated, search = d["generated"], d["is_search"]
    routes = np.column_stack((~generated, generated & search, d["channel"] != 0))
    require(
        (~generated <= search).all()
        and routes.any(1).all()
        and not c[generated].any()
        and not ll[~search].any(),
        "bad route coverage",
    )
    counts = np.add.reduceat(routes.astype(int), start, axis=0)
    active = counts > 0
    widths = np.diff(np.r_[start, len(owner)])
    nroute = active.sum(1)
    log_size = np.log(np.maximum(counts, 1))
    score = np.zeros(routes.shape)
    score[:, 0] = c
    proposal = np.where(routes, score, -np.inf)
    evidence = np.zeros_like(score)
    evidence[:, :2] = ll[:, None]

    def normalize(x):
        z = np.logaddexp.reduceat(x, start, axis=0)
        z[~active] = 0
        return x - z[owner], z

    def mix(x):
        m = np.logaddexp.reduce(x, axis=1) - np.log(nroute[owner])
        require(np.isfinite(m).all(), "empty proposal")
        np.testing.assert_allclose(np.add.reduceat(np.exp(m), start), 1.0, atol=1e-11, rtol=0)
        return m

    prior_given_route, z = normalize(proposal)
    posterior_given_route, log_marg = normalize(prior_given_route + evidence)
    # Relative route odds update uses only the *relative* marginal likelihood
    # of available search branches. No implied measurement on writer-only keys.
    search_mass = np.where(active[:, :2], log_marg[:, :2], -np.inf)
    search_norm = np.logaddexp.reduce(search_mass, axis=1)
    available = active[:, :2].sum(1)
    search_norm[available == 0] = 0
    search_norm -= np.log(np.maximum(available, 1))
    shift = np.zeros_like(log_marg)
    shift[:, :2] = log_marg[:, :2] - search_norm[:, None]
    route0 = mix(np.where(routes, -log_size[owner], -np.inf))
    route = mix(prior_given_route)
    conditioned = mix(posterior_given_route)
    joint = mix(posterior_given_route + shift[owner])
    occurrence = np.log(routes.sum(1)) - np.log(counts.sum(1)[owner])
    flat = -np.log(widths[owner])
    mass = np.where(generated, 0.0, (z - log_size)[owner, 0])
    terms = dict(
        within_catalogue=c - mass,
        catalogue_mass=mass,
        occurrences=occurrence - flat,
        uniform_routes=route0 - flat,
        admission_contrast=route0 - occurrence,
        route_curation=route - route0,
        route_prior=route - flat,
        conditional_ll=conditioned - route,
        search_mass=joint - conditioned,
        search_joint_ll=joint - route,
    )
    for key in ("conditional_ll", "search_mass", "search_joint_ll"):
        require(not terms[key][~search].any(), "evidence assigned to writer")
    np.testing.assert_allclose(
        terms["occurrences"] + terms["admission_contrast"] + terms["route_curation"],
        terms["route_prior"],
        atol=1e-12,
        rtol=0,
    )
    return terms


def projection():
    require(clean.PARENT == PRIOR, "wrong control parent")
    d = prior.load(PRIOR)
    x = clean.load(ROUTE)
    meta = json.loads(checked(prior.ROOT / "receipt.json", PRIOR).read_bytes())
    child = json.loads(checked(clean.ROOT / "receipt.json", ROUTE).read_bytes())
    require(
        child["slots"] == meta["slots"]
        and child["direction"] == "higher"
        and child["projection"] == meta["projection"]
        and child["removed"] == "c3_seed_sim",
        "wrong seed control",
    )
    keep = ~d["generated"]
    require(
        np.array_equal(x["route"][keep], d["catalogue"][keep])
        and not x["route"][~d["is_search"]].any()
        and np.array_equal(prior.balanced(d["start"], d["generated"], x["route"]), x["balanced_route"]),
        "wrong curation control",
    )
    common = {k: d[k] for k in ("flat", "catalogue", "log_pi", "balanced", "ll_E", "channel_term", "c1_term")}
    common.update(x)
    common.update(factors(d))
    common.update(
        seed=d["log_pi"] - x["route"],
        catalogue_slot=keep.astype(float),
        writer_only=(~d["is_search"]).astype(float),
    )
    return d, common, meta


def groups(c, meta):
    member = c.cells["v13_C1C2"]
    libs = {k: v for k, v in c.cells.items() if k.startswith("library/")}
    require(
        sorted(k.split("/")[1] for k in libs) == meta["libraries"]
        and (np.sum(list(libs.values()), axis=0) == 1).all(),
        "wrong library coverage",
    )
    select = dict(mix=np.ones(len(member), bool), member=member, masked=~member, **libs)
    for name in (
        "v13_C1",
        "v13_C2",
        "v13_C2_np",
        "v13_C2_nonnp",
        "search_only",
        "writer_only",
        "shared",
        "absent",
    ):
        if c.cells[name].any():
            select[name] = c.cells[name]
    names = list(select)
    mask = np.column_stack(list(select.values()))
    weights = c.weight[:, None] * mask
    mass = weights.sum(0)
    require((mass > 0).all(), "empty score cell")
    info = {
        name: dict(n=int(take.sum()), families=int(np.unique(c.family[take]).size), mass=float(m))
        for (name, take), m in zip(select.items(), mass, strict=True)
    }
    return names, weights / mass, info


def summarize(r, baseline, x, weights, names, mass):
    raw = solver.sweep(r, baseline, x, weights)
    base = r.grade(baseline) @ weights
    delta = raw["best"] - base
    require((delta >= -1e-11).all(), "missed zero coefficient")
    by_library = sum(delta[i] * mass[k]["mass"] for i, k in enumerate(names) if k.startswith("library/"))
    by_class = sum(delta[i] * mass[k]["mass"] for i, k in enumerate(names) if k in ("member", "masked"))
    by_owner = raw["owner"] @ weights[:, 0] - base[0]
    require(
        max(by_class, by_library) <= by_owner + 1e-11 and min(by_class, by_library) >= delta[0] - 1e-11,
        "broken oracle ordering",
    )
    return dict(
        positive=float(raw["positive"][0] - base[0]),
        negative=float(raw["negative"][0] - base[0]),
        gain=float(delta[0]),
        by_class=float(by_class),
        by_library=float(by_library),
        by_owner=float(by_owner),
        breakpoints=raw["breakpoints"],
        subgroups=dict(zip(names, delta.tolist(), strict=True)),
    )


def surface(r, baseline, x, y, weights, names):
    scores = np.array([[r.grade(baseline + i * x + j * y) @ weights for j in GRID] for i in GRID])
    return {name: scores[:, :, i].tolist() for i, name in enumerate(names)}


def evaluate(d, common, c, r, layout, suffix):
    names, weights, info = layout
    base = d["direct" + suffix]
    clear = d["direct_clear" + suffix]
    terms = d["terms" + suffix]
    axes = dict(common)
    axes.update(
        source=d["source" + suffix],
        proposal=d["proposal" + suffix],
        evidence=terms[:, 10] + terms[:, 15],
        inverse=terms[:, 6:10].sum(1) + terms[:, 13:15].sum(1),
        search_prior_path=base - clear,
    )
    rr = r.grade(base)
    np.testing.assert_array_equal(rr, np.nan_to_num(grouped_rr(c.start, c.truth, base)))
    baseline = rr @ weights
    fixed = dict(direct=rr, clear=r.grade(clear))
    for key in ("source", "proposal", "evidence", "inverse"):
        fixed["without_" + key] = r.grade(base - axes[key])
    for key in ("catalogue", "log_pi", "route", "ll_E", "route_prior", "conditional_ll", "search_joint_ll"):
        fixed["plus_" + key] = r.grade(base + axes[key])
        fixed["clear_plus_" + key] = r.grade(clear + axes[key])
    cells = {k: c.cells[k] for k in ("v13_C1C2", "c3")}
    cells["v13_C3"] = cells["c3"]
    draws = paired(c.family, cells, fixed, [(k, "direct") for k in fixed if k != "direct"], draws=4096)
    fixed_deltas = {k: v["exact"] for k, v in draws["contrasts"].items()}

    def breakdown(scores):
        return {
            name: dict(zip(names, (values @ weights).tolist(), strict=True))
            for name, values in scores.items()
        }

    fixed_scores = breakdown(fixed)
    standalone = breakdown({k: r.grade(x) for k, x in axes.items()})
    oracle = {k: summarize(r, base, x, weights, names, info) for k, x in axes.items()}
    joint = {}
    for x, y in (("catalogue", "ll_E"), ("route_prior", "conditional_ll")):
        grid = surface(r, base, axes[x], axes[y], weights, names)
        dual = solver.Plane(r, base, axes[x], axes[y], weights[:, 0]).search()
        achieved = max(
            np.max(grid["mix"]),
            baseline[0] + oracle[x]["gain"],
            baseline[0] + oracle[y]["gain"],
            dual["lower"],
        )
        require(achieved <= dual["upper"] + 1e-11, "plane excludes scalar solution")
        joint[x + "+" + y] = dict(
            axes=[x, y],
            grid=grid,
            certificate=dual,
            lower_gain=float(achieved - baseline[0]),
            upper_gain=float(dual["upper"] - baseline[0]),
        )
    print(
        "library" if suffix else "panel",
        baseline[0],
        {k: v["gain"] for k, v in oracle.items()},
        {k: v["certificate"] for k, v in joint.items()},
        flush=True,
    )
    return dict(
        baseline=dict(zip(names, baseline.tolist(), strict=True)),
        standalone=standalone,
        interventions=fixed_scores,
        paired=fixed_deltas,
        scalar=oracle,
        joint=joint,
    )


def analyze():
    # Freeze the entire predictive projection before opening the development census.
    d, common, meta = projection()
    from scripts.v34.slate_judge_reference import JUDGE, reference

    c = reference()
    require(
        meta["slots"] == c.slots
        and np.array_equal(c.start, d["start"])
        and np.array_equal(c.owner, d["owner"])
        and np.array_equal(c.generated, d["generated"]),
        "prior and Direct candidate identifiers differ",
    )
    np.testing.assert_allclose(c.score, d["direct"], rtol=0, atol=1e-11)
    r = solver.Ranks.make(c.owner, c.truth, len(c.start))
    np.testing.assert_array_equal(r.grade(d["direct"]), c.outcomes["direct"])
    layout = groups(c, meta)
    arms = {
        name: evaluate(d, common, c, r, layout, suffix)
        for name, suffix in (("libraries", "_library"), ("panel", ""))
    }
    return dict(
        prior=PRIOR,
        route=ROUTE,
        judge=JUDGE,
        source=prior.sha(Path(__file__).read_bytes()),
        solver=prior.sha(Path(solver.__file__).read_bytes()),
        slots=meta["slots"],
        grid=GRID,
        cells=layout[2],
        retained=float(c.weight @ (r.target >= 0)),
        arms=arms,
        oracle_only=True,
        allow_promotion=False,
    )


def main():
    require(not OUTPUT.exists(), "already graded")
    with Scope() as scope:
        result = analyze()
    result.update(usage=process(), scope=scope.report())
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(OUTPUT, prior.sha(OUTPUT.read_bytes()), result["usage"])


if __name__ == "__main__":
    main()
