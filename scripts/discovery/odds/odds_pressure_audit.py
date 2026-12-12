"""FIT-only measured loss gradients downstream and upstream of formula calibration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from casmi.inverse import conditional_innovation as scalar
from casmi.inverse import conditional_innovation_price as port
from scripts.discovery import odds_allocation_fit as train
from scripts.discovery import odds_pressure as audit
from scripts.discovery import prospective_calibrated_issue as source
from scripts.discovery import prospective_calibrated_split as split
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_odds_pressure_20261212")
A, B = 0.56, 0.39


def autograd_check(p, u, d, group, y, gradients, physical):
    """Cross-check the complete chain against actual scalar pricing and loss autograd."""
    ids = np.linspace(0, len(p) - 1, 12, dtype=int)
    prior, native, delta, groups, target = [torch.from_numpy(x[ids]) for x in (p, u, d, group, y)]
    delta.requires_grad_()
    logits = scalar.adjust(prior, native, delta, groups, A, B, None)
    reported = {}
    for name in train.ARMS:
        loss = train.objective(logits, target, torch.ones(len(target), dtype=torch.bool), name)[0]
        g, h = torch.autograd.grad(loss, (logits, delta), retain_graph=True)
        e1 = float(np.abs(g.numpy() - gradients[name][ids]).max())
        e2 = float(np.abs(h.numpy() - physical[name][ids]).max())
        require(max(e1, e2) < 1e-10, "unexpected physical gradient")
        reported[name] = dict(final=e1, physical=e2)
    return reported


def estimates(ids, y, group, z, p, actual, physical, utility):
    """Size and direction of each upstream gradient, including same-formula alternatives."""
    live = group >= 0
    i = np.arange(len(z))
    target = np.arange(z.shape[1])[None, :] == y[:, None]
    wrong = live & (group != group[i, y, None])
    sibling = live & ~target & ~wrong
    rival = np.where(live & ~target, z, -np.inf)
    leader = rival.argmax(1)
    deficit = rival[i, leader] - z[i, y]
    diverse = 1 / (p * p).sum(1)
    informative = (1 - p[i, y]) > 1e-8
    strata = dict(
        all=np.ones(len(ids), bool),
        cross=wrong.any(1),
        cross_first=(deficit > 0) & wrong[i, leader],
        same_first=(deficit > 0) & ~wrong[i, leader],
        confident_wrong=deficit >= 5,
        close=np.abs(deficit) <= 1,
        concentrated=diverse <= 1.1,
        binary=(diverse > 1.1) & (diverse <= 2),
        multiple=(diverse > 2) & (diverse <= 5),
        diffuse=diverse > 5,
    )
    report = {}
    ce_mass = np.abs(actual["ce"]).sum(1)
    ce_rival = actual["ce"][i, leader]
    for name, g in actual.items():
        h = physical[name]
        require(
            np.isfinite(h).all()
            and np.max(np.abs(g.sum(1))) < 1e-10
            and np.max(np.abs(h.sum(1))) < 1e-10
            and np.min(g[~target]) > -1e-10
            and np.max(h[i, y]) < 1e-10
            and not np.any(h[~live]),
            "unexpected upstream gradient",
        )
        bad = np.where(wrong, np.maximum(-h, 0), 0)
        bad_sibling = np.where(sibling, np.maximum(-h, 0), 0)
        if name == "ce":
            require(bad.max() < 1e-10, "CE pushes up a decoy formula")
        u = np.abs(utility[name]).sum(1)
        z_norm = np.abs(g).sum(1)
        mass = np.abs(h).sum(1)
        redirect = np.abs(h - g).sum(1)
        wrong_force = np.where(wrong, g, 0).sum(1)
        gap = h[i, y] - h[i, leader]
        cohort = {}
        for key, use in strata.items():
            if not use.any():
                continue
            good = informative & use
            counts = dict(
                owners=int(use.sum()),
                families=len(np.unique(ids[use])),
                informative=int(good.sum()),
                effective=float(diverse[use].mean()),
            )
            data = {
                "wrong_pressure": (bad.sum(1), mass),
                "wrong_relative": (bad.sum(1), wrong_force),
                "wrong_material": (bad.max(1) > 0.001, 1.0),
                "wrong_large": (bad.max(1) > 0.01, 1.0),
                "sibling_pressure": (bad_sibling.sum(1), mass),
                "sibling_material": (bad_sibling.max(1) > 0.001, 1.0),
                "leader_damage": (gap > 1e-8, 1.0),
                "any_damage": ((h[i, y, None] - h > 1e-8).any(1), 1.0),
                "redirected": (redirect, mass),
                "utility_saturated": ((u < 0.01 * ce_mass) & informative, informative),
                "utility_over_2x": ((u > 2 * ce_mass) & informative, informative),
                "mixed_vs_ce": (z_norm, ce_mass),
                "leader_vs_ce": (g[i, leader], ce_rival),
                "physical_budget": (mass, 1.0),
            }
            entries = {}
            for k, (left, right) in data.items():
                denom = right[use] if isinstance(right, np.ndarray) else right
                entries[k] = audit.ratio(ids[use], left[use], denom)
            if good.any():
                for k, values in (("utility", u), ("mixed", z_norm)):
                    entries[k + "_vs_ce_p50_p99"] = np.quantile(
                        values[good] / ce_mass[good], [0.5, 0.99]
                    ).tolist()
            counts.update(
                worst_wrong=float(bad[use].max()),
                utility_max=float(u[use].max()),
                wrong_material_count=int((bad.max(1)[use] > 0.001).sum()),
                sibling_material_count=int((bad_sibling.max(1)[use] > 0.001).sum()),
                damage_count=int((gap[use] > 1e-8).sum()),
            )
            cohort[key] = dict(**counts, **entries)
        report[name] = cohort
    return report


def alternatives(groups, ids, y, z, baseline, variants):
    """Frozen changes to the normalizer. Shifts do not alter within-formula odds for fixed a."""
    i = np.arange(len(y))

    def metrics(v):
        lead = v.argmax(1)
        nll = np.logaddexp.reduce(v, 1) - v[i, y]
        structural = baseline.logsumexp(v)[i, y] - v[i, y]
        return lead, nll, structural

    old, total, within = metrics(z)
    result = {}
    for name, v in variants.items():
        leader, nll, structure = metrics(v)
        if name == "prior":
            require(np.max(np.abs(structure - within)) < 1e-10, "changed within-formula odds")
        result[name] = dict(
            changed=int((leader != old).sum()),
            changed_formula=int((groups[i, leader] != groups[i, old]).sum()),
            rescued=int(((leader == y) & (old != y)).sum()),
            lost=int(((leader != y) & (old == y)).sum()),
            delta_nll=audit.ratio(ids, nll - total, 1.0),
            delta_formula=audit.ratio(ids, nll - total - (structure - within), 1.0),
        )
    return result


def branch(m, group, reached, d, family, y):
    d = d[reached].astype(np.float64)
    p = m.scores[reached]
    u = m.native[reached]
    formulas = audit.Formula(group)
    valid = formulas.valid

    def prices(effect, a=A, b=B):
        return np.where(valid, port.price(group, u, p, effect, (a, b, 0)), -np.inf)

    z = prices(d)
    prob, utilities = audit.gradients(z, y)
    coupling = formulas.correction(p, d, u, A, B)
    require(not formulas.correction(p, d, u, 0.5, 0.5).any(), "unexpected shared-scale coupling")
    gradients = {"ce": utilities["ce"]}
    for name in train.ARMS:
        gradients[name] = 0.3 * gradients["ce"] + 0.7 * utilities[name]
    physical = {k: formulas.physical_gradient(v, coupling) for k, v in gradients.items()}
    checks = autograd_check(p, u, d, group, y, gradients, physical)
    alternatives_z = dict(prior=prices(np.zeros_like(d)) + d, shared=prices(d, 0.5, 0.5))
    return dict(
        sampled_check=checks,
        scores=sha(z),
        gradient={k: sha(h) for k, h in physical.items()},
        estimates=estimates(family, y, group, z, prob, gradients, physical, utilities),
        alternatives=alternatives(group, family, y, z, formulas, alternatives_z),
    )


def run():
    require(
        train.CONFIG == {"rank": (2, 25), "sharp": (4, 25), "winner": (2, 1)}, "changed fitted objectives"
    )
    menu, part, effects, receipt = source.projection()
    held = part >= split.LEARN
    assignment = part[held]
    labels = source.fit_routes_target.load(split.original.TARGET)
    require(
        labels.menu == split.original.MENU
        and sha(labels.family) == receipt["stats"]["family"]
        and sha(labels.folds) == receipt["stats"]["folds"]
        and np.array_equal(split.split(labels.folds, labels.family), part)
        and np.all(labels.folds[held] == 1)
        and np.bincount(assignment).tolist() == [0, 0, 2419, 2244]
        and menu.groups.shape == menu.sid.shape == (4663, 128)
        and np.array_equal(menu.groups >= 0, menu.sid >= 0),
        "unauthorized score or label axis",
    )
    y = labels.target[held].astype(np.int64)
    reached = np.flatnonzero(y < menu.sid.shape[1])
    require((menu.groups[reached, y[reached]] >= 0).all(), "target is padding")
    ids = labels.family[held][reached]
    responses = {
        name: branch(menu, menu.groups[reached], reached, x, ids, y[reached]) for name, x in effects.items()
    }
    return dict(
        sources={
            mod.__name__: digest(mod.__file__)
            for mod in (source, split, train, train.odds, scalar, port, audit)
        },
        script=digest(__file__),
        binding=source.binding(),
        treatment=[A, B],
        held=int(held.sum()),
        reached=len(reached),
        missed=int(len(y) - len(reached)),
        families=len(np.unique(ids)),
        owners=sha(held),
        support=sha(menu.sid),
        native=sha(menu.native),
        targets=sha(y),
        responses=responses,
        **split.GRANTS,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
    report.update(scope=scope.report(), process=usage.process())
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / "pressure.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(path), report["scope"], report["process"])
    for arm, group in report["responses"].items():
        for name, cells in group["estimates"].items():
            print(
                arm,
                name,
                {
                    k: cells["all"][k]["value"]
                    for k in ("wrong_pressure", "wrong_material", "utility_saturated", "mixed_vs_ce")
                },
            )
