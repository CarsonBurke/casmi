"""Expose conditional-retrieval outcomes only after closing all calibrated decisions."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_innovation_prices as issued
from scripts.discovery import observed_innovation_slope as slope
from scripts.discovery import observed_matched_grade as matched
from scripts.discovery import prospective_native_diagnostics as audit
from scripts.discovery import prospective_probes_grade as support
from scripts.discovery.refit_model_data import digest, require, sha

CONTROL = {
    "history": "1fdea6d0ca595aabd7ea19fbf2902b15d403c3a39efab7db7888081f659ef9fc",
    "prospective": "04dcfb01dcd282ac51d7ac726a15d1e595db525d4e7cbe73f43c392cab60be92",
}


def orders(role, prices):
    menus, values, owners = prices
    _, _, signature, doc = support.issue.read(support.PINS, role)
    product = menus["products"]
    require(
        doc["owners"] == owners
        and doc["sid"] == sha(product.sid)
        and doc["groups"] == sha(product.groups)
        and np.array_equal(signature >= 0, product.valid),
        "different physical signatures",
    )
    ref = issued.event.trial(issued.earlier.TRIAL).root / (role + "_grade.json")
    require(ref.absolute() == ref.resolve() and digest(ref) == CONTROL[role], "different reference grade")
    baseline = json.loads(ref.read_bytes())
    require(
        baseline["pin"] == issued.earlier.PIN
        and baseline["fit"] == issued.earlier.FIT
        and baseline["owners"] == owners,
        "different earlier reader",
    )
    bank, layout, z, raw = matched.rank.open_all(role, *matched.judge.closure()[role])
    del z
    require(sha(bank.ids) == owners, "different exposed population")
    labels = matched.judge.labels(bank, layout, raw)
    heavy = bank.search.ions.values[:, :, 2].max(axis=1) >= 550
    del bank, layout, raw
    require(
        sha(labels.family) == baseline["family"] and sha(labels.truth_key) == baseline["truth"],
        "changed post-issue benchmark",
    )
    return signature, labels, heavy, baseline


def summary(rows, losses, mask):
    """Raw cells unweighted. Retained NLL always conditions on the same address."""
    result = {}
    base = rows["angular"]
    supported = base["match"] & mask
    for k, v in rows.items():
        require(np.array_equal(base["match"], v["match"]), "different retained exposure")
        structure, formula = losses[k]
        change = v["rr"] - base["rr"]
        result[k] = dict(
            rr=float(v["rr"][mask].mean()),
            first=float(v["first"][mask].mean()),
            paid=float(v["paid"][mask].mean()),
            within_rr=float(v["within"][mask].mean()),
            ordered=int(((v["rank"] == 1) & mask).sum()),
            recovered=int(((v["rank"] == 1) & (base["rank"] != 1) & mask).sum()),
            lost=int(((v["rank"] != 1) & (base["rank"] == 1) & mask).sum()),
            gain=float(np.maximum(change[mask], 0).mean()),
            cost=float(np.minimum(change[mask], 0).mean()),
            structure=float(structure[supported].mean()) if supported.any() else None,
            formula=float(formula[supported].mean()) if supported.any() else None,
        )
    return dict(n=int(mask.sum()), retained=int(supported.sum()), scores=result)


def pair_effects(m, scores, targets, classes, coeff, anchor):
    """The pair and its support are chosen before applying any calibration.

    Use the unmodified anchor to choose the nominal top-two same-formula
    contest. One observation per retained owner whose answer is in that pair.
    """
    i = np.flatnonzero(targets < m.sid.shape[1])
    t = targets[i]
    same = m.valid[i] & (m.groups[i] == m.groups[i, t, None])
    top = np.argsort(np.where(same, -scores[anchor][i], np.inf), axis=1, kind="stable")[:, :2]
    live = (same.sum(1) >= 2) & (top == t[:, None]).any(1)
    i = i[live]
    t = targets[i]
    c = np.where(top[live, 0] == t, top[live, 1], top[live, 0])
    require(np.all(t != c) and np.all(m.groups[i, t] == m.groups[i, c]), "wrong contest")

    def gap(y):
        return y[i, t] - y[i, c]

    native = gap(m.weighted)
    physics = gap(scores[anchor] - m.scores)
    conditional = gap(scores["conditional_off"] - m.scores)
    same_support = classes[i, t] == classes[i, c]
    conflict = ((native > 1e-5) & (physics < -1e-5)) | ((physics > 1e-5) & (native < -1e-5))
    bins = dict(
        all=np.ones(len(i), bool),
        same=same_support,
        different=~same_support,
        exact=physics == 0.0,
        near=(np.abs(physics) <= 1e-5) & (physics != 0.0),
        local=np.abs(conditional) <= coeff[2],
        distant=np.abs(conditional) > coeff[2],
        same_conflict=same_support & conflict,
        different_conflict=~same_support & conflict,
    )
    margins = {k: gap(s) for k, s in scores.items()}
    residue = native + (margins["conditional"] - margins["conditional_off"])
    out = {}
    for key, use in bins.items():
        n = int(use.sum())
        if n == 0:
            out[key] = dict(n=0)
            continue
        denom = native[use] @ native[use]
        out[key] = dict(
            n=n,
            physical=audit.movements(physics, native, use),
            native=audit.movements(native, physics, use),
            residual_slope=float((native[use] @ residue[use]) / denom) if denom > 1e-12 else None,
            absolute_native=float(np.abs(native[use]).mean()),
            absolute_restored=float(np.abs(residue[use]).mean()),
            median_physical=float(np.median(abs(physics[use]))),
            comparisons={
                k: dict(
                    favorable=int((gap[use] > 1e-5).sum()),
                    adverse=int((gap[use] < -1e-5).sum()),
                    tied=int((np.abs(gap[use]) <= 1e-5).sum()),
                    binary_nll=float(np.logaddexp(0, -gap[use]).mean()),
                )
                for k, gap in margins.items()
            },
        )
    return out


def grade(role, pin):
    require(role in CONTROL, "unavailable grade role")
    prepared, proof = issued.load(pin)
    active = prepared.pop(role)
    del prepared
    menus, scores, owners = active
    coeff = proof["coefficients"]["conditional"]
    diagnostic = {k: slope.diagnose(m, scores[k], coeff) for k, m in menus.items()}
    classes, y, heavy, baseline = orders(role, active)
    slots = {}
    losses = {}
    rows = {}
    for policy, m in menus.items():
        slots[policy] = matched.ladder.target_slots(m, y)
        rows[policy] = matched.common.outcomes(scores[policy], m, slots[policy])
        losses[policy] = matched.audit.costs(m, scores[policy], slots[policy], rows[policy])
        for left, right in (
            ("conditional", "conditional_scalar"),
            ("angular", "angular_within"),
            ("angular", "angular_zero"),
            ("angular", "angular_extra"),
            ("like", "like_within"),
        ):
            require(
                np.allclose(losses[policy][left][1], losses[policy][right][1], rtol=0, atol=1e-10),
                "formula aggregate changed unexpectedly",
            )
    rr = {p + "." + k: v["rr"] for p, group in rows.items() for k, v in group.items()}
    points, ci = matched.common.intervals(role, y.family, y.cells, rr, issued.COMPARISONS)
    require(
        all(abs(points[p + ".like"] - baseline["prices"][p + ".like"]) < 1e-12 for p in menus),
        "inconsistent earlier credit",
    )
    cells = dict(y.cells, heavy_pmz=heavy, other=~y.cells["tims"])
    details = {
        k: {p: summary(rows[p], losses[p], mask) for p in menus} for k, mask in cells.items() if mask.any()
    }
    intervals = {
        p: matched.objective.intervals(y.family, rows[p]["angular"]["match"], losses[p], issued.PAIRS)
        for p in menus
    }
    m = menus["products"]
    values = scores["products"]
    t = slots["products"]
    # Existing matched competition calls every increment above the frozen
    # prior "physical". Here it includes native removal. Name this explicitly.
    rivals = matched.competition(m, values, t, y.family, issued.PAIRS)
    for level in rivals.values():
        for comparison in level["contrasts"].values():
            comparison["above_frozen_prior"] = comparison.pop("physical")
    local = {
        anchor: pair_effects(m, values, t, classes, coeff, anchor)
        for anchor in ("angular", "conditional_off")
    }
    return dict(
        grade_pin=pin,
        raw=proof["raw"],
        fit=proof["fit"],
        reference=CONTROL[role],
        role=role,
        owner=owners,
        primary=list(issued.PRIMARY),
        draws=8192,
        calibration=proof["coefficients"],
        signature=support.PINS,
        prices=points,
        contrasts=ci,
        conditional_intervals=intervals,
        details=details,
        contest=local,
        rivals=rivals,
        slopes=diagnostic,
        program=digest(__file__),
        sources={
            m.__name__: digest(m.__file__)
            for m in (
                issued,
                matched,
                matched.common,
                matched.audit,
                matched.objective,
                matched.ladder,
                matched.judge,
                matched.rivals,
                matched.round_grade,
                slope,
                support,
                audit,
            )
        },
        allow_promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices")
    parser.add_argument("role", choices=tuple(CONTROL))
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = grade(args.role, args.prices)
    report.update(usage=usage.process(), scope=scope.report())
    path = issued.ROOT / (args.role + "_grade.json")
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(args.role, digest(path), report["usage"], report["scope"])
    print(report["prices"], report["contrasts"]["products.conditional - products.angular"])
    print(report["slopes"])
