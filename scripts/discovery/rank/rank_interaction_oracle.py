"""Privileged upper bounds on choosing among existing policies. Never fit or export prices."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import common_choice_grade as prior
from scripts.discovery import common_choice_grade_metrics as metrics
from scripts.discovery import density_grade, free_pricing
from scripts.discovery import rank_objective_grade as objective

ROOT = Path("data/tmp/discovery_rank_interaction_oracle_20261211")
OLD = "3f87f92a4f910c348e08416008a3c356849d40b04c5747d4a1fe9e60f6ae84f8"
JUDGE = "9183a671f677ebf6fa74dbcfc4f62f23e0014610e2c09b7c3c57865054967830"
MODEL = "3e0e3497e7a97775733434b40e16a23d91ffcb8c9cd193f74c4fce1745c2f64e"
IONS = "05ca35da8e56dbdb11f1639d92b58d52182d04a9e4c3b4d4bdda529ddb9c896f"
GROUPS = {
    "A": ("full", "unranked"),
    "B": ("conditional", "full", "without_origin"),
    "C": (*metrics.CONTROLS, *objective.ARMS),
}


def reconstruct(design, axis, active, fits):
    """Read only archived coefficients. Use the original complete matrix product and fallback."""
    require(
        axis.shape == active.shape == design.start.shape
        and active.dtype == bool
        and set(fits) == {str(k) for k in np.unique(axis[active])},
        "wrong receiver support",
    )
    z = {arm: np.zeros(len(design.owner)) for arm in design.x}
    for label in np.unique(axis[active]):
        row = fits[str(label)]
        held = active & (axis == label)
        require(row["test"] == held.sum() and set(row["params"]) == set(z), "changed historical fits")
        take = held[design.owner]
        for arm, x in design.x.items():
            names, params = design.names[arm], row["params"][arm]["slopes"]
            require(
                set(names) == set(params) and len(names) == len(params) == x.shape[1], "wrong coefficients"
            )
            beta = np.array([params[k] for k in names], float)
            price = np.where(np.isfinite(design.fallback), design.fallback, x @ beta)
            require(np.isfinite(price).all(), "nonfinite reconstructed price")
            z[arm][take] = price[take]
    return z


def privileged(rr, names, views, hit):
    """Answers may choose the best *fixed* policy inside each declared stratum only."""
    weights, roles = metrics.contribution_masks(views)
    require(len(set(names)) == len(names) >= 2, "incomplete policy registry")
    matrix = np.column_stack([rr[k] for k in names])
    require(
        matrix.shape == (len(weights), len(names))
        and hit.shape == weights.shape
        and hit.dtype == bool
        and np.isfinite(matrix).all()
        and (matrix >= 0).all()
        and (matrix <= hit[:, None]).all(),
        "nonzero outside retained support",
    )
    ceiling = float(weights @ hit)

    def measure(price):
        return dict(
            exact=float(weights @ price),
            gap=float(weights @ (hit - price)),
            first=int(np.count_nonzero(price == 1)),
            positive=int(np.count_nonzero(price > 0)),
            cells={
                k: dict(
                    n=int(mask.sum()),
                    rr=float(price[mask].mean()),
                    gap=float((hit[mask] - price[mask]).mean()),
                )
                for k, mask in views.items()
                if mask.any()
            },
        )

    def choose(groups):
        require(np.all(np.stack(list(groups.values())).sum(axis=0) == 1), "groups overlap")
        best = np.zeros(len(hit))
        choices = {}
        for role, mask in groups.items():
            if mask.any():
                j = int(np.argmax(weights[mask] @ matrix[mask]))
                best[mask] = matrix[mask, j]
                choices[role] = names[j]
        return dict(**measure(best), choices=choices)

    single = choose({"all": np.ones(len(hit), bool)})
    binary = choose({"members": views["v13_C1C2"], "masked": views["c3"]})
    four = choose(roles)
    best = matrix.max(axis=1)
    owner = measure(best)
    levels = [p["exact"] for p in (single, binary, four, owner)] + [ceiling]
    require((np.diff(levels) >= -1.0e-12).all(), "invalid oracle nesting")
    # Only strict winners can cost credit when one policy is removed from the envelope.
    second = np.partition(matrix, -2, axis=1)[:, -2]
    winner = matrix.argmax(axis=1)
    unique = {}
    for j, name in enumerate(names):
        m = (winner == j) & (best > second)
        unique[name] = dict(n=int(m.sum()), exclusive_credit=float(weights[m] @ (best[m] - second[m])))
    return dict(
        names=names, ceiling=ceiling, single=single, binary=binary, four=four, owner=owner, unique=unique
    )


def read(split, views, hits, rr, orders, previous):
    """Verify every original paid slot digest and expected credit before maximizing."""
    saved = previous["splits"][split]
    require(orders == saved["orders"] and set(rr) == set(GROUPS["C"]), "archived order drift")
    means = previous["paired"]["scores"]
    weights, _ = metrics.contribution_masks(views)
    for arm, values in rr.items():
        key = f"{split}/{arm}"
        require(abs(weights @ values - means["exact"][key]) < 1.0e-12, "weighted credit drift")
        for cell, mask in views.items():
            require(abs(values[mask].mean() - means[cell][key]) < 1.0e-12, "cell credit drift")
    return dict(
        orders=orders,
        bounds={key: privileged(rr, names, views, hits) for key, names in GROUPS.items()},
    )


def run():
    from scripts.discovery import rank_objective, rival_ions
    from scripts.v35 import common_forward

    producers = {
        objective: JUDGE,
        rank_objective: MODEL,
        rival_ions: IONS,
        prior: objective.JUDGE,
        metrics: objective.AUDIT,
        objective.common_choice: objective.CONTROL,
    }
    for module, pin in producers.items():
        checked(Path(module.__file__), pin)
    ids, keys, menu, design, codes, _, meta = prior.prepare(objective.Native(rank_objective), prior.V8)
    doc = prior.archived(objective.ROOT / "receipt.json", OLD)
    bindings = doc["bindings"]
    require(
        doc["prepared"] == meta
        and bindings["judge"] == receipt.file_digest(Path(objective.__file__))
        and bindings["previous"] == objective.PREVIOUS
        and bindings["raw"] == prior.V8
        and bindings["neutral"] == objective.NEUTRAL
        and bindings["forward"] == prior.FORWARD
        and bindings["slots"] == prior.system_grade.SLOTS,
        "different 37994 inputs",
    )
    for module in (
        *producers,
        common_forward,
        objective.arbitrate,
        objective.common_e_neutral,
        objective.common_e_neutral.channel,
    ):
        if module is not objective:
            checked(Path(module.__file__), bindings["programs"][module.__name__])
    history = doc["report"]
    old, native, *_ = prior.references(ids, meta)
    target, truth, family, axes, modes, cells = free_pricing.population(ids, keys, menu)
    active = modes["refit"]
    views = {k: v[active] for k, v in cells.items() if v[active].any()}
    hits = np.logical_or.reduceat(truth, menu.start)[active]
    require(
        active.sum() == 839
        and len(np.unique(family[active])) == 578
        and hits.sum() == 787
        and not np.isin(family[active], family[~active]).any(),
        "changed support",
    )
    same = density_grade.formula_mask(menu, truth, codes)
    output = {}
    for split, axis in axes.items():
        fits = history["splits"][split]["fits"]
        z = reconstruct(design, axis, active, fits)
        for arm, control in zip(metrics.CONTROLS, (old, native), strict=True):
            table = control["refit"]["fits"][split]
            density_grade.check_splits(table, fits, axis, family, active)
            z[arm] = prior.choice_attribution.reconstruct(menu, axis, table, arm)
        credit, _, orders = metrics.ranking_outcomes(menu, target, keys, truth, same, active, z)
        rr = {arm: c.rr[active] for arm, c in credit.items()}
        output[split] = read(split, views, hits, rr, orders, history)
    require(prior.freeze(design) == meta["design"], "changed numerical projection")
    return dict(
        schema="casmi.discovery.rank-interaction-oracle.v1",
        allow_promotion=False,
        scope="Privileged selection on exposed 839. Answers choose policies only for this upper bound.",
        bindings=dict(archive=OLD, design=meta["design"], scorer=receipt.file_digest(Path(__file__))),
        reports=output,
    )


def main():
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run()
    result["cost"] = dict(process=usage.process(), scope=scope.report())
    json.dumps(result, allow_nan=False)
    with TemporaryDirectory(dir=ROOT.parent, prefix=".interaction-oracle-") as tmp:
        staged = Path(tmp)
        receipt.write(staged / "receipt.json", result)
        staged.rename(ROOT)
    print(json.dumps(dict(cost=result["cost"], receipt=receipt.file_digest(ROOT / "receipt.json"))))


if __name__ == "__main__":
    main()
