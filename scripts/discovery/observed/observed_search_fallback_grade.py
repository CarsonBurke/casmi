"""Score only after the full and both charge-aware prefixes have closed."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_search_anatomy as anatomy
from scripts.discovery import observed_search_fallback_inputs as inputs
from scripts.discovery import observed_search_fallback_order as issuance
from scripts.discovery import observed_search_rank as old
from scripts.discovery import observed_transfer_grade as credit
from scripts.discovery import prospective_masks
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "cbfe3fb719f7d004654c35d47aa98a73565f2ad21e2976ca2ad4d475374404b5"
PREVIOUS = "586dd51659e7aa43198808e970e92db0a20959439368457da8b92e42360ef08e"


def close():
    base = inputs.obs.load(inputs.ROLE, inputs.arms.PINS[inputs.ROLE])
    axes, receipt = old.load(issuance.PRODUCTS)
    bank, layout, selected, alternatives = issuance.load(PIN)
    reference = axes[inputs.ROLE]["products"]
    require(
        sha(base.ids) == receipt["roles"][inputs.ROLE]["owners"]
        and np.array_equal(selected, np.flatnonzero(base.observed == 0))
        and np.array_equal(bank.ids, base.ids[selected])
        and not reference.valid[selected].any()
        and np.array_equal(base.banned, bank.search.banned),
        "overlap with old eligible owners",
    )
    path = anatomy.ROOT / (inputs.ROLE + ".json")
    require(digest(path) == PREVIOUS, "changed control")
    previous = json.loads(path.read_bytes())
    require(
        previous["orders"] == issuance.PRODUCTS and previous["audit"]["cells"]["all"]["n"] == len(base.ids),
        "different denominator",
    )
    return base, bank, layout, selected, alternatives, previous["audit"]["cells"]


def assess(scope):
    base, bank, layout, selected, variants, prior = close()
    judge.closure()
    family, cells, names, smiles, known = judge.prospective(base)
    counts = prospective_masks.counts(base.ids, inputs.arms.upstream.PANEL)
    require(
        len(np.unique(family)) == len(base.ids)
        and np.array_equal(counts["n_supported"].to_numpy(), base.observed),
        "unexpected family or support",
    )
    truth = judge.masked_policy.as_keys(names)[selected]
    indexed, visible, states = judge.inventory([smiles[i] for i in selected], truth, base.banned)
    rows, positions, groups = judge.addresses(bank, layout, visible)
    labels = SimpleNamespace(offered=rows, positions=positions, groups=groups)
    stats = {k: credit.outcome(m, credit.target_slots(m, labels), m.scores) for k, m in variants.items()}
    offered = np.array([len(x) > 0 for x in rows])
    reached = anatomy.positions(bank.search.routes, known[selected]) >= 0
    dimer = counts["n_dimers"].to_numpy()[selected] > 0
    diff = stats["partition"]["rr"] - stats["intact"]["rr"]
    result = {}
    masks = {
        name: cells[name][selected]
        for name in ("all", "fit_clear", "train_clear", "train_and_v13_clear", "single", "multi")
    }
    masks.update(dimer_only=dimer, charge_only=~dimer, offered=offered)
    for name, keep in masks.items():
        if not np.any(keep):
            result[name] = dict(n=0)
            continue
        details = result[name] = dict(
            n=int(keep.sum()),
            scans=int(bank.search.observed[keep].sum()),
            exposures=int(np.diff(layout.offsets)[keep].sum()),
            available=int((~bank.search.routes.unknown[keep]).sum()),
            indexed=int(indexed[keep].sum()),
            reached=int(reached[keep].sum()),
            offered=int(offered[keep].sum()),
            improved=int((diff[keep] > 0).sum()),
            worse=int((diff[keep] < 0).sum()),
            delta=float(diff[keep].mean()),
        )
        full = name in cells and name in prior and name != "offered"
        if full:
            require(prior[name]["n"] == int(cells[name].sum()), "wrong subpopulation")
            details.update(denominator=prior[name]["n"], baseline=prior[name]["rr"])
        for variant, s in stats.items():
            metrics = details[variant] = dict(
                **{k: float(s[k][keep].sum()) for k in ("first", "paid", "match", "within", "oracle")},
                rr=float(s["rr"][keep].mean()),
            )
            if full:
                delta = float(s["rr"][keep].sum()) / prior[name]["n"]
                metrics.update(full_delta=delta, full_rr=prior[name]["rr"] + delta)
    out = dict(
        orders=PIN,
        previous=PREVIOUS,
        script=digest(__file__),
        allow_promotion=False,
        results=result,
        states=states,
        usage=usage.process(),
        scope=scope.report(),
    )
    path = inputs.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(out, f, allow_nan=False, indent=2)
    print(digest(path), result["all"], result["dimer_only"], out["usage"], out["scope"])


if __name__ == "__main__":
    with usage.Scope() as job:
        assess(job)
