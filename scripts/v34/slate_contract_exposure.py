"""Post-issue dependence diagnostic. Read only fixed scores, axes and eligibility bits.

Eligibility never leaves this job. No rank lists, modified scores or owner-level
records are written or offered to a judge.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi.usage import Scope, process
from casmi.v34 import receipt
from scripts.v34 import slate_contract as checks
from scripts.v34 import slate_contract_audit as audit
from scripts.v34.slate_contract import TOL, require

ANCESTRY = "c9e8e16464c1b034bda0245e38ad2f77bb7847e15a6a9bb0455f37dc7dc01c6b"
MASKS = "458ed2022d9ef1ac4481caeacf26106a622803e6c4ce2ce6e26255487ae3635c"


def strict_masks(data):
    meta = json.loads(receipt.authenticated(audit.SLATE / "ancestry.json", ANCESTRY))
    require(
        meta["schema"] == "casmi.v34.slate-ancestry.v1"
        and meta["projection"] == audit.PROJECTION
        and meta["closure"] == receipt.CLOSURE
        and meta["forward"] == receipt.FORWARD
        and meta["masks"] == MASKS
        and meta["allow_promotion"] is False,
        "wrong ancestry",
    )
    z = audit._bundle(audit.SLATE / "masks.npz", MASKS)

    def mask(unit, length):
        forward, response = (z[prefix + "_" + unit] for prefix in ("forward", "response"))
        require(
            forward.dtype == response.dtype == np.bool_ and forward.shape == response.shape == (length,),
            "wrong exposure mask",
        )
        return forward & response

    eligible = mask("owner", len(data["start"]))
    retained = mask("endpoint", len(data["owner"])) & eligible[data["owner"]]
    retained &= np.diff(data["slot_off"]) > 0
    return eligible, retained


def _vertices(data, active):
    votes = np.repeat(active, np.diff(data["slot_off"]))
    vertex = np.zeros(len(data["scan_ids"]), dtype=bool)
    index = data["slot_instance"]
    vertex[index] = votes
    require(np.array_equal(vertex[index], votes), "alias conflict in eligibility")
    return vertex


def _differences(groups, a, b):
    changed = flips = reversals = winners = pairs = 0
    max_span = 0.0
    for indices in groups:
        x, y = a[indices], b[indices]
        require(np.isfinite(x).all() and np.isfinite(y).all(), "missing retained logits")
        spread = float(np.ptp(x - y))
        max_span = max(max_span, spread)
        i, j = np.triu_indices(len(x), k=1)
        da, db = x[i] - x[j], y[i] - y[j]
        reverse = ((da > TOL) & (db < -TOL)) | ((da < -TOL) & (db > TOL))
        changed += int(spread > TOL)
        pairs += len(i)
        reversals += int(reverse.sum())
        flips += int(reverse.any())
        winners += int(not np.any((x >= x.max() - TOL) & (y >= y.max() - TOL)))
    return dict(
        owners=len(groups),
        pairs=pairs,
        spread_owners=changed,
        max_spread=max_span,
        reversal_owners=flips,
        pair_reversals=reversals,
        disjoint_top=winners,
    )


def restricted_variants(data, prior, model, edges, pool, retained, vertex):
    """The identical rival deletion for order comparisons and metric bounds."""
    limited = checks.slot_mean(data, checks.potentials(data["scan_ids"], edges, vertex))
    return {
        "conditional": (model["conditional"], limited),
        "pool_normalization_only": (pool, checks.expected(data, prior, model, retained)["pool"]),
        "pool_both": (pool, checks.expected(data, prior, dict(model, conditional=limited), retained)["pool"]),
    }


def report(data, prior, model, arrays, pool, eligible, retained):
    """Keep the Direct score fixed. Only vary post-hoc rival inclusion in the two aggregations."""
    require(eligible.shape == data["start"].shape and eligible.dtype == np.bool_, "invalid owner flags")
    require(retained.shape == data["owner"].shape and retained.dtype == np.bool_, "invalid slot flags")
    require(
        not (retained & (~eligible[data["owner"]] | (np.diff(data["slot_off"]) == 0))).any(),
        "ineligible retained slots",
    )
    ids = data["scan_ids"]
    vertex = _vertices(data, retained)
    raw = np.full(len(ids), np.nan)
    raw[vertex] = checks.centered(ids[vertex], arrays["forward"][vertex])
    variants = restricted_variants(data, prior, model, arrays["edges"], pool, retained, vertex)
    variants["raw"] = (model["raw"], checks.slot_mean(data, raw))
    variants["pool_physical_after_normalization"] = (
        variants["pool_normalization_only"][1],
        variants["pool_both"][1],
    )
    groups = {True: [], False: []}
    starts = np.r_[data["start"], len(retained)]
    for owner in np.flatnonzero(eligible):
        a, b = starts[owner : owner + 2]
        indices = a + np.flatnonzero(retained[a:b])
        groups[len(indices) == b - a].append(indices)
    summary = {}
    for full, name in ((True, "complete"), (False, "partial")):
        multi = [g for g in groups[full] if len(g) > 1]
        summary[name] = dict(
            owners=len(groups[full]), comparable=len(multi), retained=sum(map(len, groups[full]))
        )
        comparisons = {k: _differences(multi, a, b) for k, (a, b) in variants.items()}
        require(comparisons["raw"]["spread_owners"] == 0, "changed raw differences")
        if full:
            require(all(not v["spread_owners"] for v in comparisons.values()), "changed complete owners")
        summary[name]["comparisons"] = comparisons
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--domains", action="store_true", help="verify the registered domain correction")
    release = audit.CORRECTED if cli.parse_args().domains else audit.ORIGINAL
    with Scope() as scope:
        d, prior, model, arrays, scores, verification = audit.audit(release)
        selection = strict_masks(d)
        diagnostic = report(d, prior, model, arrays, scores["pool"], *selection)
    verification.update(
        ancestry=ANCESTRY, masks=MASKS, diagnostic=diagnostic, usage=process(), scope=scope.report()
    )
    audit.OUTPUT.mkdir(exist_ok=True)
    with (audit.OUTPUT / ("verification" + release.suffix + ".json")).open("x") as f:
        json.dump(verification, f, indent=2, allow_nan=False)
    print(json.dumps(verification))
