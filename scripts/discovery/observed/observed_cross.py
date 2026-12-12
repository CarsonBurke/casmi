"""Read out a single cross-formula model after recovering complete raw offers."""

from __future__ import annotations

import numpy as np

from casmi.inverse import path_marginal
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery.refit_model_data import require

TRIAL = "cross_formula_issue"
MODELS = ("restricted", "blind", "cross", "outside", "separated", "integrated", "repeat")
PRIMARY = ("cross", "repeat")
ARMS = ("paired", "hazard", *MODELS, "hierarchy")


def hierarchy(groups, base, nominal, integrated):
    """Keep nominal conditional odds and integrated formula probabilities.

    Both model responses are absolute physical increments on the same restored
    axes. Widen separately before subtracting to preserve each FP32 channel.
    No adjustment is made on any sliced carrier or truncated group.
    """
    require(
        groups.shape == base.shape == nominal.shape == integrated.shape
        and groups.ndim == 2
        and base.dtype == np.float64
        and nominal.dtype == integrated.dtype == np.float32,
        "wrong raw score representation",
    )
    changes = np.stack((nominal, integrated), dtype=np.float64)
    changes[1] -= changes[0]
    result = path_marginal.prices(groups, base, changes)
    validate(groups, result, base + nominal, base + integrated)
    return result


def validate(groups, result, nominal, integrated):
    """Check all positions against the defining probability identities."""
    live = groups >= 0
    require(
        groups.shape == result.shape == nominal.shape == integrated.shape
        and all(not x[~live].any() and np.isfinite(x).all() for x in (result, nominal, integrated)),
        "invalid hierarchy offers",
    )
    i, j = np.nonzero(live)
    if not len(i):
        return
    # Independent group indexing, no assumptions on order or integer range.
    key = (i.astype(np.uint64) << 32) | groups[i, j].astype(np.uint64)
    require(groups[i, j].max() <= np.iinfo(np.uint32).max, "group identifier too large")
    unique, inv = np.unique(key, return_inverse=True)
    inv = inv.ravel()
    owner = (unique >> 32).astype(np.int64)

    def totals(values):
        rows = np.logaddexp.reduce(np.where(live, values, -np.inf), 1)
        grouped = np.full(len(unique), -np.inf)
        np.logaddexp.at(grouped, inv, values[i, j])
        return rows[owner], grouped

    old, den = totals(nominal)
    target, mass = totals(integrated)
    new, current = totals(result)
    require(
        np.allclose(new, old, atol=1e-10, rtol=0)
        and np.allclose(mass - target, current - new, atol=1e-10, rtol=0)
        and np.allclose(result[i, j] - current[inv], nominal[i, j] - den[inv], atol=1e-10, rtol=0),
        "incoherent owner, formula or conditional normalization",
    )


def compose(run, prices, menus, effects):
    """Construct the hierarchy on all four supports before any grading."""
    require(
        run.name == TRIAL
        and event.arms(run) == MODELS
        and run.PRIMARY == PRIMARY
        and tuple(prices) == tuple(menus) == tuple(effects) == event.ROLES,
        "wrong or incomplete cross-formula issuance",
    )
    result = {}
    for role in event.ROLES:
        result[role] = {}
        require(tuple(prices[role]) == tuple(effects[role]) == direct.POLICIES, "incomplete raw policy")
        for p in direct.POLICIES:
            table = menus[role][p]
            base = table.scores
            original = prices[role][p]
            delta = dict(zip(MODELS, effects[role][p], strict=True))
            require(
                tuple(original) == ARMS[:-1]
                and np.array_equal(table.sid >= 0, table.groups >= 0)
                and all(np.array_equal(base + step, original[k]) for k, step in delta.items()),
                "mismatched restored scores",
            )
            z = hierarchy(table.groups, base, delta["separated"], delta["integrated"])
            result[role][p] = {**original, "hierarchy": z}
    return result
