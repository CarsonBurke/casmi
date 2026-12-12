"""Compare leader turnover across acquisition sources on frozen raw rankings."""

from __future__ import annotations

import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_transfer_inputs as inputs
from scripts.discovery import observed_transfer_issue as issue
from scripts.discovery import observed_transfer_shift as shift
from scripts.discovery import refit_model_data as data
from scripts.discovery import transfer_fit, transfer_prior_lookup
from scripts.discovery.refit_model_data import require

REFERENCE = "6404308ab889486384b75c319abed9d3353b6f6ebe196bcf26e3bbd1d1efb5d5"
SOURCES = {"enveda-180": 700, "enveda-np-examples": 38, "massbank": 300, "gnps": 400}
FIELDS = ("in_coconut", "pc_literature", "pc_synonyms")
METHODS = ("preserve", "cross")
BINS = len(shift.EDGES) + 1


def attributes(public):
    """Count positives and average log1p counts over the selected positions."""
    result = {}
    for field in FIELDS:
        values = public[:, transfer_prior_lookup.NAMES.index(field)]
        result[field] = dict(positive=int((values > 0).sum()), mean=float(values.mean(dtype=np.float64)))
    return dict(total=len(public), **result)


def describe(menu, scores, arrays, mask, public_weight):
    """Count each active owner once. The declared source denominator also includes empty menus."""
    live = menu.sid >= 0
    require(
        mask.shape == (len(live),)
        and mask.dtype == bool
        and live.shape[1] >= 2
        and not (live[:, 1:] & ~live[:, :-1]).any()
        and np.array_equal(live, menu.groups >= 0),
        "invalid assignment or live columns",
    )
    keep = mask & live[:, 0]
    require(keep.any(), "no active owners")
    ok = live[keep]
    ids = menu.sid[keep]
    prices = menu.scores[keep]
    groups = menu.groups[keep]
    require(
        not ((prices[:, 1:] > prices[:, :-1]) & ok[:, 1:]).any() and np.isfinite(prices[ok]).all(),
        "changed base order",
    )
    physical = arrays["physical"]
    cols = np.searchsorted(physical, ids)
    require(
        (cols < len(physical)).all() and np.array_equal(physical[cols[ok]], ids[ok]),
        "unmatched physical id",
    )
    public = arrays["public"][cols]
    rows = np.arange(len(prices))
    gap = np.where(ok[:, 1], prices[:, 0] - prices[:, 1], np.inf)
    bucket = np.searchsorted(shift.EDGES, gap, side="right")
    finite = gap[np.isfinite(gap)]
    out = dict(
        owners=int(mask.sum()),
        active=len(rows),
        singleton=len(rows) - len(finite),
        median_gap=float(np.median(finite)) if len(finite) else None,
        bins=np.bincount(bucket, minlength=BINS).tolist(),
        leader=attributes(public[:, 0]),
        nonleader=attributes(public[:, 1:][ok[:, 1:]]) if ok[:, 1:].any() else None,
    )
    for method in METHODS:
        price = getattr(scores, method)[scores.arms.index("joint"), keep]
        require(np.isfinite(price[ok]).all(), "nonfinite joint score")
        best = np.where(ok, price, -np.inf).argmax(1)
        flipped = best != 0
        out[method] = dict(
            changed=int(flipped.sum()),
            inventory=int((groups[rows, best] != groups[:, 0]).sum()),
            flips=np.bincount(bucket[flipped], minlength=BINS).tolist(),
            leader=attributes(public[rows, best]),
        )
        if method == "cross" and flipped.any():
            increased = (public[rows, best] - public[:, 0])[flipped] * public_weight
            out[method]["public"] = float(increased.sum(1).mean())
            out[method]["synonym"] = float(
                increased[:, transfer_prior_lookup.NAMES.index("pc_synonyms")].mean()
            )
    return out


def standardized(source, visible):
    """Apply source change rates to visible frequencies on shared gap support only.

    The effective sample size reflects reweighting, without any assumption of
    independently sampled visible owners or a known sampling distribution.
    """
    n = np.asarray(source["bins"])
    t = np.asarray(visible["bins"])
    use = (n > 0) & (t > 0)
    mass = int(t[use].sum())
    require(mass > 0, "no common support")
    weights = t[use] / n[use]
    out = dict(
        support=mass,
        excluded=int(t.sum()) - mass,
        effective=float(mass**2 / (weights**2 @ n[use])),
        smallest_bin=int(n[use].min()),
        max_relative_weight=float(weights.max() * n.sum() / mass),
    )
    for method in METHODS:
        flips = np.asarray(source[method]["flips"])
        actual = np.asarray(visible[method]["flips"])
        require(
            ((flips >= 0) & (flips <= n)).all() and ((actual >= 0) & (actual <= t)).all(),
            "more changes than owners",
        )
        expected = float(weights @ flips[use])
        observed = int(actual[use].sum())
        out[method] = dict(
            source=float(flips.sum() / n.sum()),
            expected=expected / mass,
            observed=observed / mass,
            difference=(expected - observed) / mass,
        )
    return out


def check(total, reference):
    require(
        total["active"] == reference["active"]
        and total["owners"] == reference["n"]
        and total["median_gap"] == reference["marginal"][2]
        and all(
            np.isclose(total["cross"][name], reference["cross"]["increments_on_promotions"][name])
            for name in ("public", "synonym")
        )
        and all(
            total["bins"] == reference[m]["bins"]
            and all(total[m][k] == reference[m][k] for k in ("changed", "inventory", "flips"))
            for m in METHODS
        ),
        "disagrees with frozen aggregate",
    )


def read():
    states, receipt = issue.load(shift.PIN)
    path = inputs.ROOT / "shift.json"
    require(data.digest(path) == REFERENCE, "different aggregate shift report")
    reference = json.loads(path.read_bytes())
    require(
        reference["script"] == data.digest(shift.__file__)
        and reference["pin"] == shift.PIN
        and tuple(reference["edges"]) == shift.EDGES,
        "changed shift protocol",
    )
    header = transfer_fit.ROOT / "fit" / "fit.json"
    require(data.digest(header) == issue.FIT, "changed fit")
    info = json.loads(header.read_bytes())["reports"]["joint"]
    width = len(transfer_prior_lookup.NAMES)
    require(tuple(info["columns"][-width:]) == transfer_prior_lookup.NAMES, "changed feature order")
    public_weight = np.asarray(info["coefficients"][-width:])
    totals = {}
    for role in ("test", "prospective"):
        arrays, menus = inputs.load(role, issue.INPUTS[role])
        ids = arrays["ids"]
        require(receipt["reports"][role]["owners"] == data.sha(ids), "changed score axis")
        menu = menus["evidence"]
        output = states[role]["evidence"]
        totals[role] = describe(menu, output, arrays, np.ones(len(ids), bool), public_weight)
        check(totals[role], reference[role])
        if role == "test":
            del arrays, menus, ids, menu, output
            continue

        # Only the custodian's verified prospective identifiers reach the judge.
        from scripts.discovery import prospective_judge

        origin = prospective_judge.attach(ids, prospective_judge.PIN)["source"].to_numpy()
        require(
            {s: int((origin == s).sum()) for s in np.unique(origin)} == SOURCES,
            "unexpected source partition",
        )
        for name in SOURCES:
            totals[name] = describe(menu, output, arrays, origin == name, public_weight)
    for field in ("active", "owners", "bins"):
        require(
            np.array_equal(np.sum([totals[s][field] for s in SOURCES], axis=0), totals["prospective"][field]),
            "incomplete source counts",
        )
    for method in METHODS:
        require(
            np.array_equal(
                np.sum([totals[s][method]["flips"] for s in SOURCES], axis=0),
                totals["prospective"][method]["flips"],
            ),
            "incomplete source changes",
        )
    return dict(
        summary=totals,
        comparison={s: standardized(totals[s], totals["test"]) for s in ("prospective", *SOURCES)},
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = read()
    result.update(
        script=data.digest(__file__),
        pin=shift.PIN,
        edges=shift.EDGES,
        process=usage.process(),
        scope=scope.report(),
    )
    print(json.dumps(result, allow_nan=False))
