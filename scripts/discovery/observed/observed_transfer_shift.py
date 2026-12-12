"""Composition, energy margins and public evidence on raw searches, without outcomes."""

import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_transfer_inputs as inputs
from scripts.discovery import observed_transfer_issue as issue
from scripts.discovery import refit_model_data as data
from scripts.discovery import transfer_fit, transfer_prior_lookup
from scripts.discovery.refit_model_data import require

PIN = "834d4d63f0b76ab0f2da8f3ef2705b71235da2032e0a43c87a45de34962f8891"
EDGES = (0.5, 1, 2, 4, 8)


def feature_stats(table):
    return {
        field: dict(positive=float((v > 0).mean()), mean=float(v.mean()))
        for field, v in zip(transfer_prior_lookup.NAMES, table.T, strict=True)
    }


def inspect_role(role, output, weights):
    arrays, menus = inputs.load(role, issue.INPUTS[role])
    menu = menus["evidence"]
    live = menu.sid >= 0
    keep = live[:, 0]
    x = menu.scores[keep]
    groups = menu.groups[keep]
    ok = live[keep]
    cols = np.searchsorted(arrays["physical"], menu.sid[keep])
    public = arrays["public"][cols]
    rows = np.arange(len(x))
    joint = output.arms.index("joint")
    result = dict(n=len(keep), active=len(x))
    margin = np.where(ok[:, 1], x[:, 0] - x[:, 1], np.inf)
    buckets = np.searchsorted(EDGES, margin, side="right")
    grid = np.sort(groups, axis=1)
    distinct = 1 + np.sum((grid[:, 1:] != grid[:, :-1]) & (grid[:, :-1] >= 0), axis=1)
    same = (groups == groups[:, 0, None]).sum(1)
    top = np.exp(-np.logaddexp.reduce(np.where(ok, x - x[:, :1], -np.inf), axis=1))
    result.update(
        multi_formula=float((distinct > 1).mean()),
        marginal=np.quantile(margin[np.isfinite(margin)], [0.10, 0.25, 0.50, 0.75, 0.90]).tolist(),
        concentrated=float(top.mean()),
        median_groups=float(np.median(distinct)),
        same_formula_mean=float(same.mean()),
        leader=feature_stats(public[:, 0]),
        nonleader=feature_stats(public[:, 1:][ok[:, 1:]]),
    )
    for method in ("preserve", "cross"):
        price = getattr(output, method)[joint, keep]
        best = np.where(ok, price, -np.inf).argmax(1)
        changed = best > 0
        multiformula = groups[rows, best] != groups[:, 0]
        count = np.bincount(buckets, minlength=len(EDGES) + 1)
        flip = np.bincount(buckets[changed], minlength=len(EDGES) + 1)
        result[method] = dict(
            changed=int(changed.sum()),
            inventory=int(multiformula.sum()),
            bins=count.tolist(),
            flips=flip.tolist(),
            leader=feature_stats(public[rows, best]),
        )
        if method == "cross":
            base = menu.native[keep]
            increments = (public[rows, best] - public[:, 0]) * weights[1:]
            annotated = increments.sum(-1)
            raw = (weights[0] - 1) * (base[rows, best].astype(float) - base[:, 0])
            lift = price[rows, best] - price[:, 0]
            gap = x[:, 0] - x[rows, best]
            residual = lift + gap - raw - annotated
            result["cross"]["increments_on_promotions"] = {
                key: float(array[changed].mean())
                for key, array in {
                    "gain": lift,
                    "gap": gap,
                    "native_scale": raw,
                    "public": annotated,
                    "graph_ion": residual,
                    "synonym": increments[:, 1],
                    "public_above_gap": annotated > gap,
                }.items()
            }
    return result


def transport_rate(reference, visible):
    n = np.asarray(reference["bins"])
    share = np.asarray(visible["bins"])
    valid = n > 0
    return dict(
        reference=sum(reference["flips"]) / sum(reference["bins"]),
        supported=int(share[valid].sum()),
        observed=sum(visible["flips"]) / sum(visible["bins"]),
        standardized=float(
            share[valid] @ (np.asarray(reference["flips"])[valid] / n[valid]) / share[valid].sum()
        ),
    )


def read():
    states, _ = issue.load(PIN)
    header = transfer_fit.ROOT / "fit" / "fit.json"
    require(data.digest(header) == issue.FIT, "changed transfer calibration")
    info = json.loads(header.read_bytes())["reports"]["joint"]
    require(
        tuple(info["columns"][-12:]) == transfer_prior_lookup.NAMES and info["columns"][0] == "energy",
        "wrong effects",
    )
    weights = np.asarray(info["coefficients"][:1] + info["coefficients"][-12:])
    out = {k: inspect_role(k, v["evidence"], weights) for k, v in states.items()}
    out["composition"] = {
        method: transport_rate(out["prospective"][method], out["test"][method])
        for method in ("preserve", "cross")
    }
    return out


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = read()
    result.update(
        scope=scope.report(), usage=usage.process(), pin=PIN, script=data.digest(__file__), edges=EDGES
    )
    path = inputs.ROOT / "shift.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(data.digest(path), result["composition"], result["usage"], result["scope"])
