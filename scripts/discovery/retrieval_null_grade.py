"""Read matched formula and source positions, then learn a family-held update at nominated ranks."""

import argparse
import json

import numpy as np
from scipy.optimize import minimize

from casmi import usage
from scripts.discovery import retrieval_free_grade as old
from scripts.discovery import retrieval_null as issue
from scripts.discovery import round_grade, system_grade, v13_scalar_audit
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "8ea4e4cebcd1b1ea97a0fa8d77cdb23e376d93c9f783bd83679e5a0d924d2657"


def signals(prices):
    raw, bits, a, b, part = (
        prices[k].astype(float) for k in ("duplex", "bits", "mean_bits", "mean_learned", "partition")
    )
    require(np.min(part - a - b) >= -0.04, "partition below expectation")
    return dict(
        raw=raw,
        bits=bits,
        learned=raw - bits,
        mean_bits=a,
        mean_learned=b,
        mean=a + b,
        partition=part,
        rb=bits - a,
        rl=raw - bits - b,
        center=raw - a - b,
        ratio=raw - part,
    )


def fit(x, groups, target):
    ids, inverse = np.unique(groups, return_inverse=True)
    hits = np.bincount(inverse, weights=target)
    require(hits.max() == 1, "ambiguous choice")
    use = hits[inverse] > 0
    z = x[use]
    y = target[use].astype(float)
    g = groups[use]
    require(len(ids) > 0 and np.all(np.diff(g.astype(int)) >= 0), "unordered choice set")
    start = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    ix = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(g)]))
    center = np.zeros(x.shape[1])
    center[0] = 1
    precision = np.full(x.shape[1], 25.0)
    precision[:2] = 1, 4

    def likelihood(beta):
        score = z @ beta
        score -= np.maximum.reduceat(score, start)[ix]
        p = np.exp(score)
        denom = np.add.reduceat(p, start)
        residual = beta - center
        value = np.log(denom).sum() - y @ score + 0.5 * residual @ (precision * residual)
        grad = z.T @ (p / denom[ix] - y) + precision * residual
        return value, grad

    result = minimize(likelihood, center, method="L-BFGS-B", jac=True, options={"ftol": 1e-12, "gtol": 1e-7})
    require(result.success and np.isfinite(result.x).all(), str(result.message))
    return result.x


def crossfit(x, group, hit, family):
    folds = np.unique(family, return_inverse=True)[1] % 8
    require(
        np.array_equal(folds[1:][group[1:] == group[:-1]], folds[:-1][group[1:] == group[:-1]]), "split group"
    )
    values = np.empty(len(x))
    coefs = []
    for fold in np.unique(folds):
        train = folds != fold
        beta = fit(x[train], group[train], hit[train])
        values[~train] = x[~train] @ beta
        coefs.append(beta.tolist())
    return values, dict(full=fit(x, group, hit).tolist(), folds=coefs)


class Window:
    def __init__(self, positions, terms):
        order = positions.base
        owner = positions.owner[order]
        idx = np.arange(len(order))
        local = idx - np.maximum.accumulate(np.where(np.r_[True, owner[1:] != owner[:-1]], idx, 0))
        select = np.flatnonzero(local < 25)
        sort = np.argsort(positions.group[order[select]], kind="stable")
        chosen = select[sort]
        rows = order[chosen]
        self.x = np.column_stack(
            [positions.z[rows], -np.log1p(local[chosen])]
            + [terms[k][rows] for k in ("bits", "learned", "mean_bits", "mean_learned", "partition")]
        )
        self.rows = rows
        self.positions = positions
        self.groups = positions.group[rows]

    def swap(self, price):
        base = self.positions.rank
        rank = base.copy()
        order = np.lexsort((base[self.rows], -price, self.groups))
        require(np.array_equal(self.groups[order], self.groups), "changed nomination")
        rank[self.rows[order]] = base[self.rows]
        return -rank.astype(float)


def calibration(name, window, slots, transfer):
    if name == "w1":
        ids = issue.previous.previous.drawings.axes()[0]
        panel = v13_scalar_audit.align(ids)
        labels = (
            slots[window.rows]
            .select("qid", "mk")
            .join(
                panel.select("qid", "truth_key", "merged_family"),
                on="qid",
                how="left",
                validate="m:1",
                maintain_order="left",
            )
        )
        require(not any(labels.null_count().row(0)), "missing calibration owner")
        hit = (labels["mk"] == labels["truth_key"]).to_numpy()
        family = labels["merged_family"].to_numpy()
    else:
        saved = read_receipt(issue.ROOT / "w1.json", transfer)
        require(
            saved["source"] == PIN and saved["code"] == digest(__file__), "wrong transferred coefficients"
        )
    result = {}
    params = {}
    for key, n in (("foreground", 4), ("corrected", 7)):
        x = window.x[:, :n]
        if name == "w1":
            price, params[key] = crossfit(x, window.groups, hit, family)
        else:
            price = x @ np.asarray(saved["params"][key]["full"])
        result[key] = window.swap(price)
    return result, params


def run(name, transfer):
    prices = issue.read(name, PIN)
    # The common panel reader takes the trial vector solely to check its length.
    slots, z, outcome, family, masks, member = old.panel(name, dict(prices, free=prices["duplex"]))
    source = old.source_positions(slots, z, member)
    formula = old.old.Positions(slots, z)
    terms = signals(prices)
    baseline = outcome(z)
    window = Window(source, terms)
    require(np.array_equal(baseline, outcome(window.swap(window.x[:, 0]))), "failed nominee control")
    values = {"v13": baseline, "listed_v13": outcome(z, True)}
    calibrated, params = calibration(name, window, slots, transfer)
    for k, v in calibrated.items():
        values[k] = outcome(v)
    for tag, raw in terms.items():
        values[tag] = outcome(raw)
        values["listed_" + tag] = outcome(raw, True)
        values["pos_" + tag] = outcome(source.adjust(raw, 0.25))
        values["neg_" + tag] = outcome(source.adjust(raw, -0.25))
        if tag in ("raw", "center", "ratio"):
            values["formula_" + tag] = outcome(formula.adjust(raw, 0.25))
    pairs = [(k, "v13") for k in values if k.startswith(("pos_", "neg_", "formula_"))]
    pairs.extend((k, "raw") for k in terms if k != "raw")
    pairs.extend(("listed_" + k, "listed_raw") for k in terms if k != "raw")
    pairs.extend([("foreground", "v13"), ("corrected", "v13"), ("corrected", "foreground")])
    if name == "w1":
        report = system_grade.intervals(family, masks, values, pairs)
    else:
        report = dict(scores={}, counts={}, contrasts={f"{a} - {b}": {} for a, b in pairs})
        for key, mask in masks.items():
            changes = np.stack([(values[a] - values[b])[mask] for a, b in pairs], axis=1)
            point, band = round_grade.intervals(family[mask], changes[:, :, None])
            report["scores"][key] = {k: float(v[mask].mean()) for k, v in values.items()}
            report["counts"][key] = dict(n=int(mask.sum()), families=len(np.unique(family[mask])))
            for i, (a, b) in enumerate(pairs):
                report["contrasts"][f"{a} - {b}"][key] = dict(
                    delta=float(changes[:, i].mean()),
                    ci95=point[i, 0].tolist(),
                    simultaneous95=band[i, 0].tolist(),
                )
    report.update(source=PIN, code=digest(__file__), transfer=transfer, params=params, allow_promotion=False)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", choices=issue.previous.PANELS, required=True)
    p.add_argument("--transfer")
    args = p.parse_args()
    require((args.name == "w1") == (args.transfer is None), "wrong transfer")
    with usage.Scope() as scope:
        result = run(args.name, args.transfer)
    result.update(scope=scope.report(), process=usage.process())
    path = issue.ROOT / f"{args.name}.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(path, digest(path), result["process"], result["scope"])
