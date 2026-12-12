"""Adaptive historical stress of rival pressure and intervention support.

Release levels and changes are separate estimands. Never evaluate a pair
using two different training sets or use the public score of a held anchor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from casmi.eval import deltas, transfer
from casmi.eval import forecast as fc
from casmi.eval.replay import require
from casmi.usage import process

MENU = (
    *fc.MENU,
    "shift",
    "c2_shift",
    "level_price",
    "exact_shift",
    "legacy_shift",
    "discordant",
    "q0",
    "qhalf",
    "q1",
)
FIRST_REPORT = "cbdac6293cf84f75b60398674db94db1af49fc60b6079e0c1a8ab129a6f159fd"


def discordance(rr):
    """Log ratio of fractional wins in paired, discordant questions."""
    require(rr.ndim == 2 and np.all((rr >= 0) & (rr <= 1)), "invalid responses")
    wins = np.log(0.5 + rr.T @ (1 - rr))
    return wins - wins.T


def shift(p, y, train):
    require(np.all((p > 0) & (p < 1)) and train.any(), "log odds require interior scores and a training set")
    x = logit(p)
    return expit(x[:, None] + np.median(logit(y[train]) - x[train, None], axis=0))


@dataclass(frozen=True)
class Panel:
    base: fc.Design
    paired: np.ndarray
    cleared: np.ndarray
    reference_physics: float
    price: float
    q: float

    def __post_init__(self):
        d = self.base
        require(
            0 <= self.q <= 1
            and 0 < self.price <= 1
            and 0 <= self.reference_physics <= 1
            and self.paired.shape == (len(d.family), len(d.family))
            and np.array_equal(np.isfinite(self.cleared), d.family == "modern")
            and not np.isfinite(self.cleared[d.reference])
            and np.all(np.isnan(self.cleared) | ((self.cleared >= 0) & (self.cleared <= 1))),
            "invalid controls or missing modern interventions",
        )

    def apply(self, y, train):
        """One conditional fit for each column of public observations."""
        d = self.base
        require(
            y.ndim == 2 and y.shape[0] == len(train) and np.all((y[train] > 0) & (y[train] < 1)),
            "bad outcomes",
        )
        levels = {k: v.predict(y) for k, v in d.models(train).items()}
        for name, p in (("c2_shift", d.c2), ("exact_shift", d.mix), ("legacy_shift", d.legacy)):
            levels[name] = shift(p, y, train)
        relative = logit(y[train])[None, :, :] + self.paired[:, train, None]
        levels["discordant"] = expit(np.median(relative, axis=1))
        # No mixed-coverage within-lineage pairs. All four modern runs have
        # the intervention, and no other lineage has it.
        observed = np.isfinite(self.cleared)
        local = dict(levels)
        for name, p in (("c2_shift", d.c2), ("exact_shift", d.mix), ("legacy_shift", d.legacy)):
            local[name] = np.broadcast_to(0.25 * p[:, None], y.shape)
        a = d.reference
        for name, q in (("shift", self.q), ("q0", 0.0), ("qhalf", 0.5), ("q1", 1.0)):
            signal = d.c2.copy()
            signal[observed] = (1 - q) * d.c2[observed] + q * self.cleared[observed]
            local[name] = np.broadcast_to(0.25 * signal[:, None], y.shape)
            p = levels["c2_shift"].copy()
            if train[a]:
                anchor = (1 - q) * d.c2[a] + q * self.reference_physics
                p[observed] = y[a] + self.price * (signal[observed, None] - anchor)
            levels[name] = p
        levels["level_price"] = local["level_price"] = levels["shift"]
        return levels, local


def load(data):
    h, panel, masks, rr, knockout = deltas.archive(data)
    attributes = fc.mechanisms(data, panel)
    _, d, _ = fc.build_design(data, h, masks, rr, knockout, attributes)
    ref = json.loads(transfer.checked(data / transfer.TABLE, transfer.TABLE_HASH).read_text())
    ref = ref["system_metrics"]["v13_pure_phys_db"]["v13_C2"]
    c2 = masks["v13_C2"]
    q = 1 - float(attributes[c2, 1].mean())
    price = fc.SLOPE * 0.85 * c2.sum() / masks["v13_C1C2"].sum()
    return h, Panel(d, discordance(rr[c2]), knockout, ref, price, q)


def loss(levels, local, y):
    i, j = np.triu_indices(len(y), 1)
    delta = local[i] - local[j]
    actual = y[i] - y[j]
    regret = (abs(actual) * (0.5 - 0.5 * np.sign(delta * actual))).mean(0)
    return abs(levels - y).mean(0) + abs(actual - delta).mean(0) + regret


def fit_blocks(panel, y):
    """Inner leave-lineage-out forecasts and outer shared endpoint estimates."""
    family = panel.base.family
    cache = {}

    def fit(train):
        key = train.tobytes()
        if key not in cache:
            cache[key] = panel.apply(y[:, None], train)
        return cache[key]

    def choice(train):
        costs = []
        for group in np.unique(family[train]):
            held = train & (family == group)
            p, local = fit(train & ~held)
            costs.append(
                loss(
                    np.column_stack([p[k][held] for k in MENU]),
                    np.column_stack([local[k][held] for k in MENU]),
                    y[held, None],
                )
            )
        scores = dict(zip(MENU, np.mean(costs, axis=0).tolist(), strict=True))
        return min(scores, key=scores.get), scores

    return fit, choice


def crossfit(panel, y):
    family = panel.base.family
    i, j = np.triu_indices(len(y), 1)
    fit, choose = fit_blocks(panel, y)
    keys = (*MENU, "nested")
    levels = {k: np.full_like(y, np.nan) for k in keys}
    pairs = {k: np.full(len(i), np.nan) for k in keys}
    selected = {}
    for n in (1, 2):
        for block in combinations(np.unique(family), n):
            held = np.isin(family, block)
            p, local = fit(~held)
            best, scores = choose(~held)
            selected["/".join(block)] = {"recipe": best, "loss": scores}
            use = held[i] & held[j] & ((family[i] == family[j]) == (n == 1))
            for k in keys:
                method = best if k == "nested" else k
                if n == 1:
                    levels[k][held] = p[method][held, 0]
                compare = (local if n == 1 else p)[method][:, 0]
                pairs[k][use] = compare[i[use]] - compare[j[use]]
    require(all(np.isfinite(x).all() for x in (*levels.values(), *pairs.values())), "missing prediction")
    # Keep contrasts on exactly the same orientation as the original ledger.
    losses = {}
    for k in keys:
        values = []
        for g in np.unique(family):
            held = family == g
            use = held[i] & held[j]
            delta = y[i[use]] - y[j[use]]
            pred = pairs[k][use]
            values.append(
                abs(levels[k][held] - y[held]).mean()
                + abs(delta - pred).mean()
                + deltas.utility(delta, pred)["regret"]
            )
        losses[k] = float(np.mean(values))
    winner = min(MENU, key=losses.get)
    return (
        levels,
        pairs,
        dict(
            inner=selected,
            outer_loss=losses,
            posthoc_choice=winner,
            nested_minus_posthoc=losses["nested"] - losses[winner],
        ),
    )


def permutations(panel, y, draws=4096):
    """Same randomization as the original replay, now pricing search across local rules."""
    family = panel.base.family
    rng = np.random.default_rng(20261211)
    values = np.broadcast_to(y[:, None], (len(y), draws + 1)).copy()
    groups = np.unique(family)
    for g in groups:
        rows = np.flatnonzero(family == g)
        values[rows, 1:] = y[rows][rng.random((len(rows), draws)).argsort(axis=0)]
    total = 0
    losses = {}
    for g in groups:
        hold = family == g
        i, j = np.triu_indices(hold.sum(), 1)
        _, local = panel.apply(values, ~hold)
        truth = values[hold][i] - values[hold][j]
        total += len(i)
        for key, p in local.items():
            diff = p[hold][i] - p[hold][j]
            losses[key] = losses.get(key, 0.0) + (abs(truth) * (0.5 - 0.5 * np.sign(truth * diff))).sum(0)
    # Zero change pays half the gap. The three quarter controls have exactly
    # the same signs as their *_shift local counterparts on every shuffle.
    i, j = np.triu_indices(len(y), 1)
    gap = abs(y[i] - y[j])[family[i] == family[j]]
    losses["zero"] = np.full(draws + 1, 0.5 * gap.sum())
    best = np.min(list(losses.values()), axis=0)
    target = losses["shift"][0]
    return {
        "observed_regret": {k: float(v[0] / total) for k, v in losses.items()},
        "fraction_no_worse": {k: float(np.mean(v[1:] <= v[0] + 1e-12)) for k, v in losses.items()},
        "best_rule_regret_quantiles": np.quantile(best[1:] / total, [0.025, 0.5, 0.975]).tolist(),
        "fraction_any_rule_beats_primary": float(np.mean(best[1:] <= target + 1e-12)),
        "fraction_any_rule_beats_observed_best": float(np.mean(best[1:] <= best[0] + 1e-12)),
    }


def sensitivity(h, panel, levels, deltas_hat, actual, masks):
    d = panel.base
    i, j = np.triu_indices(len(h.names), 1)
    shifts = {}
    for group in np.unique(h.family):
        new_level = np.empty_like(levels)
        new_delta = np.empty_like(deltas_hat)
        for n in (1, 2):
            for block in combinations(np.unique(h.family), n):
                held = np.isin(h.family, block)
                train = ~held & (h.family != group)
                p, local = panel.apply(h.public[:, None], train)
                use = held[i] & held[j] & ((h.family[i] == h.family[j]) == (n == 1))
                if n == 1:
                    new_level[held] = p["shift"][held, 0]
                pred = (local if n == 1 else p)["shift"][:, 0]
                new_delta[use] = pred[i[use]] - pred[j[use]]
        changes = np.sign(new_delta) != np.sign(deltas_hat)
        shifts[group] = dict(
            levels=transfer.errors(new_level, h.public),
            **{
                name: deltas.utility(actual[use], new_delta[use]) | {"changed": int(changes[use].sum())}
                for name, use in masks.items()
                if use.any()
            },
        )
    active = np.isfinite(panel.cleared[i]) & np.isfinite(panel.cleared[j])
    switches = {}
    for k in np.flatnonzero(active):
        a, b = i[k], j[k]
        full = d.c2[a] - d.c2[b]
        clean = panel.cleared[a] - panel.cleared[b]
        root = float(full / (full - clean)) if full * clean < 0 else None
        switches[h.names[a] + " - " + h.names[b]] = dict(
            full=float(full),
            cleared=float(clean),
            threshold=root,
            predicted=float(deltas_hat[k]),
            actual=float(actual[k]),
        )
    return dict(delete=shifts, modern_thresholds=switches)


def report(h, panel):
    y = h.public
    levels, pairs, selection = crossfit(panel, y)
    actual, masks = fc.cohorts(panel.base, y)
    recent = np.isin(h.family, ["writer", "modern"])
    i, j = np.triu_indices(len(y), 1)
    a = panel.base.reference
    comparison = {}
    for k in np.flatnonzero((i == a) | (j == a)):
        sign = 1 if j[k] == a else -1
        name = h.names[i[k] if sign == 1 else j[k]]
        comparison[name] = dict(
            public=float(sign * actual[k]), predicted={m: float(sign * v[k]) for m, v in pairs.items()}
        )
    fit, choose = fit_blocks(panel, y)
    p, local = fit(~recent)
    nested, _ = choose(~recent)
    left, right = np.triu_indices(recent.sum(), 1)
    same = h.family[recent][left] == h.family[recent][right]
    obs = y[recent]
    newer = {}
    for key in (*MENU, "nested"):
        model = nested if key == "nested" else key
        lv = p[model][recent, 0]
        within = local[model][recent, 0]
        change = np.where(same, within[left] - within[right], lv[left] - lv[right])
        newer[key] = dict(
            levels=transfer.errors(lv, obs),
            pairs=deltas.utility(obs[left] - obs[right], change),
            predictions=lv.tolist(),
        )
    return {
        "levels": {
            label: {k: transfer.errors(v[use], y[use]) for k, v in levels.items()}
            for label, use in {
                "all": np.ones(len(y), bool),
                **{g: h.family == g for g in np.unique(h.family)},
            }.items()
        },
        "paired": {
            label: {
                k: transfer.errors(v[use], actual[use]) | deltas.utility(actual[use], v[use])
                for k, v in pairs.items()
            }
            for label, use in masks.items()
            if use.any()
        },
        "all_frontier_held": dict(names=list(np.asarray(h.names)[recent]), results=newer, nested=nested),
        "versus_v13": comparison,
        "sensitivity": sensitivity(h, panel, levels["shift"], pairs["shift"], actual, masks),
        "selection": selection,
        "randomization": permutations(panel, y),
        "predictions": dict(
            names=list(h.names),
            family=h.family.tolist(),
            conditions=list(h.conditions),
            public=y.tolist(),
            paired_i_minus_j=np.column_stack((i, j)).tolist(),
            actual=actual.tolist(),
            held={k: v.tolist() for k, v in levels.items()},
            predicted_delta={k: v.tolist() for k, v in pairs.items()},
            anchor_active=(
                (np.isfinite(panel.cleared[i]) ^ np.isfinite(panel.cleared[j]))
                & (h.family[i] != h.family[a])
                & (h.family[j] != h.family[a])
            ).tolist(),
            paired_knockout=(np.isfinite(panel.cleared[i]) & np.isfinite(panel.cleared[j])).tolist(),
        ),
        "q": panel.q,
        "price": panel.price,
        "level_intervention_support": [h.names[i] for i in np.flatnonzero(np.isfinite(panel.cleared))],
        "allow_promotion": False,
        "scope": "Adaptive follow-up on pre-inspected public scores. The v13 reference intervention has a DB-only roster.",
    }


def influence(predictions):
    """Delete each endpoint from the fixed local decisions, without refitting."""
    names = np.array(predictions["names"])
    family = np.array(predictions["family"])
    i, j = np.array(predictions["paired_i_minus_j"]).T
    require(np.array_equal(np.triu_indices(len(names), 1), np.array([i, j])), "changed pair order")
    actual = np.array(predictions["actual"])
    deltas_hat = predictions["predicted_delta"]
    keep = {
        "all": np.ones(len(names), bool),
        **{n: names != n for n in names},
        "both_v31": ~np.isin(names, ["v31_f010", "v31_f035"]),
        "modern": family != "modern",
    }
    results = {}
    for drop, allowed in keep.items():
        select = allowed[i] & allowed[j] & (family[i] == family[j])
        if select.any():
            results[drop] = {
                key: deltas.utility(actual[select], np.asarray(deltas_hat[key])[select])
                for key in ("shift", "c2_shift", "legacy_shift")
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pair", nargs=2, type=Path, metavar=("CONTROL", "TRIAL"))
    mode.add_argument(
        "--influence", action="store_true", help="Endpoint deletions on the existing odds ledger"
    )
    args = parser.parse_args()
    data = Path("data")
    if args.influence:
        completed = json.loads((data / fc.ROOT / "odds.json").read_text())
        require(completed["first_report_without_usage"] == FIRST_REPORT, "different historical replay")
        result = influence(completed["predictions"])
        print(json.dumps(dict(matched_local=result, usage=process()), indent=2, allow_nan=False))
        return
    if args.pair:
        from casmi.eval.forecast_pair import compare

        print(json.dumps(compare(data, *args.pair), allow_nan=False, indent=2))
        return
    prior = json.loads((data / fc.ROOT / "report.json").read_text())
    prior.pop("usage")
    digest = hashlib.sha256(json.dumps(prior, sort_keys=True).encode()).hexdigest()
    require(digest == FIRST_REPORT, "first report changed")
    h, panel = load(data)
    result = report(h, panel)
    for key in fc.MENU:
        for field in ("held", "predicted_delta"):
            np.testing.assert_allclose(
                result["predictions"][field][key],
                prior["predictions"][field][key],
                atol=1e-12,
                rtol=0,
            )
    result.update(first_report_without_usage=digest, source_sha256=prior["source_sha256"], usage=process())
    path = data / fc.ROOT / "odds.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"path": str(path), "usage": result["usage"]}))


if __name__ == "__main__":
    main()
