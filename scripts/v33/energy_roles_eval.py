"""Grade locked one-observation scores with one vote per owner, including singletons."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi import receipt, usage
from casmi.cache import release_random
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.molstore import MolStore, mol_cache
from scripts.v33 import energy_roles_score as issue
from scripts.v33 import ion_direction_read
from scripts.v33 import response_judge as judge

LOCK = "45c0e0b1370bea0a00948ab7db8708e7c02f5c277e8c300a8a1e89d2c3855862"
KEYS = ("single", "both", "exchange", "ties", "single_s", "single_t")


def read():
    proof = json.loads(checked(issue.SCORES.with_suffix(".json"), LOCK).read_bytes())
    require(
        proof["role"] == issue.HELD and proof["issuer"] == receipt.file_digest(Path(issue.__file__)),
        "issuer changed",
    )
    table = issue.inputs()
    scores = np.load(checked(issue.SCORES, proof["scores"]["sha256"]), allow_pickle=False)
    require(scores.shape == (len(table), 2) and np.isfinite(scores).all(), "bad score layout")
    require(np.array_equal(scores[table["selected"].to_numpy()], issue.reference()), "changed signed margin")
    return table, scores


def credit(scores):
    result = judge.measures(scores)
    return np.column_stack([result[k] for k in KEYS])


def group_scores(table, scores):
    anchor = table["selected"].to_numpy()
    same = table["same_channel"].to_numpy()
    group = anchor.cumsum() - 1
    ids = np.flatnonzero(anchor)
    selected = table["pair"].to_numpy()
    require(
        anchor[0] and np.array_equal(selected[ids][group], selected) and len(np.unique(selected)) == len(ids),
        "misordered groups",
    )
    require(same[anchor].all(), "anchor outside original channel")
    n = len(ids)

    def average(values, use):
        total = np.zeros((n, values.shape[1]))
        np.add.at(total, group[use], values[use])
        counts = np.bincount(group[use], minlength=n)
        means = total / np.maximum(counts[:, None], 1)
        none = counts == 0
        means[none] = values[ids[none]]
        return means

    def pick(order):
        first = ids.copy()
        labels, pos = np.unique(group[order], return_index=True)
        first[labels] = order[pos]
        return scores[first]

    loc = np.flatnonzero(same)
    energy = table["energy"].to_numpy()[loc]
    control = average(scores[ids][group], same)
    require(np.array_equal(np.sign(control), np.sign(scores[ids])), "repetition changed the assignment")
    signals = {
        "anchor": scores[ids],
        "first_alt": pick(np.flatnonzero(same & ~anchor)),
        "low": pick(loc[np.argsort(energy, kind="stable")]),
        "high": pick(loc[np.argsort(-energy, kind="stable")]),
        "nonstepped": average(scores, same & ~table["stepped"].to_numpy()),
        "pooled": average(scores, same),
        "all_channels": average(scores, np.ones(len(scores), bool)),
    }
    points = {name: credit(value) for name, value in signals.items()}
    observed = credit(scores)
    points["uniform"] = average(observed, same)
    oracle = np.zeros((n, 2))
    np.maximum.at(oracle, group[same], observed[same, -2:])
    limits = {"same_n": np.bincount(group[same], minlength=n), "oracle": oracle.mean(1)}
    for field in ("guard_target", "distinct_mean"):
        limits[field] = np.bincount(group[same & table[field].to_numpy()], minlength=n) > 0
    return signals, points, limits


def evaluate(points, limits, component, masks, draws=4096):
    index, mult = judge.component_draws(component, draws)
    results = {}
    for name, mask in masks.items():
        if not mask.any():
            continue
        ids, group = np.unique(index[mask], return_inverse=True)
        weights = mult[:, ids]
        counts = weights @ np.bincount(group).astype(float)
        result = {
            "n": int(mask.sum()),
            "components": len(ids),
            "extra": int(np.sum(limits["same_n"][mask] - 1)),
            "oracle": float(limits["oracle"][mask].mean()),
            "means": {
                k: dict(zip(KEYS[:4], a[mask, :4].mean(0).tolist(), strict=True)) for k, a in points.items()
            },
        }
        for baseline in ("anchor", "uniform"):
            d = (points["pooled"] - points[baseline])[mask]
            differences = d[:, :3]
            totals = np.zeros((len(ids), 3))
            np.add.at(totals, group, differences)
            good = counts > 0
            samples = (weights[good] @ totals) / counts[good, None]
            change = {
                "delta": dict(zip(KEYS[:3], differences.mean(0).tolist(), strict=True)),
                "directions_gained": float(np.maximum(d[:, -2:], 0).sum()),
                "directions_lost": float(np.maximum(-d[:, -2:], 0).sum()),
                "empty_draws": int((~good).sum()),
            }
            if len(ids) > 1:
                change["ci95"] = dict(
                    zip(KEYS[:3], np.quantile(samples, [0.025, 0.975], axis=0).T.tolist(), strict=True)
                )
                change["single_ci975"] = np.quantile(samples[:, 0], [0.0125, 0.9875]).tolist()
            result["vs_" + baseline] = change
        results[name] = result
    return results


def main():
    scope = usage.Scope()
    out = issue.ROOT / "evaluation.json"
    rows_file = issue.ROOT / "held_margins.npz"
    require(not out.exists() and not rows_file.exists(), "existing analysis")
    table, scores = read()
    base = table.filter("selected")
    signals, points, limits = group_scores(table, scores)
    masks = ion_direction_read.strata(base, MolStore(mol_cache()))
    release_random()
    reference = json.loads(checked(issue.audit.V34 / "receipt.json", issue.audit.PROJECTION).read_bytes())
    for key, mask in masks.items():
        expected = reference["baseline"][key]
        for i, metric in enumerate(KEYS[:4]):
            require(float(points["anchor"][mask, i].mean()) == expected[metric], "original decision drift")
    near = masks["near"]
    tims = (base["domain"] == "timstof").to_numpy()
    masks.update(
        near_timstof=near & tims,
        near_multi=near & (limits["same_n"] > 1),
        near_distinct=near & limits["distinct_mean"],
        near_clean=near & ~limits["guard_target"],
        all_clean=~limits["guard_target"],
    )
    results = evaluate(points, limits, base["component"].to_numpy(), masks)
    np.savez_compressed(rows_file, pair=base["pair"].to_numpy(), **signals, same_n=limits["same_n"])
    doc = {
        "scores": LOCK,
        "margins": receipt.file_digest(rows_file),
        "code": [receipt.file_digest(Path(c)) for c in (__file__, judge.__file__)],
        "results": results,
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(out, doc)
    print(receipt.file_digest(out), doc["margins"], doc["usage"], doc["process"])
    for name, r in results.items():
        print(
            name,
            r["n"],
            {k: round(a["single"], 5) for k, a in r["means"].items()},
            r["vs_anchor"].get("single_ci975"),
            r["vs_uniform"].get("single_ci975"),
            r["oracle"],
        )


if __name__ == "__main__":
    main()
