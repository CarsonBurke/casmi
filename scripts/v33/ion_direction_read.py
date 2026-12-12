"""Condition on exclusive detections only in the local judge. Rank using all query ions."""

from __future__ import annotations

import numpy as np

from casmi.eval.replay import require
from scripts.discovery.frontier_ions import compare, profile, stored_graph, teacher_roots
from scripts.v33.ion_teacher import assignment


def strata(pairs, store):
    near = pairs["similarity"].to_numpy() >= 0.5
    moved = np.zeros(len(pairs), bool)
    equal = np.zeros(len(pairs), bool)
    col = store._mapped
    for i in np.flatnonzero(near):
        a, b = int(pairs["row_x"][int(i)]), int(pairs["row_y"][int(i)])
        ra, ca = teacher_roots(stored_graph(col, a))
        rb, cb = teacher_roots(stored_graph(col, b))
        require(not ca and not cb, "clipped identity")
        if ra & rb:
            moved[i] = True
            equal[i] = bool(compare(profile(col, a), profile(col, b))["set1"])
    require((near.sum(), moved.sum(), equal.sum()) == (261, 126, 94), "changed one-end split")
    return {
        "all": np.ones(len(near), bool),
        "near": near,
        "one_end": moved,
        "equal_one_cut": equal,
        "other_near": near & ~moved,
    }


def scores(logits, lengths, weights):
    """One-scan log odds. No labels or second measured spectrum enter the decision."""
    if (lengths <= 0).any() or lengths.sum() != len(logits):
        raise ValueError("Expected nonempty study queries")
    start = np.r_[0, np.cumsum(lengths[:-1])]
    return np.add.reduceat(logits * weights, start)


def measure(conditional, margins, lengths, label, weight):
    query = np.repeat(np.arange(len(lengths)), lengths)
    exclusive = label < 2
    signed = conditional * np.where(label == 0, 1.0, -1.0)

    def paired(x):
        return (
            np.bincount(query, weights=weight * exclusive * x, minlength=len(lengths)).reshape(-1, 2).sum(1)
        )

    result = assignment(margins)
    result["strict"] = result["single"]
    result["single"] = result["single"] + 0.5 * result["ties"]
    result["mass"] = paired(1.0)
    result["nll"] = paired(np.logaddexp(0.0, -signed))
    result["direction"] = paired((signed > 0) + 0.5 * (signed == 0))
    result["signed_margin"] = (margins[::2] - margins[1::2]) / 2
    return result


def group_result(rows, components, mask):
    """Paired ratios of sums in a component bootstrap. Include both query orientations."""
    _, blocks = np.unique(components[mask], return_inverse=True)
    n = len(blocks)
    n_groups = int(blocks.max()) + 1
    key_order = ("single", "both", "exchange", "nll", "direction", "signed_margin")
    labels = list(rows)
    metrics = [np.ones(n), rows["teacher"]["mass"][mask]]
    for data in rows.values():
        metrics.extend(data[k][mask] for k in key_order)
    sums = np.stack([np.bincount(blocks, v) for v in metrics], axis=1)
    rng = np.random.default_rng(412)
    support = np.empty((2049, n_groups), np.float64)
    support[0] = 1
    for i in range(1, 2049, 128):
        sample = rng.integers(0, n_groups, size=(128, n_groups)) + np.arange(128)[:, None] * n_groups
        support[i : i + 128] = np.bincount(sample.ravel(), minlength=128 * n_groups).reshape(128, -1)
    totals = support @ sums
    raw = totals[:, 2:].reshape(len(totals), len(labels), -1)
    mean = raw / totals[:, None, [0, 0, 0, 1, 1, 0]]
    result = {"pairs": n, "components": n_groups, "exclusive_weight": float(totals[0, 1] / (2 * n))}
    for ix, name in enumerate(labels):
        values = dict(zip(key_order, mean[0, ix].tolist(), strict=True))
        values.update({k: float(rows[name][k][mask].mean()) for k in ("strict", "ties")})
        for base in ("counts", "teacher", "pool", "local", "paths"):
            if base == name or (name != "paths" and base != "teacher"):
                continue
            delta = mean[:, ix] - mean[:, labels.index(base)]
            lo, hi = np.quantile(delta[1:], [0.025, 0.975], axis=0)
            diffs = rows[name]["single"][mask] - rows[base]["single"][mask]
            values["minus_" + base] = {
                "net_correct_directions": float(2 * diffs.sum()),
                "pairs_better": int((diffs > 0).sum()),
                "pairs_worse": int((diffs < 0).sum()),
                **{
                    key: [float(d), float(a), float(b)]
                    for key, d, a, b in zip(key_order, delta[0], lo, hi, strict=True)
                },
            }
        result[name] = values
    return result
