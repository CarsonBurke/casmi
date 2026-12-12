"""Development-only covariate balance for the Arm A rival diagnostic.

Run python -m scripts.v33.rival_balance under cpujob. The CLI never scores a
model. For in-memory scores pass audit(scores=ScoreTape(...)) using the original
dev shard order and metric-key sequences. No fitted corrections or gate changes.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi.usage import process

# Packed fields, including several suppressed from the physical branch.
PROBES = (
    "catalogue",
    "coconut",
    "lotus",
    "curated",
    "literature",
    "log_literature",
    "log_synonyms",
    "np_likeness",
    "seed_similarity",
    "log_p_ppm",
    "log_p_iso",
    "retrieval",
    "slot_fraction",
    "prior_negative",
    "negative_count",
)
LEVELS = ("raw", "source", "route", "prior_support", "reuse", "exact_prior")
ROLES = ("forward", "joint", "catalogue", "generated", "vs_never_used")
BRACKETED = ("matched", "matched_forward", "matched_joint")
ROUTES = ("ADM", "BRICS", "move_regio", "beam2step", "guided", "isorefine")


@dataclass(frozen=True)
class ScoreTape:
    """Physical scores in the same order as the explicitly supplied binding."""

    owner_ids: Sequence[str]
    metric_keys: Sequence[Sequence[str]]
    cleared_ll_phys: np.ndarray
    cand_valid: np.ndarray

    def validate(self, bags, metas):
        rows = np.asarray(self.cleared_ll_phys)
        sizes = np.array([len(b.cand_mc_rows) for b in bags])
        expected = np.arange(sizes.max()) < sizes[:, None]
        if (
            list(self.owner_ids) != [str(b.owner_id) for b in bags]
            or list(map(tuple, self.metric_keys)) != [tuple(m["metric_keys"]) for m in metas]
            or rows.shape != expected.shape
            or np.asarray(self.cand_valid).dtype != np.bool_
            or not np.array_equal(self.cand_valid, expected)
            or not np.issubdtype(rows.dtype, np.floating)
            or not np.isfinite(rows[expected]).all()
        ):
            raise ValueError("Score tape has different owners, slots, validity or scores")
        return rows


def contrast_weights(seen: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """Signed overlap weights, +1 and −1 total per bag when there is support.

    Within stratum s the seen slots get +n0_s / (n1_s+n0_s) each and the
    unseen slots −n1_s / (n1_s+n0_s) each, before a common normalizer.
    """
    if seen.dtype != np.bool_ or seen.ndim != 1 or len(strata) != len(seen):
        raise ValueError("Expected aligned binary membership and stratum rows")
    _, key = np.unique(strata, axis=0, return_inverse=True)
    key = key.reshape(-1)
    n1 = np.bincount(key, weights=seen)
    n0 = np.bincount(key, weights=~seen)
    total = n1 + n0
    coeff = np.where(seen, n0[key], -n1[key]) / total[key]
    norm = coeff[seen].sum()
    return coeff / norm if norm else np.zeros(len(seen))


def _mean_difference(seen, unseen):
    if seen.any() and unseen.any():
        return seen / seen.sum() - unseen / unseen.sum()
    return np.zeros(len(seen))


def _bracket(seen, controls, strata, retrieval):
    """Match each eligible positive using adjacent controls in the same stratum.

    Do not extrapolate or use a positive of another fit role as a control.
    Tied controls share weight equally. Their order in the bag is irrelevant.
    """
    coeff = np.zeros(len(seen))
    for i in np.flatnonzero(seen):
        eligible = controls & (strata == strata[i]).all(axis=1)
        lower = retrieval[eligible & (retrieval <= retrieval[i])]
        upper = retrieval[eligible & (retrieval >= retrieval[i])]
        if not (lower.size and upper.size):
            continue
        lo = lower.max()
        hi = upper.min()
        coeff[i] = 1
        p = 0.0 if hi == lo else (retrieval[i] - lo) / (hi - lo)
        for value, weight in ((lo, 1.0 - p), (hi, p)):
            x = eligible & (retrieval == value)
            coeff[x] -= weight / x.sum()
    n = coeff[seen].sum()
    return coeff / n if n else coeff


def _bootstrap(groups, numer, denom, draws=2048):
    """Paired formula bootstrap of mean contrasts, matching the query denominator each time."""
    _, ids = np.unique(groups, return_inverse=True)
    count = int(ids.max()) + 1
    sums = np.zeros((count, numer.shape[1]))
    n = np.zeros(count)
    np.add.at(sums, ids, numer)
    np.add.at(n, ids, denom)
    supported = int(np.count_nonzero(n))
    if supported < 2:
        return supported, None
    rng = np.random.default_rng(35964)
    values = np.empty((draws, sums.shape[1]))
    for i in range(0, draws, 128):
        target = values[i : i + 128]
        sample = rng.integers(count, size=(len(target), count))
        sample += count * np.arange(len(target))[:, None]
        w = np.bincount(sample.ravel(), minlength=sample.size).reshape(sample.shape).astype(float)
        size = w @ n
        if not size.all():
            return supported, None
        target[:] = (w @ sums) / size[:, None]
    return supported, np.quantile(values, [0.025, 0.975], axis=0)


def _design(b, m, idx, neg, score):
    ctx = np.asarray(b.ctx_feat)[idx]
    phys = np.asarray(b.cand_phys_extra)[idx]
    if ctx.shape[1] != 24 or phys.shape[1] != 12 or not (np.isfinite(ctx).all() and np.isfinite(phys).all()):
        raise ValueError("Missing or malformed rival covariates")
    gen = ctx[:, 0].astype(bool)
    if not np.array_equal(gen, np.asarray(m["is_c3"])[idx]) or not np.array_equal(gen, ctx[:, 0]):
        raise ValueError("Mismatched generated flags")
    # Keep all stored routes, including overlapping proposals on a single key.
    flags = m["c3_routes"]
    if flags.keys() - set(ROUTES):
        raise ValueError("Unexpected proposal route")
    routes = [np.asarray(flags[k])[idx] for k in ROUTES if k in flags]
    support = np.column_stack((ctx[:, [2, 3, 4, 6]], ctx[:, 5] > 0, ctx[:, 7] > 0))
    levels = [gen, *routes]
    widths = [1, len(levels)]
    support_end = widths[-1] + support.shape[1]
    strata = np.column_stack((np.column_stack(levels), support, neg > 0, ctx[:, 1:12], ctx[:, 22]))
    widths.extend((support_end, support_end + 1, strata.shape[1]))
    x = np.column_stack(
        (
            ~gen,
            ctx[:, 2],
            ctx[:, 3],
            ctx[:, 5] > 0,
            ctx[:, 7] > 0,
            ctx[:, 7],
            ctx[:, 8],
            ctx[:, 1],
            ctx[:, 22],
            phys[:, 0],
            phys[:, 1],
            phys[:, 8],
            idx / (len(b.cand_mc_rows) - 1),
            neg > 0,
            neg,
            *routes,
        )
    )
    names = (*PROBES, *(k for k in ROUTES if k in flags))
    if score is not None:
        names += ("cleared_ll_phys",)
        x = np.column_stack((x, score[idx]))
    return names, x, gen, strata, widths


def _summary(names, counts, formulas, changes, raw):
    eligible = counts[:, 0] > 0
    n = int(eligible.sum())
    if not n:
        return {"owners": 0, "formulas": 0, "results": None}
    values = np.column_stack((changes, changes - raw * eligible[:, None]))
    n_groups, ci = _bootstrap(formulas, values, eligible)
    # Restriction = the original two-population statistic in the remaining bags.
    restricted = raw[eligible].mean(0)
    mean = changes.sum(0) / n
    return {
        "owners": n,
        "formulas": n_groups,
        "seen": int(counts[:, 0].sum()),
        "unseen": int(counts[:, 1].sum()),
        "results": {
            k: {
                "gap": float(mean[i]),
                "ci95": ci[:, i].tolist() if ci is not None else None,
                "raw_on_overlap": float(restricted[i]),
                "change_ci95": ci[:, len(names) + i].tolist() if ci is not None else None,
            }
            for i, k in enumerate(names)
        },
    }


def _occurrences(counter):
    n = np.asarray(list(counter.values()), dtype=float)
    return dict(
        distinct=len(n),
        repeats=int(n[n > 1].sum()),
        max_occurrences=int(n.max(initial=0)),
        effective_keys=float(n.sum() ** 2 / (n @ n)) if len(n) else None,
    )


def analyze(bags, metas, forward, joint, negatives: Mapping[str, int], scores: ScoreTape | None = None):
    """All score information enters after slot selection and is excluded from matching."""
    if not bags or len({b.owner_id for b in bags}) != len(bags):
        raise ValueError("Missing or duplicated development owners")
    if forward & joint:
        raise ValueError("Ambiguous fit role for a positive")
    score = scores.validate(bags, metas) if scores is not None else None
    forms, rows, counts = [], [], []
    rival_keys = (Counter(), Counter())
    total = 0
    fields = None
    for i, (b, m) in enumerate(zip(bags, metas, strict=True)):
        t = b.target
        size = len(b.cand_mc_rows)
        if not (
            0 <= t < size
            and b.bag_formula
            and str(b.owner_id) == str(m["owner_id"])
            and b.cand_ik14 is not None
            and len(b.cand_ik14) == len(m["metric_keys"]) == size
            and np.array_equal(np.flatnonzero(m["is_true"]), [t])
            and len(b.formula_ids) == size
        ):
            raise ValueError("Unbound rival metadata or target")
        same = np.asarray(b.formula_ids) == b.formula_ids[t]
        same[t] = False
        idx = np.flatnonzero(same)
        total += len(idx)
        keys = [b.cand_ik14[j].strip().upper()[:14] for j in idx]
        fwd = np.fromiter((k in forward for k in keys), bool)
        fit = np.fromiter((k in joint for k in keys), bool)
        seen = fwd | fit
        if not seen.any() or seen.all():
            continue
        neg = np.array([negatives.get(k, 0) for k in keys])
        names, x, gen, strata, widths = _design(b, m, idx, neg, None if score is None else score[i])
        if fields is None:
            fields = names
            pooled = np.zeros((2, x.shape[1]))
        elif fields != names:
            raise ValueError("Route coverage changed between bags")
        for j, k in enumerate(keys):
            rival_keys[int(seen[j])][k] += 1
        pooled[0] += x[~seen].sum(0)
        pooled[1] += x[seen].sum(0)
        # Common raw coefficient, then nested exact controls, then role restrictions.
        weights = [_mean_difference(seen, ~seen)]
        weights.extend(contrast_weights(seen, strata[:, :w]) for w in widths)
        weights.extend(
            (
                _mean_difference(fwd, ~seen),
                _mean_difference(fit, ~seen),
                _mean_difference(seen & ~gen, ~seen & ~gen),
                _mean_difference(seen & gen, ~seen & gen),
                _mean_difference(seen, ~seen & (neg == 0)),
            )
        )
        retrieval = x[:, names.index("retrieval")]
        weights.extend(_bracket(group, ~seen, strata, retrieval) for group in (seen, fwd, fit))
        a = np.stack(weights)
        rows.append(a @ x)
        counts.append(np.column_stack(((a > 0).sum(1), (a < 0).sum(1))))
        forms.append(str(b.bag_formula))
    if fields is None:
        raise ValueError("No overlapping rival groups")
    changes = np.stack(rows)
    n = np.stack(counts)
    slot_sizes = n[:, 0].sum(0)
    means = pooled / slot_sizes[::-1, None]
    return {
        "development": len(bags),
        "same_formula_slots": total,
        "keys": dict(unseen=_occurrences(rival_keys[0]), seen=_occurrences(rival_keys[1])),
        "pooled_means": {
            k: dict(unseen=float(a), seen=float(b)) for k, (a, b) in zip(fields, means.T, strict=True)
        },
        "comparisons": {
            label: _summary(fields, n[:, j], forms, changes[:, j], changes[:, 0])
            for j, label in enumerate((*LEVELS, *ROLES, *BRACKETED))
        },
    }


def audit(scores: ScoreTape | None = None):
    from scripts.v33.eval_joint_v33_panel import load_bags_and_meta
    from scripts.v33.verify_blind_split import ARM_A_SHA256, TRAIN, TRUTHS, _check_hash, _check_shards

    root = Path("data/tmp/v33_blind_20261211")
    manifest = root / "manifest.json"
    _check_hash(manifest, ARM_A_SHA256)
    split = json.loads(manifest.read_bytes())
    inputs = split["inputs_sha256"]
    _check_hash(TRUTHS, inputs[str(TRUTHS)])
    forward = {s.strip().upper()[:14] for s in TRUTHS.read_text().splitlines() if s.strip()}
    training = sorted(TRAIN.glob("*.pt"))
    _check_shards(training, {Path(k).name: v for k, v in inputs.items() if Path(k).parent == TRAIN}, "fit")
    dev = sorted((root / "dev").glob("*.pt"))
    _check_shards(dev, split["dev_sha256"], "development")
    joint = set()
    negatives = Counter()
    for path in training:
        bags, _ = load_bags_and_meta([path])
        for b in bags:
            if b.fold_id != 1 or not 0 <= b.target < len(b.cand_ik14):
                raise ValueError("Invalid registered training owner")
            joint.add(b.cand_ik14[b.target].strip().upper()[:14])
            negatives.update(k.strip().upper()[:14] for i, k in enumerate(b.cand_ik14) if i != b.target)
    if (len(forward), len(joint)) != (121058, 5355):
        raise ValueError("Changed positive population")
    bags, metas = load_bags_and_meta(dev)
    if len(bags) != 2951 or any(b.fold_id != 0 or split["roles"][str(b.owner_id)] != "dev" for b in bags):
        raise ValueError("Wrong development roster")
    result = analyze(bags, metas, forward, joint, negatives, scores)
    raw = result["comparisons"]["raw"]
    if (result["same_formula_slots"], raw["owners"], raw["seen"], raw["unseen"]) != (
        351471,
        1739,
        3600,
        206049,
    ):
        raise ValueError("Disagrees with the registered rival roster")
    return dict(result, split_sha256=ARM_A_SHA256, allow_promotion=False, usage=process())


if __name__ == "__main__":
    print(json.dumps(audit(), allow_nan=False))
