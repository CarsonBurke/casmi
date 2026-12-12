"""Price accounting and paired spectral controls on the already exposed writer grades."""

from __future__ import annotations

import json

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_exchange_release as issue
from scripts.discovery import analog_memory_retention as baseline
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_completion_raw_k2_hurdle as earlier
from scripts.discovery import rel_completion_raw_shift_grade as later
from scripts.discovery.refit_model_data import require

GRADE = "69575d266f7ded5c9df03d9f6d250b53935a39e3b3bf403cbae7347f9b3908ff"
ORDER = "9125f4bb7e217918ad26e2e773569a9d32dbb20c9961cac0b24b012e9c5aa01e"
NAMES = ("source", "formula", "size", "concentration")
FIELDS = tuple(k for k in issue.NAMES if k != "rare")


def factors(z, formula, positions):
    """Return the four factors of the selected candidate within its own source."""
    rows = np.arange(len(z))
    active = np.isfinite(z) & (formula == formula[rows, positions, None])
    current = z[rows, positions]
    require(np.isfinite(current).all(), "inactive pricing branch")
    s = logsumexp(z, axis=1)
    f = logsumexp(np.where(active, z, -np.inf), axis=1)
    size = np.log(active.sum(1))
    return np.column_stack((s, f - s, -size, current - f + size))


def compare_family(family, positive, negative, gain, *, draws=4096):
    """Writer margin at a correct writer first minus that at a correct catalogue first."""
    keep = positive | negative
    if not positive.any() or not negative.any() or len(np.unique(family[keep])) < 2:
        return {}
    require(not (positive & negative).any(), "truth in competing sources")
    delta = gain[positive].mean(0) + gain[negative].mean(0)
    out = dict(
        n_writer=int(positive.sum()),
        n_listed=int(negative.sum()),
        families_writer=len(np.unique(family[positive])),
        families_listed=len(np.unique(family[negative])),
        mean=dict(zip(FIELDS, delta.tolist(), strict=True)),
    )
    if min(out["families_writer"], out["families_listed"]) < 2:
        return out
    _, group = np.unique(family[keep], return_inverse=True)
    n = group.max() + 1
    pair = []
    for which in (positive[keep], negative[keep]):
        weights = np.bincount(group[which], minlength=n)
        sums = np.zeros((n, gain.shape[1]))
        np.add.at(sums, group[which], gain[keep][which])
        pair.append((weights, sums))
    rng = np.random.default_rng(38015)
    remaining = draws
    sample = []
    while remaining:
        batch = min(64, remaining)
        take = rng.integers(n, size=(batch, n)) + np.arange(batch)[:, None] * n
        counts = np.bincount(take.ravel(), minlength=n * batch).reshape(batch, n).astype(float)
        eligible = np.logical_and.reduce([counts @ w > 0 for w, _ in pair])
        counts = counts[eligible]
        sample.append(sum(counts @ v / (counts @ w)[:, None] for w, v in pair))
        remaining -= len(counts)
    replicate = np.concatenate(sample)
    scale = replicate.std(axis=0, ddof=1)
    standardized = np.zeros_like(replicate)
    np.divide(np.abs(replicate - delta), scale, out=standardized, where=scale > 1e-12)
    radius = scale * np.quantile(standardized.max(1), 0.95)
    out["joint"] = dict(zip(FIELDS, np.column_stack((delta - radius, delta + radius)).tolist(), strict=True))
    return out


def summarize(mask, before, after, gains):
    if not mask.any():
        return dict(n=0)
    a = before[mask]
    b = after[mask]
    summary = dict(
        n=len(a),
        positive=int((b.sum(1) > 0).sum()),
        formula_abs=float(np.abs(a[:, 1]).mean()),
        prior_gap=float(a.sum(1).mean()),
        physical=float((b - a).sum(1).mean()),
        final_gap=float(b.sum(1).mean()),
    )
    for name, values in dict(prior=a, posterior=b, effect=b - a).items():
        summary[name] = dict(zip(NAMES, values.mean(0).tolist(), strict=True))
        summary[name + "_median"] = dict(zip(NAMES, np.median(values, axis=0).tolist(), strict=True))
    margin = gains[mask]
    summary["physical_witness"] = dict(zip(FIELDS, margin.mean(0).tolist(), strict=True))
    return summary


def decomposition(x, marks, correct, expected, cohorts):
    price, group = x["logits"], x["group"]
    prior = price - x["effect"]
    live = np.isfinite(price)
    truth = np.column_stack((np.arange(128) == marks["target"][:, None], correct)) & live
    credit, _ = earlier.grade.decompose(price, truth, group, marks["known"])
    require(np.array_equal(credit, expected) and np.all(truth.sum(1) <= 1), "incorrect original score")
    a = truth.argmax(1)
    i = np.arange(len(price))
    same = group == group[i, a, None]
    own = (np.arange(256)[None, :] >= 128) == (a[:, None] >= 128)
    opposite = same & ~own & live
    eligible = truth.any(1) & opposite.any(1)
    b = np.where(opposite, price, -np.inf).argmax(1)
    above, tie = metric.place(price, price[i, a, None])
    first = eligible & ~np.any((above | tie) & own & ~truth, axis=1)
    lost = first & np.any((above | tie) & opposite, axis=1)
    before = np.zeros((len(price), len(NAMES)))
    after = np.zeros_like(before)
    for z, out in ((prior, before), (price, after)):
        for slot, sign in ((a, 1), (b, -1)):
            for source in (0, 1):
                keep = eligible & (slot // 128 == source)
                if keep.any():
                    sub = (keep, slice(128 * source, 128 * (source + 1)))
                    out[keep] += sign * factors(z[sub], group[sub], slot[keep] % 128)
        q = i[eligible]
        require(
            np.allclose(out[eligible].sum(1), z[q, a[q]] - z[q, b[q]], rtol=1e-6, atol=1e-6),
            "price not conserved",
        )
    values = x["features"]
    gains = (values[i, a].astype(float) - values[i, b])[:, [issue.NAMES.index(k) for k in FIELDS]]
    listed = first & cohorts["clear_indexed"] & (a < 128)
    result = {}
    for name, cohort in cohorts.items():
        branch = cohort & ((a < 128) if name == "clear_indexed" else (a >= 128))
        out = dict(reached=int((truth.any(1) & branch).sum()), total=int(cohort.sum()))
        for key, active in dict(retained=eligible, first=first, suppressed=lost).items():
            out[key] = summarize(branch & active, before, after, gains)
        if name != "clear_indexed":
            out["vs_listed"] = compare_family(marks["family"], branch & first, listed, gains)
        result[name] = out
        print(
            name,
            out["reached"],
            out["first"]["n"],
            out["suppressed"]["n"],
            out["suppressed"].get("prior"),
            flush=True,
        )
    return result


def run(scope):
    old, _ = earlier.openings()
    doc = json.loads(checked(later.ROOT / "grade.json", GRADE).read_bytes())
    require(
        doc["pin"] == ORDER and doc["grade"] == data.digest(later.__file__) and not doc["allow_promotion"],
        "unstable H grade",
    )
    summaries = {}
    with np.load(checked(later.ROOT / "grade.npz", doc["sha"]), allow_pickle=False) as grades:
        for role in issue.PINS:
            marks = {k.removeprefix(role + "_"): v for k, v in old.items() if k.startswith(role + "_")}
            x = issue.load(role)
            y = baseline.load(role, baseline_pin(role))
            require(
                np.array_equal(x["owners"], grades[role + "_owners"])
                and np.array_equal(x["owners"], y["owners"])
                and np.array_equal(x["logits"][:, :128], y["logits"][:, :128]),
                "different owner or catalogue",
            )
            y["features"] = np.concatenate((x["features"][:, :128], x["completion"]), axis=1)
            names = (
                ("c3", "np", "enveda", "clear_indexed")
                if role == "history"
                else ("unindexed", "clear_indexed")
            )
            groups = {k: marks["cell_" + k] for k in names}
            slot = 1 + later.order.ARMS.index("contact")
            summaries[role] = dict(
                completion=decomposition(y, marks, marks["correct"], marks["results"][:, 3], groups),
                exchange=decomposition(
                    x, marks, grades[role + "_correct"], grades[role + "_results"][:, slot], groups
                ),
            )
            del x, y
    payload = dict(
        completion=earlier.PIN,
        exchange=GRADE,
        pins=issue.PINS,
        code=data.digest(__file__),
        output=summaries,
        promotion=False,
        process=usage.process(),
        scope=scope.report(),
    )
    path = baseline.ROOT / "hurdle.json"
    with path.open("x") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")
    print(data.digest(path))


def baseline_pin(role):
    from scripts.discovery.analog_memory_exchange import PREVIOUS

    return PREVIOUS[role]


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(scope)
    print(usage.process(), scope.report())
