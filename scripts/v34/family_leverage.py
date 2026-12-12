"""Delete merged families from fixed strict pool vs Direct development contrasts."""

import json

import numpy as np

from casmi.eval.replay import require
from casmi.metric import grouped_rr
from casmi.usage import Scope, process
from casmi.v34.receipt import authenticated
from scripts.v34 import slate_judge as judge
from scripts.v34 import slate_judge_reference
from scripts.v34 import slate_judge_tapes as tapes

HISTORICAL = "d94f68c657d81078b0168eefdf3bb526d2515f45c7c9670749f1b2552bcaec4b"


def concentration(group, mass):
    total = np.bincount(group, weights=mass)
    if not total.any():
        return dict(active=0, effective=0, largest=None)
    shares = total / total.sum()
    return dict(
        active=int(np.count_nonzero(total)),
        effective=float(1 / (shares @ shares)),
        largest=float(shares.max()),
        mass=float(total.sum()),
    )


def deletions(group, masked, values):
    """One row per family, one column per paired contrast. Renormalize each class."""
    n = int(group.max()) + 1
    leave = np.zeros((n, values.shape[1]))
    for mask, share in ((~masked, 0.85), (masked, 0.15)):
        count = mask.sum() - np.bincount(group[mask], minlength=n)
        require(count.min() > 0, "deletion empties a class")
        sums = np.zeros_like(leave)
        np.add.at(sums, group[mask], values[mask])
        leave += share * (sums.sum(axis=0) - sums) / count[:, None]
    return leave


def summarize(c, contrasts):
    names = list(contrasts)
    values = np.column_stack(list(contrasts.values()))
    family, group = np.unique(c.family, return_inverse=True)
    masked = c.cells["c3"]
    full = c.weight @ values
    leave = deletions(group, masked, values)
    # Independent owner-level check, including families spanning both classes.
    for i, row in enumerate(leave):
        keep = group != i
        literal = 0.85 * values[keep & ~masked].mean(0) + 0.15 * values[keep & masked].mean(0)
        np.testing.assert_allclose(row, literal, rtol=0, atol=1e-13)
    se = leave.std(axis=0) * np.sqrt(len(family) - 1)
    result = {}
    for name, point, sample, err in zip(names, full, leave.T, se, strict=True):
        dominant = int(np.argmax(np.abs(sample - point)))
        result[name] = dict(
            delta=float(point),
            low=float(sample.min()),
            high=float(sample.max()),
            shift=float(sample[dominant] - point),
            family=str(family[dominant]),
            size=int((group == dominant).sum()),
            se=float(err),
        )
    result["weight"] = concentration(group, c.weight)
    for name in ("historical", "corrected"):
        change = c.weight * contrasts[name]
        result[name].update(
            gains=concentration(group, change.clip(min=0)),
            losses=concentration(group, (-change).clip(min=0)),
            movement=concentration(group, abs(change)),
        )
    return result


def run():
    meta, d = tapes.projection(tapes.PROJECTION)
    scores, pins = tapes.read_all(tapes.registered("domains"), meta["slots"], d)
    require(
        pins["combined"] == "597861abe5223f58967f58d470d3f3fafd8820d93ea56a26a74a44c1f70325ec"
        and pins["combined_domains"] == "9234b78e1d42e4797651f7579633342967b5d93439095293229d878d18696f44",
        "different pool receipts",
    )
    c = slate_judge_reference.reference()
    tapes.check_projection(c, meta, d)
    gates, cells, _ = judge.supports(c, d, tapes.ancestry(tapes.ANCESTRY))
    slots = judge.Slots.build(c.score, c.owner, c.key, gates["strict"])
    old, new = scores["combined/pool"], scores["combined_domains/pool"]
    tims = cells["instrument/timstof"][c.owner]
    np.testing.assert_array_equal(old[tims], new[tims])
    contrasts = {}
    for name, score in (("historical", old), ("corrected", new)):
        rr = np.nan_to_num(grouped_rr(c.start, c.truth, slots.apply(score)))
        change = rr - c.outcomes["direct"]
        contrasts[name] = change
        for key in ("old_any", "old_all"):
            contrasts[name + "/" + key] = change * cells[key]
            contrasts[name + "/excluded_" + key] = change * ~cells[key]
    contrasts["correction"] = contrasts["corrected"] - contrasts["historical"]
    prior = json.loads(authenticated(judge.ROOT / "combined.json", HISTORICAL))
    expected = prior["summary"]["strict/all/combined/pool"]["vs_control"]["net"]
    np.testing.assert_allclose(c.weight @ contrasts["historical"], expected, rtol=0, atol=1e-13)
    return dict(
        old_any=int(cells["old_any"].sum()),
        old_all=int(cells["old_all"].sum()),
        direct=float(c.weight @ c.outcomes["direct"]),
        results=summarize(c, contrasts),
    )


if __name__ == "__main__":
    with Scope() as scope:
        report = run()
    print(json.dumps(report, allow_nan=False))
    print(process(), scope.report())
