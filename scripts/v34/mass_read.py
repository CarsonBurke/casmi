"""Fixed source-mass contrasts on the signed Direct development slate."""

import json
from pathlib import Path

import numpy as np

from scripts.v34.catalogue_mass import peak_mass

OUTPUT = Path("data/tmp/v34_mass_read_20261211/report.json")
MODEL = "bd417cfa501dfcd3353aa358e6fdf2b4a97ac1e38e8683bf0f8049f54acadd35"


def alternatives(start, owner, source, scores, width):
    """Subtract log count or log effective count within owner and source."""
    group = width * owner + source
    count = np.bincount(group)
    if width == 2:
        _, peak = peak_mass(start, source, scores)
    else:
        best = np.full(len(count), -np.inf)
        np.maximum.at(best, group, scores)
        effective = np.bincount(group, weights=np.exp(scores - best[group]))
        peak = scores - np.log(effective[group])
    return scores - np.log(count[group]), peak


def odds(owner, generated, scores):
    group = 2 * owner + generated
    mass = np.full(2 * (owner[-1] + 1), -np.inf)
    np.logaddexp.at(mass, group, scores)
    both = mass.reshape(-1, 2)
    return np.diff(both[np.isfinite(both).all(axis=1)], axis=1).ravel()


def issue(prior, by_origin):
    start, owner, generated = (prior[k] for k in ("start", "owner", "generated"))
    direct = prior["direct"]
    predictions = {"origin": by_origin}
    for name, source, base, width in [
        ("direct", generated, direct, 2),
        ("origin", generated, by_origin, 2),
        ("proposer", prior["channel"], direct, 3),
    ]:
        predictions[name + "_count"], predictions[name + "_peak"] = alternatives(
            start, owner, source, base, width
        )
    control = odds(owner, generated, direct)
    shifts = {}
    for name, x in predictions.items():
        change = odds(owner, generated, x) - control
        shifts[name] = dict(
            mixed=len(change),
            median_abs=float(np.median(np.abs(change))),
            signed_quantiles=np.quantile(change, [0, 0.05, 0.5, 0.95, 1]).tolist(),
        )
    return predictions, shifts


def run():
    from casmi.eval.replay import require
    from scripts.v34 import slate_judge as judge
    from scripts.v34 import slate_judge_reference, slate_response
    from scripts.v34 import slate_judge_tapes as tapes

    prior, physical, valid, slots = slate_response.inputs(tapes.ROOT / "model_domains", MODEL)
    require(valid.all() and valid.size == 34615, "incomplete model")
    origin = slate_response.combine(prior, physical, valid)["by_origin"]
    predictions, shifts = issue(prior, origin)

    meta, d = tapes.projection(tapes.PROJECTION)
    c = slate_judge_reference.reference()
    require(slots == c.slots, "slot order changed")
    checked = tapes.check_projection(c, meta, d)
    for field in ("direct", "channel", "generated", "owner", "start"):
        np.testing.assert_array_equal(prior[field], checked[field])
    gates, cells, coverage = judge.supports(c, d, tapes.ancestry(tapes.ANCESTRY))
    direct = c.outcomes["direct"]
    scores, reports, pairs = {"direct": direct}, {}, []
    _, reports["direct"] = judge.account(c, c.score, "direct", direct)

    def leaders(x):
        return np.maximum.reduceat(np.where(c.generated, x, -np.inf), c.start) > np.maximum.reduceat(
            np.where(~c.generated, x, -np.inf), c.start
        )

    old = leaders(c.score)
    for scope in ("strict", "technical"):
        bucket = judge.Slots.build(c.score, c.owner, c.key, gates[scope])
        prefix = scope + "/"
        for name, x in predictions.items():
            key = prefix + name
            placed = bucket.apply(x)
            scores[key], report = judge.account(c, placed, "direct", direct)
            new = leaders(placed)
            report.update(to_generated=int((new & ~old).sum()), from_generated=int((~new & old).sum()))
            reports[key] = report
            pairs.append((key, "direct"))
        for name in ("direct", "origin", "proposer"):
            pairs.append((prefix + name + "_peak", prefix + name + "_count"))
        for base in ("origin", "direct_peak"):
            pairs.append((prefix + "origin_peak", prefix + base))
    keep = (
        "v13_C1C2",
        "c3",
        "strict/complete",
        "instrument/timstof",
        "enveda-np-examples/c3",
        "enveda-180/c3",
        "enveda-np-examples/v13_C1C2",
        "enveda-180/v13_C1C2",
    )
    paired = judge.intervals(c.family, {k: cells[k] for k in keep}, scores, pairs)
    return dict(
        model=MODEL,
        prior=tapes.PRIOR,
        projection=tapes.PROJECTION,
        ancestry=tapes.ANCESTRY,
        slots=slots,
        coverage=coverage,
        shifts=shifts,
        reports=reports,
        paired=paired,
    )


if __name__ == "__main__":
    from casmi.usage import Scope, process

    with Scope() as scope:
        result = run()
        result.update(usage=process(), scope=scope.report())
        payload = json.dumps(result, allow_nan=False, indent=2)
        OUTPUT.parent.mkdir(exist_ok=True)
        with OUTPUT.open("x") as f:
            f.write(payload + "\n")
