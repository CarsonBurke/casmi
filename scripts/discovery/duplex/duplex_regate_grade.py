"""Paired post-lock evaluation on the two exposed panels."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import duplex_regate_prices as issue
from scripts.discovery import writer_balanced as io
from scripts.discovery import writer_balanced_grade as previous
from scripts.discovery import writer_balanced_inputs as inputs
from scripts.discovery.refit_model_data import digest, require, sha

judge = previous.judge
MASKS = (
    "all",
    "v13_C1C2",
    "v13_C1",
    "v13_C2",
    "v13_C2_np",
    "c3",
    "enveda",
    "np",
    "outside",
    "np_clear",
    "e180_clear",
    "tims",
    "train_and_v13_clear",
    "unindexed",
    "unindexed_known",
    "unindexed_unknown",
    "unindexed_clear",
    "natural_enveda",
    "enveda-180",
    "no_formula",
    "multi",
    "single",
)


def benchmark(role, db):
    ref = io.ROOT.parent / "discovery_regate_innovation_20261212" / role / "report.json"
    for field, expected in previous.rank.KEY_TABLES.items():
        checked(previous.rank.catalogue.ISO / f"{field}.npy", expected)
    baseline = json.loads(checked(ref, previous.BASELINE[role]).read_bytes())
    y, _ = judge.prev.openings(role, db)
    family, keys, known, _, sk = previous.labels.receivers(role)
    require(
        sha(family) == baseline["family"]
        and sha(keys) == baseline["truth"]
        and baseline["scope_owners"] == sha(db.owners)
        and baseline["issue"] == io.CONTROL
        and np.array_equal(family, y["family"])
        and np.array_equal(known, y["known"]),
        "changed benchmark",
    )
    masks = {k: v for k, v in judge.prev.judge.split(y, "mask_").items() if k in MASKS}
    return baseline, dict(family=family, known=known, **{"mask_" + k: v for k, v in masks.items()}), sk, keys


def grade(role, pin):
    fresh, _ = issue.catalogue(role, pin)
    old, _ = inputs.catalogue(role)
    require(np.array_equal(old.owners, fresh.owners), "owners differ")
    baseline, y, sk, keys = benchmark(role, fresh)
    matches = []
    audit = []
    for m in (old, fresh):
        hit, check = previous.identify(m.sid, m.sid >= 0, m.shared, sk, keys, previous.rank.witnesses)
        require((hit.sum(1) <= 1).all(), "duplicate truth")
        matches.append(hit)
        audit.append(check)
    a, b = [z.any(1) for z in matches]
    y.update(mask_added=b & ~a, mask_dropped=a & ~b, mask_both=a & b, mask_neither=~(a | b))

    def rows():
        for name in issue.OLD + issue.FRESH:
            v = {"db": old.prices, "fresh": fresh.prices}.get(name)
            if v is None:
                v = getattr(fresh, name)
            k = int(name in issue.FRESH)
            scores = np.full((len(v), 256), -np.inf)
            scores[:, 128 * k : 128 * (k + 1)] = np.where((old, fresh)[k].sid >= 0, v, -np.inf)
            yield name, scores

    summary, arrays = judge.summarize(
        role, y, np.column_stack((old.groups, fresh.groups)), np.column_stack(matches), rows(), issue.PAIRS
    )
    require(
        abs(summary["points"]["db"] - baseline["prices"]["balanced.D.scalar"]) < 1e-12,
        "changed balanced score",
    )
    print(role, summary["points"], summary["confidence"]["fresh - db"], audit, flush=True)
    return dict(
        role=role,
        pin=pin,
        baseline=previous.BASELINE[role],
        program=digest(__file__),
        judge=digest(judge.__file__),
        owners=sha(fresh.owners),
        family=sha(y["family"]),
        truth=sha(keys),
        draws=8192,
        summary=summary,
        audit=audit,
        payload=io.save(issue.ROOT / role / "grades.npz", **arrays),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=io.ROLES)
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        io.publish(issue.ROOT / args.role / "grade.json", scope, **grade(args.role, args.pin))
