"""Exposed answer diagnostic on the ranking and prefixes sealed by 39787/39817.

Outside the signed paid prefix the candidate comparison is a private-slot
diagnostic. It does not represent a re-emitted ranking.
"""

from __future__ import annotations

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from scripts.discovery import analog_memory_wide as source
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_convergence_grade as grade
from scripts.discovery import novel_physical_issue as acquire
from scripts.discovery.frontier_real import require

PIN = "dba73b151ec1396bc3cbc3bc24124d123162e03046bef80d8d1199e8f9ab7616"
GRADE = "d3813190965d949f41458f001cbdb432553e3abe213a8e855611d033ec50a04a"
ACQUIRED = "43b88cffdf0f34468576be5e36af7c751d91c49ab04fbc3dc3258d62738151ab"
PAIR = grade.ARMS.index("pair")
STRUCTURE = grade.ARMS.index("structure")
NAMES = ("support", "pair", "structure", "price", *source.NAMES)
CHOICE = ("pair", "cross_shift", "both_natural", "natural_cross_shift", "poisson", "geometric")


def build(rows, targets, values, slots, groups):
    ptr = rows["ptr"]
    n = len(ptr) - 1
    truth = np.zeros(len(rows["pair"]), bool)
    truth[targets["fresh"]] = True
    score = rows["scores"][PAIR]
    active = np.isfinite(score)
    addresses = slots[slots >= 0]
    group = np.full(len(truth), -1, np.int32)
    require(
        len(np.unique(addresses)) == len(addresses)
        and np.array_equal(np.searchsorted(ptr[1:], addresses, side="right"), np.nonzero(slots >= 0)[0])
        and (groups[slots >= 0] >= 0).all(),
        "changed acquisition support",
    )
    group[addresses] = groups[slots >= 0]
    decision = dict(
        top=np.full(n, -1, np.int64),
        right=np.full(n, -1, np.int64),
        rival=np.full(n, -1, np.int64),
        same=np.full(n, -1, np.int64),
        ntruth=np.zeros(n, np.int32),
        alternatives=np.zeros(n, np.int32),
    )
    # A different arm may reject a metric-equivalent sibling at a
    # different position. Recover the unchanged structure term from the
    # sealed pair price on the pair arm’s own admitted positions.
    structure = score - np.log(rows["power"] + rows["pair"])
    common = active & np.isfinite(rows["scores"][STRUCTURE])
    require(
        np.allclose(structure[common], rows["scores"][STRUCTURE, common], atol=1e-10, rtol=0),
        "different structure component",
    )
    data = np.column_stack((rows["support"], rows["pair"], structure, score, values))
    require(np.isfinite(data[active]).all(), "nonfinite support channel")
    tally = {key: np.zeros((n, len(NAMES))) for key in ("best", "rr", "same_rr", "margin", "gap", "winner")}
    for i in range(n):
        start, stop = ptr[i : i + 2]
        live = start + np.flatnonzero(active[start:stop])
        if not len(live):
            continue
        best = live[score[live].argmax()]
        decision["top"][i] = best
        others = live[live != best]
        if len(others):
            tally["winner"][i] = data[best] - data[others].max(axis=0)
        correct, wrong = live[truth[live]], live[~truth[live]]
        decision["ntruth"][i] = len(correct)
        decision["alternatives"][i] = len(wrong)
        if not len(correct):
            continue
        candidate = correct[score[correct].argmax()]
        decision["right"][i] = candidate
        if len(wrong):
            rival = wrong[score[wrong].argmax()]
            decision["rival"][i] = rival
            tally["margin"][i] = data[candidate] - data[rival]
            tally["gap"][i] = data[candidate] - data[wrong].max(axis=0)
        above, tied = metric.place(data[wrong], data[candidate])
        tally["rr"][i] = metric.expected_rr(above.sum(0), tied.sum(0))
        tally["best"][i] = ~(above | tied).any(0)
        same = wrong[(group[wrong] == group[candidate]) & (group[wrong] >= 0)]
        if len(same):
            decision["same"][i] = same[score[same].argmax()]
            above, tied = metric.place(data[same], data[candidate])
            tally["same_rr"][i] = metric.expected_rr(above.sum(0), tied.sum(0))
    require(
        np.allclose(tally["rr"][:, NAMES.index("price")], targets["writer"][:, PAIR, 0], atol=1e-10)
        and np.all(truth[targets["fresh"]]),
        "did not recover published writer output",
    )
    decision["acquired"] = group[decision["right"]] >= 0
    return data, decision, tally


def counts(x):
    if not len(x):
        return {}

    def column(k):
        return x[:, NAMES.index(k)]

    return dict(
        n=len(x),
        mean=dict(zip(NAMES, x.mean(axis=0).tolist(), strict=True)),
        median=dict(zip(NAMES, np.median(x, axis=0).tolist(), strict=True)),
        positive=dict(zip(NAMES, (x > 0).sum(axis=0).tolist(), strict=True)),
        levels={str(k): int((column("support") >= k).sum()) for k in (2, 3, 5, 10, 20)},
    )


def gates(data, owner, decision, tally, targets):
    live = owner[decision["top"][owner] >= 0]
    x = data[decision["top"][live]]
    margin = tally["winner"][live]
    first = targets["writer"][live, PAIR, 1]
    control = targets["baseline"][live, 1]

    def column(k):
        return x[:, NAMES.index(k)]

    tests = {
        "any": np.ones(len(x), bool),
        "unique_pair": margin[:, NAMES.index("pair")] > 1e-6,
        "unique_support": margin[:, NAMES.index("support")] > 0,
        "unique": column("unique_pairs") > 0,
        "cross": column("cross_shift") > 0,
        "both_np": column("both_natural") > 0,
        "cross_np": column("natural_cross_shift") > 0,
        "primary": column("both_primary") > 0,
    }
    out = {}
    for key, mask in tests.items():
        cells = []
        for level in (1, 2, 3, 5, 10, 20):
            keep = mask & (column("support") >= level)
            cells.append([int(keep.sum()), float(first[keep].sum()), float(control[keep].sum())])
        out[key] = cells
    return out


def report(owner, family, data, decision, tally, targets):
    n = len(owner)
    reached = decision["right"][owner] >= 0
    paired = decision["rival"][owner] >= 0
    active = decision["top"][owner] >= 0
    first = targets["writer"][owner, PAIR, 1] > 0
    paid = targets["writer"][owner, PAIR, 2] > 0
    fresh = targets["support_fresh"][owner]
    incremental = targets["support_extra"][owner]
    same = owner[decision["same"][owner] >= 0]
    included = owner[paired]
    details = dict(
        truth=counts(data[decision["right"][owner[reached]]]),
        first=counts(data[decision["right"][owner[first]]]),
        miss=counts(data[decision["right"][owner[reached & ~paid]]]),
        wrong=counts(data[decision["rival"][included]]),
        top_wrong=counts(data[decision["top"][owner[active & ~first]]]),
    )
    result = dict(
        n=n,
        reached=int(reached.sum()),
        fresh=int(fresh.sum()),
        paired=int(paired.sum()),
        same=len(same),
        fresh_incremental=int(incremental.sum()),
        acquired=int(decision["acquired"][owner[reached]].sum()),
        active=int(active.sum()),
        first=int(first.sum()),
        paid=int(paid.sum()),
        duplicate=int((decision["ntruth"][owner] > 1).sum()),
        details=details,
        filters=gates(data, owner, decision, tally, targets),
    )
    if len(included):
        for key, positions in (("rr", included), ("margin", included), ("same_rr", same)):
            if len(positions):
                result[key] = dict(zip(NAMES, tally[key][positions].mean(0).tolist(), strict=True))
        result["best"] = dict(zip(NAMES, tally["best"][included].sum(0).tolist(), strict=True))
        result["strict"] = dict(zip(NAMES, (tally["margin"][included] > 0).sum(0).tolist(), strict=True))
        size = len(np.unique(family[paired]))
        if size >= 2:
            fields = [NAMES.index(k) for k in CHOICE]
            delta = tally["rr"][included][:, fields] - tally["rr"][included, NAMES.index("support"), None]
            result["rr_contrast"] = grade.narrow.interval(family[paired], delta)
    return result


def run():
    record, values = source.load(PIN)
    doc, targets = grade.load(GRADE)
    rows, _ = grade.emit.load(doc["binding"]["emitted"])
    require(
        source.PIN == grade.emit.PIN == acquire.PIN
        and io.sha(rows["order"]) == record["order"]
        and len(values) == len(rows["order"]),
        "foreign offer axis",
    )
    parts, labels = [], []
    for role in acquire.ROLES:
        acquired = acquire.metadata(ACQUIRED, role)
        parts.append(acquired["slots"])
        labels.append(acquired["group"])
    data, decision, tally = build(rows, targets, values, np.vstack(parts), np.vstack(labels))
    results = {}
    for role in acquire.ROLES:
        owner = targets[role + "_owner"]
        family = targets[role + "_family"]

        def subset(label, role=role):
            return targets[role + "_subset_" + label]

        if role == "history":
            masks = dict(
                np=subset("masked_np"),
                np_clear=subset("np_outside"),
                enveda=subset("masked_e180"),
                indexed=subset("v13_C1C2"),
                indexed_clear=subset("v13_C1C2") & subset("outside"),
            )
            masks["np_extra"] = masks["np_clear"] & targets["support_extra"][owner]
            masks["np_new"] = masks["np"] & targets["support_new"][owner]
        else:
            masks = dict(
                unindexed=subset("unindexed"),
                unindexed_clear=subset("unindexed_clear"),
                unindexed_extra=subset("unindexed") & targets["support_extra"][owner],
                indexed=~subset("unindexed"),
                indexed_clear=~subset("unindexed") & subset("train_and_v13_clear"),
                tims=subset("tims") & ~subset("unindexed"),
            )
        results[role] = {}
        for name, mask in masks.items():
            result = report(owner[mask], family[mask], data, decision, tally, targets)
            results[role][name] = result
            print(
                role,
                name,
                {k: v for k, v in result.items() if isinstance(v, int)},
                {k: result.get("best", {}).get(k) for k in ("pair", "cross_shift", "both_natural")},
            )
    return dict(
        binding=dict(
            grade=GRADE, features=PIN, acquired=ACQUIRED, producer=io.digest(__file__), promotion=False
        ),
        filter_columns=["activated", "writer_first", "catalogue_first"],
        filter_rows=[1, 2, 3, 5, 10, 20],
        contrasts=list(CHOICE),
        results=results,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = run()
    doc.update(scope=scope.report(), process=usage.process())
    print(doc["scope"], doc["process"])
    io.stamp(source.ROOT / "diagnostic.json", doc)
