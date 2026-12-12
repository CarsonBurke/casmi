"""Audit relative product opportunities, after primary grading on the frozen offers."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import event_grade as grade
from scripts.discovery import path_alias_grade as audit
from scripts.discovery import refit_model_data as data
from scripts.discovery import yield_counts as counts
from scripts.discovery.refit_model_data import require

PINS = {
    "receiver": "5cd923254ef87c429fd744a8678a2a8069429a332b84797a438d7ecc80d656c5",
    "historical": "dcab31437ff1bcdff1bb0f079d6b820951d31bceff64a170cc11f3946199b65d",
}
REPORT = ("heavy_atoms", "cuts", "products", "distinct", "redundant", "measured", "peaks", "new_peaks")
SIDES = {-1: "fewer", 0: "equal", 1: "more"}


def offerings(table, target, valid, *, full):
    slots, kinds, amounts = table.slots, table.kinds, table.values
    n, width = valid.shape
    require(
        slots.ndim == 1
        and kinds.shape == slots.shape
        and amounts.shape == (len(slots), len(counts.FIELDS))
        and (amounts >= 0).all()
        and (np.diff(slots) > 0).all()
        and slots.min() >= 0
        and slots.max() < valid.size
        and valid.ravel()[slots].all()
        and (not full or len(slots) == valid.sum()),
        "invalid positions",
    )
    rows, cols = np.divmod(slots, width)
    answer = (kinds & counts.ANSWER) != 0
    reachable = target < width
    require(
        np.array_equal(rows[answer], np.flatnonzero(reachable))
        and np.array_equal(cols[answer], target[reachable])
        and (kinds[answer] == counts.ANSWER).all(),
        "changed targets",
    )
    targets = np.zeros(n, int)
    targets[reachable] = np.flatnonzero(answer)
    use = ~answer & reachable[rows]
    peers = {"same": (kinds & counts.SAME) != 0}
    for key, bit in (("strong", counts.STRONG), ("public", counts.PUBLIC)):
        peers[key] = (kinds & bit) != 0
        require(
            np.array_equal(rows[peers[key]], np.flatnonzero(reachable & (valid.sum(1) > 1))), "wrong rival"
        )
    require(all((use | ~v).all() for v in peers.values()), "ranked unavailable answer")
    if full:
        peers["all"] = use
    source = dict(zip(counts.FIELDS, amounts.T, strict=True))
    source["redundant"] = source["products"] - source["distinct"]
    actual = {k: source[k] for k in REPORT}
    delta = {k: x[targets[rows]] - x for k, x in actual.items()}
    return SimpleNamespace(
        rows=rows,
        slots=slots,
        targets=targets,
        truth=slots[targets[rows]],
        peers=peers,
        n=n,
        width=width,
        actual=actual,
        delta=delta,
    )


def conditions(offers):
    """Report only ordinary RR in subsets, retaining the primary mixtures in event_grade."""
    for name in ("strong", "public"):
        use = offers.peers[name]
        row = offers.rows[use]
        for field, change in offers.delta.items():
            sign = np.sign(change[use])
            for value, suffix in SIDES.items():
                selected = np.zeros(offers.n, bool)
                selected[row[sign == value]] = True
                yield f"{name}_{field}_{suffix}", selected
    if "all" in offers.peers:
        keep = offers.peers["all"]
        row = offers.rows[keep]
        col = offers.slots[keep] % offers.width
        active = np.unique(row)
        for field, change in offers.delta.items():
            # Median of (answer minus competitor) is the signed difference
            # from the median competitor, also for even-size menus.
            matrix = np.full((offers.n, offers.width), np.nan)
            matrix[row, col] = change[keep]
            sign = np.sign(np.nanmedian(matrix[active], axis=1))
            for value, suffix in SIDES.items():
                selected = np.zeros(offers.n, bool)
                selected[active[sign == value]] = True
                yield f"median_{field}_{suffix}", selected


def report_cells(p, offers, pairs):
    masks = dict(conditions(offers))
    for key in ("heavy550_notwin", "v13_C2_np", "c3"):
        if key not in p.masks:
            continue
        use = p.masks[key]
        masks[key] = use
        for field in ("cuts", "distinct", "products"):
            for suffix in ("more", "fewer"):
                tag = f"median_{field}_{suffix}"
                masks[f"{key}_{tag}"] = masks[tag] & use
    out = {}
    for k, use in masks.items():
        if not use.any():
            continue
        m = p.metrics
        result = dict(
            owners=int(use.sum()),
            rr25=m.rank[use, :-1, 0].mean(0).tolist(),
            nll=m.risk[use, :, 0].mean(0).tolist(),
            first=(m.first[use, :-1] == p.target[use, None]).sum(0).tolist(),
        )
        if k in ("heavy550_notwin", "strong_distinct_more", "public_distinct_more", "median_distinct_more"):
            result["intervals"] = grade.intervals(
                m.names[:-1], m.rank[use, :-1, :1], ("rr25",), p.family[use], pairs, p.draws
            )
        out[k] = result
    return out


def subsets(offers, masks):
    for name, support in offers.peers.items():
        yield name, support
        if name == "all":
            for label in ("heavy550_notwin", "c3"):
                yield label, support & masks[label][offers.rows]
        for field in REPORT:
            sign = np.sign(offers.delta[field])
            for value, suffix in SIDES.items():
                yield f"{name}_{field}_{suffix}", support & (sign == value)
        if name in ("all", "same"):
            for field in ("distinct", "redundant", "products"):
                for side in (-1, 1):
                    by_size = np.sign(offers.delta[field]) == side
                    scope = f"{name}_{field}_{SIDES[side]}"
                    yield scope + "_equal_peaks", support & by_size & (offers.delta["peaks"] == 0)
                    yield scope + "_equal_measured", support & by_size & (offers.delta["measured"] == 0)
                    yield scope + "_no_new", support & by_size & (offers.delta["new_peaks"] == 0)


def pair_stats(rows, margin, n):
    """Keep owner weights equal when conditioning on many distinct offers."""
    owners, local, count = np.unique(rows, return_inverse=True, return_counts=True)
    require(len(owners) and owners.min() >= 0 and owners.max() < n, "invalid pair population")
    weight = 1 / count[local] / len(count)
    auc = (margin > 0) + 0.5 * (margin == 0)
    return dict(
        pairs=len(rows),
        owners=len(owners),
        auc=(weight @ auc).tolist(),
        margin=(weight @ margin).tolist(),
        logloss=(weight @ np.logaddexp(0, -margin)).tolist(),
    )


def rival_stats(tape, p, offers):
    flat = tape.logits.reshape(len(tape.arms), -1)
    eligible = p.target[offers.rows] < offers.width
    # Exclude outside outcomes before comparing candidate logits.
    prices = np.zeros((len(offers.rows), len(flat)), float)
    prices[eligible] = (flat[:, offers.truth[eligible]].astype(float) - flat[:, offers.slots[eligible]]).T
    require(np.isfinite(prices).all(), "unpriced comparisons")
    return {
        k: pair_stats(offers.rows[use], prices[use], offers.n)
        for k, use in subsets(offers, p.masks)
        if use.any()
    }


def arm(tape, k):
    i = tape.arms.index(k)
    return tape.logits[i], tape.miss[i]


def repeat(previous, current):
    errors = {}
    for label in ("independent", "independent_joint"):
        for name, before, after in zip(
            ("logits", "miss"), arm(previous, label), arm(current, label), strict=True
        ):
            require(
                before.shape == after.shape and np.array_equal(np.isfinite(before), np.isfinite(after)),
                "changed benchmark axis",
            )
            valid = np.isfinite(before)
            delta = after[valid] - before[valid]
            errors[f"{label}_{name}"] = dict(
                changed=int((delta != 0).sum()), max=float(np.abs(delta).max(initial=0))
            )
    return errors


def input_scores(role, pin, ref):
    path, independent = audit.reopen(audit.path_reader_issue, role, counts.SOURCE[role], ref)
    if pin is None:
        old_doc, old = audit.reopen(audit.ion_hazard_issue, role, audit.HAZARD[role], ref)
        new_doc, new = path, independent
        keys = ("independent", "environment")
        diff = {}
    else:
        from scripts.discovery import yield_reader_issue as trial

        new_doc, new = audit.reopen(trial, role, pin, ref)
        old_doc, old = path, independent
        diff = repeat(old, new)
        keys = ("combined", "independent")
        require(new_doc["primary"] == " - ".join(keys), "changed primary comparison")
    joint = tuple(k + "_joint" for k in keys)
    arrays = [
        arm(tape, label) for pair in (keys, joint) for tape, label in zip((new, old), pair, strict=True)
    ]
    combined = SimpleNamespace(
        arms=(*keys, *joint),
        logits=np.stack([x[0] for x in arrays]),
        miss=np.stack([x[1] for x in arrays]),
    )
    # Always compare to the original issued arrays even if a reissue differs.
    return combined, (keys, joint), (new_doc, old_doc), diff


def run(role, pin):
    ref = grade.context.reference(role)
    collected = counts.load(role, PINS[role], ref)
    tape, pairs, docs, replay = input_scores(role, pin, ref)
    p = grade.population(role, tape, ref)
    require(data.sha(p.target) == ref["target"] and data.sha(p.family) == ref["family"], "wrong grade")
    for pair in pairs:
        for key, doc in zip(pair, docs, strict=True):
            expected = doc["cells"]["all"]["scores"][key]["rr25"]
            actual = p.metrics.rank[:, p.metrics.names.index(key), 0].mean()
            require(abs(expected - actual) < 1e-12, "different benchmark score")
    offers = offerings(collected, p.target, np.isfinite(p.native), full=role == "historical")
    cells = report_cells(p, offers, pairs)
    rivals = rival_stats(tape, p, offers)
    return dict(arms=tape.arms, replay=replay, cells=cells, rivals=rivals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    parser.add_argument(
        "--grade", help="Yield primary grade SHA256. Omit only for the signed 39199–200 benchmark."
    )
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.role, args.grade)
    print(json.dumps(result, allow_nan=False))
    print(usage.process(), scope.report())
