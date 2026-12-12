"""Measure how a change in catalogue scores transfers to other spectra of the same composition."""

from __future__ import annotations

import json

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from scripts.discovery import catalogue_replay, crossfit_mass_bank, isomer_exchange, rel_bank
from scripts.discovery import crossfit_mass_grade as grade
from scripts.discovery import crossfit_mass_issue as issue
from scripts.discovery import crossfit_mass_reciprocal as previous
from scripts.discovery.refit_model_data import digest, require

VIEWS = ("uniform", "native", "remove", "transfer", "family_remove", "family_transfer")
RTOL = metric.TIE_RTOL
LIMIT = metric.MAX_RANK


@njit(inline="always")
def _vector(u, t, scale, delta, total, shared, size, block):
    # The same target-blind transformation applies to every column.
    loo = (total - delta) / (size - 1) if size > 1 else 0.0
    out = (total - shared) / (size - block) if block < size else 0.0
    return u, t, t - loo / scale, u + loo, t - out / scale, u + out


@njit(cache=True)
def intervention(uniform, treatment, scores, order, boundary, family, target):
    """Linear passes with two scratch rows, independent of formula frequency."""
    n = len(order)
    count = np.zeros((n, 6, 2), np.int32)
    count[:, :, 0] = LIMIT
    donors = np.zeros((n, 2), np.int64)
    scale = np.ones(n)
    center = np.zeros(n)
    removed = np.zeros((n, 2))
    for g in range(len(boundary) - 1):
        start, stop = boundary[g], boundary[g + 1]
        size = stop - start
        seed = order[start]
        width = scores[seed + 1] - scores[seed]
        total = np.zeros(width)
        shared = np.empty(width)
        for p in range(start, stop):
            i = order[p]
            first = scores[i]
            sum_u = sum_t = 0.0
            for c in range(first, first + width):
                sum_u += uniform[c]
                sum_t += treatment[c]
            mu, mt = sum_u / width, sum_t / width
            vu = vt = 0.0
            for c in range(first, first + width):
                vu += (uniform[c] - mu) ** 2
                vt += (treatment[c] - mt) ** 2
            if vu > 0.0 and vt > 0.0:
                scale[i] = np.sqrt(vu / vt)
            center[i] = mu - mt * scale[i]
            for j in range(width):
                total[j] += treatment[first + j] * scale[i] - uniform[first + j] + center[i]

        low = start
        while low < stop:
            high = low + 1
            while high < stop and family[order[high]] == family[order[low]]:
                high += 1
            block = high - low
            if 1 < block < size:
                shared[:] = 0.0
                for p in range(low, high):
                    i = order[p]
                    first = scores[i]
                    for j in range(width):
                        shared[j] += treatment[first + j] * scale[i] - uniform[first + j] + center[i]
            for p in range(low, high):
                i = order[p]
                donors[i, 0] = size - 1
                donors[i, 1] = size - block
                y = target[i]
                if y < 0:
                    continue
                first = scores[i]
                a, b = scale[i], center[i]
                u, t = np.float64(uniform[first + y]), np.float64(treatment[first + y])
                d = t * a - u + b
                family_sum = shared[y] if 1 < block < size else d
                answer = _vector(u, t, a, d, total[y], family_sum, size, block)
                count[i, :, 0] = 0
                count[i, :, 1] = -1
                best = -np.inf
                for j in range(width):
                    u, t = np.float64(uniform[first + j]), np.float64(treatment[first + j])
                    d = t * a - u + b
                    family_sum = shared[j] if 1 < block < size else d
                    value = _vector(u, t, a, d, total[j], family_sum, size, block)
                    if j != y and t > best:
                        best = t
                        removed[i, 0] = (answer[1] - t) - (answer[2] - value[2])
                        removed[i, 1] = (answer[1] - t) - (answer[4] - value[4])
                    for k in range(6):
                        gap = value[k] - answer[k]
                        tol = RTOL * max(1.0, abs(answer[k]))
                        count[i, k, 0] += int(gap > tol)
                        count[i, k, 1] += int(abs(gap) <= tol)
            low = high
    return count, donors, scale, removed


def summarize(mask, components, rr, margin, scale, indexed, view):
    _, sizes = np.unique(components[mask], return_counts=True)
    avg = rr[mask].mean(0)
    delta = rr[mask, :, view] - rr[mask, :, 1]
    transfer = rr[mask, :, view + 1] - rr[mask, :, 0]
    base = mask & indexed
    require(base.any(), "insufficient support")
    bands = None
    if len(sizes) > 1:
        _, bands = grade.lab.intervals(components[mask], np.stack((delta, transfer), axis=2))
    return dict(
        owners=int(mask.sum()),
        components=len(sizes),
        largest=float(sizes.max() / sizes.sum()),
        effective=float(sizes.sum() ** 2 / (sizes @ sizes)),
        margin_owners=int(base.sum()),
        uniform=float(avg[0, 0]),
        native=avg[:, 1].tolist(),
        removal=delta.mean(0).tolist(),
        transfer=transfer.mean(0).tolist(),
        intervals=None if bands is None else bands.tolist(),
        removed_margin=margin[base, :, (view - 2) // 2].mean(0).tolist(),
        median_scale=np.median(scale[mask], axis=0).tolist(),
    )


def run():
    ref = issue.read_receipt(issue.ROOT / "grade/grade.json", previous.GRADE)
    prices, proof = issue.tape(previous.ISSUED, previous.FIT)
    require(
        ref["evaluator"] == digest(grade.__file__)
        and ref["binding"] == proof
        and ref["issued"] == previous.ISSUED
        and ref["fit"] == previous.FIT
        and tuple(ref["arms"]) == grade.ARMS
        and ref["answers"] == catalogue_replay.ANSWER_SHA
        and digest(isomer_exchange.__file__) == grade.lab.EXCHANGE_SCRIPT,
        "untrusted issue",
    )
    path = issue.ROOT / "grade/counts.i32"
    require(not path.is_symlink() and digest(path) == ref["counts"], "changed original counts")
    original = np.fromfile(path, dtype="<i4").reshape(ref["payload_shapes"]["counts"])[0]
    bank, layout = catalogue_replay.open_bank(proof["catalogue"])
    answers, _, families = catalogue_replay.receiver(bank)
    _, family = np.unique(families, return_inverse=True)
    n = len(family)
    valid = answers >= 0
    width = np.diff(layout.scores)
    target = np.where(valid, answers - layout.starts, -1)
    order = np.lexsort((family, bank.group))
    require(
        n == 18038
        and (~valid).sum() == 446
        and (target < width).all()
        and (target[valid] >= 0).all()
        and np.array_equal(bank.group[order], bank.group[layout.order]),
        "wrong receiver axes",
    )
    native, _ = rel_bank.open_bank()
    slot = grade.compact(native, rel_bank.sids(bank, answers))
    uniform, head, _ = grade.proposal_contacts(crossfit_mass_bank.read(proof["bank"]), slot)
    require(head.sum() == 1846 and (head & ~uniform).sum() == 1163, "changed proposal")
    components = isomer_exchange.component_labels(np.column_stack((family, bank.group + n)))
    rr = np.empty((n, 3, 6))
    scale = np.empty((n, 3))
    margin = np.empty((n, 3, 2))
    for k in range(3):
        count, donors, scale[:, k], margin[:, k] = intervention(
            prices[0], prices[k + 1], layout.scores, order, layout.query_off, family, target
        )
        issue.kernel.stream.release_pages(prices)
        require(
            np.array_equal(count[:, 0], original[:, 1])
            and np.array_equal(count[:, 1], original[:, k + 2])
            and np.all(count >= 0)
            and np.isfinite(scale[:, k]).all()
            and np.all(scale[:, k] > 0)
            and np.isfinite(margin[:, k]).all(),
            "changed native counts or invalid intervention",
        )
        rr[:, k] = metric.expected_rr(count[:, :, 0], count[:, :, 1])
    results = {}
    for d, tag in enumerate(("query", "family")):
        eligible = donors[:, d] > 0
        for name, mask in {
            "all": np.ones(n, bool),
            "eligible": eligible,
            "four_plus": donors[:, d] >= 4,
            "head": eligible & head,
            "extra": eligible & head & ~uniform,
            "other": eligible & valid & ~head,
        }.items():
            results[f"{tag}_{name}"] = summarize(
                mask, components, rr, margin, scale, valid & (width > 1), 2 + 2 * d
            )
    print(json.dumps(dict(arms=issue.NAMES[1:], cells=results), allow_nan=False))


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run()
    print(usage.process(), scope.report())
