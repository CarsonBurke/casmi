"""Audit award and objective on the exact held Structure score tape. No new fitting."""

import mmap

import numpy as np
from numba import njit

from casmi import metric, usage
from scripts.discovery import (
    adaptive_fit,
    adaptive_issue,
    catalogue_replay,
    isomer_exchange,
    isomer_support,
    join_grade,
    join_issue,
    rotation_build,
    rotation_plan,
    rotation_support,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

UNSEEN, DRAWN, FIT, PEER = range(4)
RTOL = metric.TIE_RTOL
NAMES = ("unseen", "drawn", "fit", "peer")
EPOCHS = rotation_plan.EPOCHS


def trajectory(bank):
    doc = read_receipt(adaptive_fit.ROOT / "fit/fit.json", join_issue.ADAPTIVE_FIT)
    rows, live = data.grouped_batches(bank.group, EPOCHS)
    require(
        doc["contract"] == adaptive_fit.contract()
        and doc["schedule"]["rows"] == data.sha(rows)
        and doc["schedule"]["live"] == data.sha(live),
        "different grouping",
    )
    # Loss components are divided by the number of real owners per epoch.
    total, bce, retrieval, conditional, expanded = np.array(doc["structure"]["loss"]).T
    paired = total - 64 * bce - retrieval - expanded
    for i in [0, 1, 3, 7, 11, 17, 23]:
        print(
            "epoch/bce64/retrieval/expanded/paired/conditional",
            i + 1,
            64 * bce[i],
            retrieval[i],
            expanded[i],
            paired[i],
            conditional[i],
        )
    a, b, _ = isomer_exchange.pairs(bank.group, np.arange(len(bank.group)))
    batch = np.empty(len(bank.group), np.int32)
    tick = np.repeat(np.arange(len(live)), live.sum(1))
    counts = np.zeros(len(a), np.int32)
    for epoch in rows:
        batch[epoch[live]] = tick
        counts += batch[a] == batch[b]
    print("measured pairs with 0..24 contacts", np.bincount(counts).tolist())
    print(
        "pairs, encounters, coverage, singleton owners",
        len(a),
        int(counts.sum()),
        (counts > 0).mean(),
        (np.bincount(bank.group) == 1).sum(),
    )


def roles(bank, receiver, answers):
    """Translate local fitting addresses to signed physical receiver representatives."""
    forbidden = rotation_build.exclusions(bank)
    order, extra = rotation_plan.sample(bank, forbidden)
    support = rotation_support.load(bank)
    require(
        np.array_equal(support.order, order) and data.sha(extra) == rotation_support.ADDRESS_SHA,
        "rotation mismatch",
    )
    offsets, _, base = rotation_plan.geometry(bank)
    cuts = np.r_[0, bank.native.cumsum()]
    selected = np.searchsorted(forbidden, cuts)
    match = {int(v): i for i, v in enumerate(bank.rep_start) if bank.native[i]}
    marks = np.zeros(receiver.off[-1], np.uint8)
    for g, start in enumerate(receiver.rep_start):
        if start not in match:
            continue
        f = match[start]
        left, right = receiver.off[g : g + 2]
        require(
            np.array_equal(bank.formula[f], receiver.formula[g]) and bank.native[f] == right - left,
            "changed inventory",
        )
        sample = bank.address[slice(*bank.off[f : f + 2])]
        lo = base[f] - len(bank.address)
        taken = offsets[f + 1] - offsets[f]
        ext = extra[lo : lo + taken - len(sample)]
        observed = forbidden[selected[f] : selected[f + 1]] - cuts[f]
        local = marks[left:right]
        local[sample - start] = DRAWN
        local[ext - start] = DRAWN
        local[observed] = FIT
        require(
            np.count_nonzero(local == DRAWN) == taken and np.count_nonzero(local == FIT) == len(observed),
            "catalogue mapping collision",
        )
    own = answers[answers >= 0]
    require(
        np.count_nonzero(marks[own] == DRAWN) == 5003 and not (marks[own] == FIT).any(),
        "different held contact",
    )
    marks[own] = PEER
    return marks


@njit(cache=True)
def census(tape, scores, starts, answers, marks):
    """Aggregate one score row at a time, charging each non-target probability once."""
    n = len(answers)
    count = np.zeros((n, 4, 3), np.int64)
    mass = np.zeros((n, 4))
    denom = np.ones(n)
    for i in range(n):
        if answers[i] < 0:
            continue
        first, stop = scores[i], scores[i + 1]
        k = first + answers[i] - starts[i]
        if not first <= k < stop:
            raise ValueError("misaligned target")
        target = np.float64(tape[k])
        tol = RTOL * max(1.0, abs(target))
        for j in range(first, stop):
            if j == k:
                continue
            d = np.float64(tape[j]) - target
            role = marks[starts[i] + j - first]
            count[i, role, 0] += 1
            count[i, role, 1] += d > tol
            count[i, role, 2] += abs(d) <= tol
            mass[i, role] += np.exp(d)
        denom[i] += mass[i].sum()
        mass[i] /= denom[i]
    return count, mass, denom


def gradients(i, j, error, n):
    """Exact off-diagonal score derivatives of summed paired_loss for undirected edges."""
    fwd, rev = error
    z = np.exp(np.maximum(fwd, rev))
    denom = 1.0 + np.bincount(i, z, minlength=n) + np.bincount(j, z, minlength=n)
    share = (fwd > rev).astype(float) + 0.5 * (fwd == rev)
    combined = z * (1.0 / denom[i] + 1.0 / denom[j])
    return np.stack((share * combined, (1.0 - share) * combined))


def measured(tape, receiver, layout, answers, count, mass, denom):
    a, b, _ = isomer_exchange.pairs(receiver.group, answers)
    require(len(a) == 40395, "unexpected exchange support")
    row = np.stack((a, b))
    shift = layout.scores[row] - layout.starts[row]
    truth = tape[shift + answers[row]].astype(float)
    other = tape[shift + answers[row[::-1]]].astype(float)
    error = other - truth
    pair = gradients(a, b, error, len(answers))
    full = np.exp(error) / denom[row]
    np.testing.assert_allclose(full.sum(), mass[:, PEER].sum(), rtol=1e-10)
    print("pair and full non-target logit pressure", pair.sum(), full.sum(), pair.sum() / full.sum())
    tol = RTOL * np.maximum(1.0, np.abs(truth))
    better, tied = error > tol, np.abs(error) <= tol
    h, t = count[:, :, 1:].sum(axis=1).T
    credit = metric.expected_rr(h, t)
    after = metric.expected_rr(h[row] - better, t[row] - tied)
    peer_corrected = metric.expected_rr(h - count[:, PEER, 1], t - count[:, PEER, 2])
    for name, mask in (
        ("already below", ~(better | tied)),
        ("single correction gains", after > credit[row] + 1e-14),
        ("all held-peer corrections still zero", peer_corrected[row] == 0),
        ("already first", credit[row] == 1),
    ):
        print(name, int(mask.sum()), pair[mask].sum() / pair.sum(), full[mask].sum() / full.sum())


def run():
    bank = isomer_support.load()
    bank.bits._mmap.madvise(mmap.MADV_DONTNEED)
    trajectory(bank)
    receiver, layout = catalogue_replay.open_bank(catalogue_replay.RECEIPT_SHA)
    answers = catalogue_replay.answers(receiver)
    marks = roles(bank, receiver, answers)
    tape, proof = adaptive_issue.tape(join_issue.ADAPTIVE_ISSUE, join_issue.ADAPTIVE_FIT)
    tape = tape[proof["arms"].index("structure")]
    count, mass, denom = census(tape, layout.scores, layout.starts, answers, marks)
    ref = read_receipt(adaptive_issue.ROOT / "grade/grade.json", join_grade.REFERENCE)
    raw = (adaptive_issue.ROOT / "grade/counts.i32").read_bytes()
    require(
        data.sha(np.frombuffer(raw, np.uint8)) == ref["counts"]
        and ref["issued"] == join_issue.ADAPTIVE_ISSUE,
        "different grade",
    )
    expected = np.frombuffer(raw, "<i4").reshape(ref["payload_shapes"]["counts"])[
        0, :, ref["arms"].index("structure")
    ]
    valid = answers >= 0
    np.testing.assert_array_equal(count[valid, :, 1:].sum(axis=1), expected[valid])
    credit = metric.expected_rr(*expected.T)
    print("nominal", credit.mean())
    for name, roleset in [(v, [i]) for i, v in enumerate(NAMES)] + [
        ("all_measured", [FIT, PEER]),
        ("unlabeled", [DRAWN, UNSEEN]),
    ]:
        groups = count[:, roleset, :].sum(axis=1)
        corrected = metric.expected_rr(*(expected - groups[:, 1:]).T)
        print(
            name,
            "positions, higher, tied",
            groups.sum(axis=0),
            "gradient",
            mass[:, roleset].sum() / mass.sum(),
            "improve",
            np.sum(corrected > credit + 1.0e-14),
            "gain",
            (corrected - credit).mean(),
        )
    measured(tape, receiver, layout, answers, count, mass, denom)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
