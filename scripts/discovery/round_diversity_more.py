"""Read a uniform subset-size curve and fixed mixtures from two signed TRAIN tapes."""

from __future__ import annotations

import json
from math import comb

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import rotation_grade, rotation_grade_issue
from scripts.discovery import round_diversity as rd
from scripts.discovery.refit_model_data import require
from scripts.discovery.round_diversity import catalogue, data, grade, prior

ROOT = rd.ROOT
FIT = "00dda81bf0d99128360327022907c3360223cd9ba2590e7e643ac87a4f422afc"
ISSUE = "27bcc3dbd13ce646869c12d533415c137e311db876208ee74f0098f640ded3ee"
GRADE = "9b8033f2e94e316d5ad26a84d610c7377f05fa234181e365e50f396b7f80e6ae"
PREVIOUS = "59b2656209fa7c72a97d1f7ae58e62e887cc82254b808ae038ce7e6307c76e2a"
BASE = (*rd.MIXES["all"], "rot_catalogue", "rot_pair")
ARMS = (*BASE, "seven", "two", "four", "nine")
PAIRS = tuple((a, b) for a in ("two", "four", "nine") for b in ("seven", "rot_pair", "catalogue")) + (
    ("nine", "two"),
    ("nine", "four"),
)
N = len(BASE)
S = 1 << N
MASKS = np.array([*(1 << i for i in range(N)), 127, 384, 387, 511], np.int64)
SIZES = np.array([i.bit_count() for i in range(S)], np.int64)
SUBSETS = np.array([comb(N, k + 1) for k in range(N)], np.int64)
LIMIT = rd.CUTOFF
RTOL = rd.RTOL
EPS = np.finfo(np.float32).eps
HARMONIC = grade.HARMONIC


@njit(cache=True)
def sums(x, i, out):
    """Each arm enters last when its bit is the highest set bit."""
    out[0] = 0.0
    for k in range(N):
        weight = np.float64(x[k, i])
        base = 1 << k
        for m in range(base):
            out[base + m] = out[m] + weight


@njit(cache=True)
def profile(x, off, local):
    """Saturated counts are sufficient for paid outcomes and exact k-subset means."""
    kept = np.zeros((len(local), len(MASKS), 2), np.int32)
    kept[:, :, 0] = LIMIT
    curve = np.zeros((len(local), N, 3), np.float64)
    val = np.empty(S, np.float64)
    ref = np.empty(S, np.float64)
    tol = np.empty(S, np.float64)
    above = np.empty(S, np.int32)
    tied = np.empty(S, np.int32)
    survivors = np.empty(np.diff(off).max(), np.int64)
    work = np.zeros(3, np.int64)
    for owner in range(len(local)):
        if local[owner] < 0:
            continue
        start, end = off[owner], off[owner + 1]
        truth = start + local[owner]
        # For a unanimous margin outside this band, every positive average
        # lies outside the tie band even after rounding both means to fp32.
        # At the band edge, both are within 1+2*RTOL of the max target scale.
        scale = 1.0
        for k in range(N):
            scale = max(scale, abs(np.float64(x[k, truth])))
        eps = (RTOL + 8 * EPS) * scale
        certain = 0
        n = 0
        for i in range(start, end):
            if i == truth:
                continue
            lo = np.inf
            hi = -np.inf
            for k in range(N):
                d = np.float64(x[k, i]) - np.float64(x[k, truth])
                lo = min(lo, d)
                hi = max(hi, d)
            if lo > eps:
                certain += 1
                if certain >= LIMIT:
                    break
            elif hi >= -eps:
                survivors[n] = i
                n += 1
        if certain >= LIMIT:
            work[0] += 1
            continue
        work[1] += n
        above[:] = certain
        tied[:] = 0
        sums(x, truth, ref)
        for m in range(1, S):
            ref[m] = np.float64(np.float32(ref[m] / SIZES[m]))
            tol[m] = RTOL * max(1.0, abs(ref[m]))
        for i in survivors[:n]:
            sums(x, i, val)
            for m in range(1, S):
                d = np.float64(np.float32(val[m] / SIZES[m])) - ref[m]
                above[m] += int(d > tol[m])
                tied[m] += int(abs(d) <= tol[m])
        for k, m in enumerate(MASKS):
            kept[owner, k, 0] = above[m]
            kept[owner, k, 1] = tied[m]
        for m in range(1, S):
            a = above[m]
            if a < LIMIT:
                k = SIZES[m] - 1
                z = tied[m] + 1
                curve[owner, k, 0] += (HARMONIC[min(LIMIT, a + z)] - HARMONIC[a]) / z
                curve[owner, k, 1] += int(a == 0) / z
                curve[owner, k, 2] += min(z, LIMIT - a) / z
        work[2] += 1
        for k in range(N):
            curve[owner, k] /= SUBSETS[k]
    return kept, curve, work


def sparse_means(ledger):
    rows = list(ledger)
    for mask in MASKS[N:]:
        ids = [k for k in range(N) if mask & 1 << k]
        total = np.zeros(ledger.shape[1], np.float64)
        for k in ids:
            total += ledger[k]
        rows.append((total / len(ids)).astype(np.float32))
    return rows


def matched_profile(window, off, local):
    """Retain exact below-cutoff positions for decomposing near and far risks."""
    clipped, curve, work = profile(window, off, local)
    counts = np.empty_like(clipped)
    for k, scores in enumerate(sparse_means(window)):
        counts[:, k] = rd.count(scores, off, local)
    same = (counts == clipped).all(axis=-1)
    unpaid = (counts[:, :, 0] >= LIMIT) & (clipped[:, :, 0] >= LIMIT)
    require((same | unpaid).all(), "subset recurrence changed paid credit")
    return counts, curve, work


def stream(c, old, new, slots, *, block=1 << 20):
    off = c.layout.scores
    n = len(c.answers)
    local = np.where(c.answers < 0, -1, c.answers - c.layout.starts)
    require(
        old.shape == (7, off[-1])
        and new.shape == (2, off[-1])
        and old.dtype == new.dtype == np.float32
        and block > 0
        and off.shape == (n + 1,)
        and off[0] == 0
        and (np.diff(off) > 0).all()
        and np.all((c.answers == -1) | ((local >= 0) & (local < np.diff(off)))),
        "different score or owner axes",
    )
    owner = c.edges.owner
    require(((owner >= 0) & (owner < n)).all() and (local[owner] >= 0).all(), "invalid diagnostic owner")
    addresses = np.unique(np.concatenate((slots.ravel(), c.edges.slot, off[owner] + local[owner])))
    require(addresses[0] >= 0 and addresses[-1] < off[-1], "invalid diagnostic slot")
    ledger = np.empty((N, len(addresses)), np.float32)
    counts = np.empty((n, len(ARMS), 2), np.int32)
    curve = np.empty((n, N, 3))
    work = np.zeros(3, np.int64)
    rows = [old[grade.ARMS.index(name)] for name in BASE[:7]] + list(new)
    i = 0
    while i < n:
        j = max(i + 1, int(np.searchsorted(off, off[i] + block, side="right")) - 1)
        window = np.stack([row[off[i] : off[j]] for row in rows])
        for tape in old, new:
            prior.stream.release_pages(tape)
        require(np.isfinite(window).all(), "nonfinite score")
        lo, hi = np.searchsorted(addresses, (off[i], off[j]))
        ledger[:, lo:hi] = window[:, addresses[lo:hi] - off[i]]
        counts[i:j], curve[i:j], ops = matched_profile(window, off[i : j + 1] - off[i], local[i:j])
        work += ops
        i = j
    rivals = [rd.SparseView(addresses, v) for v in sparse_means(ledger)]
    measured = np.stack([row[slots] for row in rivals], axis=-1)
    near, restricted = prior.rivals(c.layout, c.answers, rivals, c.edges)
    return counts, curve, work, measured, near, restricted


def summary(family, values):
    block = np.stack(tuple(values.values()), axis=-1)
    return dict(
        n=len(family),
        groups=len(np.unique(family)),
        scores={
            a: dict(zip(values, row.tolist(), strict=True))
            for a, row in zip(ARMS, block.mean(0), strict=True)
        },
        paired=rotation_grade.contrast(ARMS, PAIRS, family, values),
    )


def oracle(values):
    """A size-k subset has maximum at sorted index i in C(i,k-1) subsets."""
    w = np.array([[comb(i, k) / SUBSETS[k] for k in range(N)] for i in range(N)])
    return np.einsum("nic,ik->nkc", np.sort(values[:, :N], axis=1), w)


def opportunity(family, credit, curve, width):
    upper = oracle(credit)
    require(
        np.allclose(curve[:, 0], credit[:, :N].mean(1), atol=1e-12, rtol=0)
        and np.allclose(curve[:, -1], credit[:, -1], atol=1e-12, rtol=0),
        "single or complete subset mismatch",
    )
    selection = credit[:, :N].mean(1)
    first = credit[:, :N, 1] == 1
    hits = first.sum(1)
    regions = {
        "all": width > 0,
        "under128": width < 128,
        "128_2047": (width >= 128) & (width < 2048),
        "2048_9999": (width >= 2048) & (width < 10000),
        "10000plus": width >= 10000,
    }
    regions.update({f"correct_{k}": hits == k for k in range(N + 1)})
    output = {}
    for key, use in regions.items():
        if not use.any():
            continue
        row = dict(
            n=int(use.sum()),
            uniform=selection[use].mean(0).tolist(),
            mean=curve[use].mean(0).tolist(),
            oracle=upper[use].mean(0).tolist(),
            seven=credit[use, ARMS.index("seven")].mean(0).tolist(),
        )
        if key == "all":
            gains = np.diff(curve[use, :, :1], axis=1)
            _, bands = grade.intervals(family[use], gains)
            row.update(gain=gains.mean(0).ravel().tolist(), gain95=bands[:, 0].tolist())
        output[key] = row
    return output


def owner_read(c, counts, curve, nearest, restricted):
    credit = grade.frozen.credit(*counts.reshape(-1, 2).T).reshape(*counts.shape[:2], 3)
    raw = {k: credit[:, :, j] for j, k in enumerate(grade.judge.METRICS)}
    cells = {"all": summary(c.family, raw)}
    for j, (key, t) in enumerate(zip(("close", "very_close"), prior.THRESHOLDS, strict=True)):
        use = c.edges.best >= t
        values = {k: v[use] for k, v in raw.items()}
        parts = prior.near.parts(nearest[use], counts[use], restricted[use, j])
        require(np.array_equal(parts.pop("all"), values["rr25"]), "nearest credit mismatch")
        cells[key] = summary(c.family[use], {**values, **parts})
    return cells, credit, opportunity(c.family, credit, curve, np.diff(c.layout.scores))


def reciprocal(measured, family, subsets):
    aa, ab, bb, ba = measured.astype(np.float64)
    u, v = aa - ab, bb - ba
    values = dict(
        assigned=grade.exchange.credit(u, v),
        both=((u > 0) & (v > 0)).astype(float),
        same=(u * v < 0).astype(float),
        directional=((u > 0).astype(float) + (v > 0).astype(float)) * 0.5,
    )
    return {
        k: summary(grade.exchange.component_labels(family[m]), {x: y[m] for x, y in values.items()})
        for k, m in subsets.items()
    }


def check_credit(root, reference, credit):
    path = root / "grade" / "counts.i32"
    require(
        path.is_file() and not path.is_symlink() and data.digest(path) == reference["counts"], "count drift"
    )
    shape = reference["payload_shapes"]["counts"]
    counts = np.fromfile(path, dtype="<i4").reshape(*shape)[0]
    expected = grade.frozen.credit(*counts.reshape(-1, 2).T).reshape(*counts.shape[:2], 3)
    require(np.array_equal(expected, credit[:, [ARMS.index(a) for a in reference["arms"]]]), "credit drift")


def run():
    old = prior.entry(rd.issuer.ROOT / "grade" / "grade.json", rd.GRADE)
    new = prior.entry(rotation_grade_issue.ROOT / "grade" / "grade.json", GRADE)
    previous = prior.entry(ROOT / "report.json", PREVIOUS)
    rows, binding = rotation_grade_issue.tape(ISSUE, FIT)
    require(
        new["issued"] == ISSUE
        and new["fit"] == FIT
        and not new["allow_promotion"]
        and new["parent_grade"] == rd.GRADE
        and new["round_issue"] == rd.ISSUE
        and new["evaluator"] == data.digest(rotation_grade.__file__)
        and old["evaluator"] == data.digest(grade.__file__)
        and old["issued"] == rd.ISSUE
        and tuple(old["arms"]) == grade.ARMS
        and tuple(binding["new_arms"]) == BASE[-2:]
        and tuple(new["arms"]) == tuple(binding["arms"])
        and binding["round_fit"] == rd.FIT
        and previous["grade"] == rd.GRADE
        and previous["issue"] == rd.ISSUE,
        "unexpected receipts",
    )
    c = catalogue.prepare(grade.judge.CONTROL)
    require(
        binding["owners"] == data.sha(c.bank.owners)
        and binding["offsets"] == data.sha(c.layout.scores)
        and binding["catalogue"] == c.bank.sha256 == catalogue.RECEIPT_SHA
        and (c.answers == -1).sum() == 446
        and len(c.answers) == 18038
        and len(np.unique(c.family)) == 10668,
        "changed population",
    )
    slots, family, _, subsets, _ = grade.reciprocal_indices(c)
    counts, curve, work, measured, near, restricted = stream(c, rows.control, rows.current, slots)
    cells, credit, profiled = owner_read(c, counts, curve, near, restricted)
    pairs = reciprocal(measured, family, subsets)
    check_credit(rd.issuer.ROOT, old, credit)
    check_credit(rotation_grade_issue.ROOT, new, credit)
    for read, reference in ((cells, previous["cells"]), (pairs, previous["reciprocal"])):
        rd.audit_cells(read, reference)
        for k, v in read.items():
            for metric, value in v["scores"]["seven"].items():
                require(abs(value - reference[k]["scores"]["all"][metric]) < 1.0e-12, "seven-reader drift")
    for read, reference in ((cells, new["cells"]), (pairs, new["exchange"]["cells"])):
        for key, v in read.items():
            for arm in BASE[-2:]:
                for metric, value in v["scores"][arm].items():
                    require(
                        abs(value - reference[key]["scores"][arm][metric]) < 1.0e-12, "rotated control drift"
                    )
    return dict(
        fit=FIT,
        issue=ISSUE,
        grade=GRADE,
        parent=PREVIOUS,
        script=data.digest(__file__),
        controls=grade.judge.CONTROL,
        arms=ARMS,
        contrasts=PAIRS,
        subsets=SUBSETS.tolist(),
        metrics=grade.judge.METRICS,
        work=work.tolist(),
        cells=cells,
        reciprocal=pairs,
        opportunity=profiled,
        curve=data.sha(curve),
        credit=data.sha(credit),
        allow_evaluation=False,
        allow_promotion=False,
    )


def main():
    path = ROOT / "rotation.json"
    require(not path.exists() and not path.is_symlink(), "already measured")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run()
    result.update(usage=usage.process(), scope=scope.report())
    raw = (json.dumps(result, allow_nan=False, indent=2) + "\n").encode()
    with path.open("xb") as f:
        f.write(raw)
    print(data.digest(path), len(raw), result["usage"], result["scope"])
    for name in ("seven", "two", "four", "nine"):
        print(name, result["cells"]["all"]["scores"][name])
    print(result["opportunity"]["all"]["mean"])


if __name__ == "__main__":
    main()
