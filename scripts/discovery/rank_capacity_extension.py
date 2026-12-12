"""Exact capacity checks on retained 37958 choices. Publish only aggregates."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import rank_capacity as cap
from scripts.discovery import rank_capacity_read as read
from scripts.discovery import rank_capacity_witness as witness
from scripts.discovery.rank_capacity import require

PARENT = "f129e8ca63ea090c0161ef0f5e32580db9ba9f857bb04a5e32dff523e2cbf684"
OUT = read.ROOT / "extension.json"


def augmented(x):
    require(x.ndim == 2 and x.shape[1] == 29 and x.dtype == np.float64, "unexpected design")
    return np.column_stack((x, x[:, 6] * x[:, 22]))


def collisions(x, truth):
    """Count cross-role equivalence classes under exact equality of complete row inputs."""
    code = np.unique(x, axis=0, return_inverse=True)[1]
    return int(np.intersect1d(code[truth], code[~truth]).size)


def verified(d, ids, beta):
    """Evaluate strict margins over binary64 observations using exact integers."""
    ratios = [float(t).as_integer_ratio() for t in beta]
    den = [b << int(p) for (_, b), p in zip(ratios, d.powers, strict=True)]
    common = max(den)
    w = [a * (common // k) for (a, _), k in zip(ratios, den, strict=True)]
    return all(sum(a * b for a, b in zip(d.row(int(i)), w, strict=True)) > 0 for i in ids)


@dataclass(frozen=True)
class Check:
    status: str
    paid: bool = False
    proof: np.ndarray | None = None


def check(d, anchors, initial, goal):
    """Grow a small LP by adding violated constraints. Certify decisions independently."""
    scope = np.r_[anchors, goal]
    ids = np.r_[scope, d.extra]
    selected = np.r_[initial, goal, d.extra]
    # No duplicate rows by index. 'initial' is one tough rival per protected winner.
    a = d.search[ids]
    for _ in range(16):
        fit = cap._lp(
            np.zeros(d.p),
            A_ub=-d.search[selected],
            b_ub=-np.ones(len(selected)),
            bounds=(None, None),
        )
        if not fit.success:
            break
        margins = a @ fit.x
        if margins.min() > 0:
            if verified(d, ids, fit.x):
                st = d.x[d.truth[scope]] @ fit.x
                s = d.x[d.other[scope]] @ fit.x
                above, tied = metric.place(s, st)
                return Check("feasible", bool(not (above | tied).any()))
            break
        violated = np.flatnonzero(margins <= 0)
        if len(violated) > 32:
            violated = violated[np.argpartition(margins[violated], 31)[:32]]
        new = np.setdiff1d(ids[violated], selected)
        if not len(new):
            break
        selected = np.r_[selected, new]
    for rows in (selected, ids):
        result = d.circuit(rows)
        if result is not None:
            edges = result[0]
            return Check("conflict", proof=edges[edges < d.n])
    if d.feasible(scope, signed=True):
        return Check("feasible")
    return Check("unknown")


def hardest(q, ids, gap):
    sorted_ids = ids[np.argsort(gap[ids])]
    return sorted_ids[np.unique(q[sorted_ids], return_index=True)[1]]


def protect(p, designs, q, deadline):
    """Try each missed first while preserving ALL firsts in that receiving library.

    Protected constraints may be reused. When a proof is found, only remove
    the involved *new* edges. Each further proof forces an additional failure
    on the new owner, conditional on keeping every protected strict first.
    """
    first = p["rr"] == 1
    goals = np.unique(q[~first[q]])
    gap = p["held"][designs[0].truth] - p["held"][designs[0].other]
    locked = np.flatnonzero(first[q])
    require(np.all(gap[locked] > 0), "nonpositive protected margin")
    critical = hardest(q, locked, gap)
    by_library = p["lib"][q]
    joint = [check(d, locked, critical, np.array([], int)) for d in designs]
    shape = (len(designs), len(first))
    feasible = np.zeros(shape, bool)
    paid = np.zeros(shape, bool)
    failures = np.zeros(shape, int)
    pending = [(j, i, np.flatnonzero(q == i)) for i in goals for j in range(len(designs))]
    calls = 0
    for _ in range(5):
        followup = []
        for j, i, goal in pending:
            if time.process_time() >= deadline:
                break
            label = p["lib"][i]
            fixed = locked[by_library[locked] == label]
            initial = critical[by_library[critical] == label]
            result = check(designs[j], fixed, initial, goal)
            calls += 1
            if result.proof is not None:
                keep = ~np.isin(goal, result.proof)
                require(not keep.all(), "conflict among protected firsts alone")
                failures[j, i] += 1
                if keep.any():
                    followup.append((j, i, goal[keep]))
            elif failures[j, i] == 0 and result.status == "feasible":
                feasible[j, i] = True
                paid[j, i] = result.paid
        pending = followup
        if not pending:
            break
    blocked = failures > 0
    require(not np.any(feasible[0] & blocked[1]), "augmented design cannot lose strict feasibility")
    require(not np.any(feasible & blocked), "inconsistent decisions")
    return {
        "calls": calls,
        "joint": [dict(status=z.status, paid=z.paid) for z in joint],
        "cohorts": {
            name: cohort(p, goals[mask[goals]], feasible, paid, failures)
            for name, mask in {
                "all": p["active"],
                "member": p["member"],
                "masked": ~p["member"],
                "writer": p["writer"],
            }.items()
        },
    }


def cohort(p, goals, feasible, paid, failures):
    loss = float(p["weight"][goals] @ (1 - p["rr"][goals]))
    out = dict(
        n=len(goals),
        rank_loss=loss,
        resolved=int(((failures[0, goals] > 0) & feasible[1, goals]).sum()),
        resolved_paid=int(((failures[0, goals] > 0) & paid[1, goals]).sum()),
    )
    for j, name in enumerate(("original", "product")):
        count = failures[j, goals]
        unavoidable = float(p["weight"][goals] @ [float(cap.tie_loss(int(m))) for m in count])
        n = int(feasible[j, goals].sum())
        blocked = int((count > 0).sum())
        require(unavoidable <= loss + 1e-12, "bound exceeds existing losses")
        out[name] = dict(
            feasible=n,
            feasible_paid=int(paid[j, goals].sum()),
            blocked=blocked,
            unknown=len(goals) - n - blocked,
            blocked_histogram=np.bincount(count, minlength=6)[1:].tolist(),
            loss_floor=unavoidable,
            loss_fraction=unavoidable / loss if loss else None,
        )
    return out


def run():
    parent = json.loads(checked(read.ROOT / "report.json", PARENT).read_bytes())
    for module in (read, cap, witness):
        path = Path(module.__file__)
        checked(path, parent["source"][path.name]["sha256"])
    p = read.panel()
    require(p["design"] == parent["design"] and p["point"] == parent["held"], "changed primary")
    owner, truth = p["owner"], p["truth"]
    y = np.maximum.reduceat(np.where(truth, np.arange(len(truth)), -1), p["start"])
    rivals = np.flatnonzero(~truth & (y[owner] >= 0) & ~np.isfinite(p["fallback"]))
    q = owner[rivals]
    x = p["x"]
    base, plus = (cap.Differences(z, y[q], rivals) for z in (x, augmented(x)))
    active = p["active"][owner]
    result = dict(cross_role_aliases=collisions(x[active], truth[active]))
    result["witness"] = witness.seek(p, plus, np.pad(p["seeds"], ((0, 0), (0, 1))))
    # Strict feasibility of all single owners transfers by setting the new slope to zero.
    require(parent["bounds"]["signed"]["feasible"] == len(np.unique(q)), "primary feasibility")
    local = np.isin(np.arange(len(y)), q).astype(np.int8)
    proofs, count = read.search(plus, p, q, local > 0)
    stats = read.summarize(p, plus, q, dict(free=local, signed=local), proofs, count)
    result.update(search=count, bounds=stats["bounds"])
    # The reused search's product residual diagnostic is irrelevant after augmentation.
    for item in stats["conflicts"].values():
        del item["product_breaks"]
    result["conflicts"] = stats["conflicts"]
    print("verified design and augmented proof counts", count, usage.process(), flush=True)
    result["preserve_first"] = protect(p, (base, plus), q, deadline=106)
    return result


def main():
    require(not OUT.exists(), "existing extension")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = run()
    report.update(
        schema="casmi.discovery.rank-capacity-extension.v1",
        allow_promotion=False,
        parent=PARENT,
        source=receipt.file_digest(Path(__file__)),
        usage=usage.process(),
        scope=scope.report(),
    )
    with OUT.open("x") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False)
    print(receipt.file_digest(OUT), report["usage"], report["preserve_first"]["cohorts"]["all"])


if __name__ == "__main__":
    main()
