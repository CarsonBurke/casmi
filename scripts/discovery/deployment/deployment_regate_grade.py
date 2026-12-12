"""Open exposed controls after joint re-gating and fixed physical prices have been sealed."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from scripts.discovery import (
    deployment_regate as gate,
)
from scripts.discovery import (
    deployment_regate_issue as issue,
)
from scripts.discovery import (
    deployment_repeat_grade as baseline,
)
from scripts.discovery import (
    observed_event_grade as judge,
)
from scripts.discovery import (
    path_gradient as pg,
)
from scripts.discovery import (
    products_opportunity_grade as publication,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery import (
    rel_issue,
)
from scripts.discovery.refit_model_data import require

ORIGINAL = {
    "history": "c3781448969be11c455202b808a41158c9f6c524e5cbd954094e594b2046410b",
    "prospective": "de9e3f6c62accbc8fa148dbe6af225b54572b1dd2babb0e04c0ece9ce69c7f9f",
}
PRIMARY = "mixed.orders.products - structure.orders.products"


def attach(role, pin):
    require(role in ORIGINAL, "exposed diagnostics only")
    released, doc = issue.load(pin)
    owner = doc["reports"][role]["owners"]
    old = gate.physical.train.ROOT / role / "report.json"
    anchor = json.loads(rel_issue._read(old, ORIGINAL[role], 4 << 20))
    require(
        anchor["owners"] == owner and anchor["issue"] == gate.PHYSICAL and anchor["fit"] == gate.FIT,
        "different physical controls",
    )
    bank, layout, z, raw = judge.rank.open_all(role, *judge.judge.closure()[role])
    require(data.sha(bank.ids) == owner, "wrong measurement order")
    del z
    labels = judge.judge.labels(bank, layout, raw)
    require(
        anchor["truth"] == data.sha(labels.truth_key) and anchor["family"] == data.sha(labels.family),
        "different exposed answers",
    )
    return released[role], doc, labels, anchor


def bounds(menu, slot, indices, delta):
    """Exact attainable RR interval, holding old costs on shared positions fixed.

    Unavailable movements have no assigned score. A newly reached answer
    can rank anywhere among its issued rivals. Old answers compete against
    known positions and receive all unknown candidates above or below.
    """
    n, width = menu.sid.shape
    known = indices >= 0
    require(
        indices.shape == delta.shape == menu.sid.shape
        and indices.dtype.kind == "i"
        and slot.shape == (n,)
        and np.all((slot >= 0) & (slot <= width))
        and np.all((indices >= -1) & (indices < width))
        and not np.any(known & ~menu.valid),
        "invalid shared-cost axis",
    )
    row = np.arange(n)
    live = slot < width
    at = np.minimum(slot, width - 1)
    require(menu.valid[live, slot[live]].all(), "missing target")
    new = live & ~known[row, at]
    old = live & known[row, at]
    lo = np.zeros(n)
    hi = np.zeros(n)
    hi[new] = 1.0
    count = menu.valid[new].sum(1)
    lo[new] = np.where(count <= metric.MAX_RANK, 1.0 / count, 0.0)
    price = np.full(menu.sid.shape, -np.inf)
    i, j = np.nonzero(known)
    price[i, j] = menu.scores[i, j] + delta[i, indices[i, j]]
    above, tied = metric.place(price[old], price[old, slot[old], None])
    better = above.sum(1)
    equal = tied.sum(1) - 1
    unknown = (menu.valid[old] & ~known[old]).sum(1)
    require((equal >= 0).all(), "lost known answer")
    lo[old] = metric.expected_rr(better + unknown, equal)
    hi[old] = metric.expected_rr(better, equal)
    require((lo <= hi).all(), "invalid rank bounds")
    return np.column_stack([lo, hi])


def cost(g, truth, score, term, integrated=None):
    """Formula and structure NLL. Vary only beta in anchor + beta*term.

    For the integrated head the marginal formula mass depends on beta via
    its own posterior. The conditional structure probabilities stay native.
    """
    p = pg.probabilities(g, score)
    loss = pg.loss(p, truth)
    if term is None:
        return loss, None
    z = term[g.pos].astype(np.float64)[:, None]

    def slope(q):
        return pg.pressure(pg.moments(g, q, z), truth)[:, 0]

    derivative = slope(p)
    if integrated is not None:
        q = pg.probabilities(g, integrated)
        require(
            np.allclose(pg.loss(q, truth)[:, 0], loss[:, 0], atol=1e-10, rtol=0), "different integrated mass"
        )
        derivative[:, 0] = slope(q)[:, 0]
        derivative[:, 2] = derivative[:, 0] + derivative[:, 1]
    return loss, derivative


def describe(rows, reference, truth, nll, slope, mask, offered):
    """Report every missing owner, conditioning only the explicit likelihood terms."""
    match = rows["match"]
    old = reference["match"]
    added = mask & match & ~old
    lost = mask & old & ~match
    both = mask & match & old
    require(not ((match | old) & ~offered).any(), "retained outside the offered bank")
    delta = rows["rr"] - reference["rr"]
    reached = mask[truth.rows]
    n = int(mask.sum())
    mean = float(delta[mask].mean())
    parts = np.array([delta[v].sum() for v in (added, lost, both)]) / n
    require(abs(mean - parts.sum()) < 1e-12, "unaccounted rank change")
    return dict(
        n=n,
        available=int(reached.sum()),
        added=int(added.sum()),
        lost=int(lost.sum()),
        common=int(both.sum()),
        pruned_both=int((mask & offered & ~match & ~old).sum()),
        not_offered=int((mask & ~offered).sum()),
        rr=float(rows["rr"][mask].mean()),
        delta=mean,
        parts=parts.tolist(),
        first=float(rows["first"][mask].mean()),
        paid=float(rows["paid"][mask].mean()),
        within=float(rows["within"][mask].mean()),
        oracle=float(rows["oracle"][mask].mean()),
        loss=nll[reached].mean(0).tolist() if reached.any() else None,
        derivative=slope[reached].mean(0).tolist() if slope is not None and reached.any() else None,
    )


def combine(role, labels, values):
    if role == "history":
        return 0.85 * values[labels.cells["v13_C1C2"]].mean(0) + 0.15 * values[labels.cells["c3"]].mean(0)
    require(role == "prospective", "unassigned population")
    return values.mean(0)


def channels(g, truth, score, menu, coefficient, masks):
    """Local pressure of each native contraction with the chemistry and all other prices fixed."""
    probability = pg.probabilities(g, score)
    fp, latent = (v[g.pos].astype(float) for v in menu.contractions)
    native = menu.native[g.pos].astype(float)
    directions = np.column_stack([fp, latent, native - fp - latent, native]) * coefficient
    gradient = pg.pressure(pg.moments(g, probability, directions), truth)
    require(
        np.allclose(gradient[:, :3].sum(1), gradient[:, 3], atol=1e-10, rtol=0),
        "inverse components do not recover native score pressure",
    )
    return {
        k: gradient[mask[truth.rows]].mean(0).tolist() for k, mask in masks.items() if mask[truth.rows].any()
    }


def estimands(view, labels, coeff):
    orders, fixed = view
    for name, m in orders.items():
        slot = judge.grade.target_slots(m, labels)
        g = pg.geometry(m.groups)
        truth = pg.answers(g, slot)
        if name == "conditional":
            # Native logits also appear inside its full untruncated normalizer.
            term = None
        else:
            scale = coeff["joint"] if name in fixed else 1.0
            term = m.native.astype(float) * scale
        yield "orders." + name, m, slot, g, truth, m.scores, term, None
    for policy, frame in fixed.items():
        m, base, response = frame
        slot = judge.grade.target_slots(m, labels)
        g = pg.geometry(m.groups)
        truth = pg.answers(g, slot)
        terms = {k: m.native.astype(float) * coeff[k] for k in gate.OFFSETS}
        for key, score in gate.fixed_prices(frame):
            offset, *rest = key.split(".")
            marginal = None
            if rest[-1] == "integrated":
                change = response[gate.physical.READERS.index(rest[0])]
                marginal = base[offset] + change[0] + change[1]
            yield f"fixed.{policy}.{key}", m, slot, g, truth, score, terms[offset], marginal


def evaluate(role, views, labels):
    coeff = gate.coefficients()
    groups = baseline.strata(labels)
    rr = {}
    results = {}
    original = {}
    partial = {}
    local = {}
    for arm, view in views.items():
        bounds_by_policy = {}
        for key, m, slot, g, truth, score, term, marginal in estimands(view, labels, coeff):
            name = f"{arm}.{key}"
            row = judge.grade.outcome(m, slot, score)
            if arm == issue.ORIGINAL:
                original[key] = row
            nll, derivative = cost(g, truth, score, term, marginal)
            results[name] = {
                k: describe(row, original[key], truth, nll, derivative, mask, labels.cells["offered"])
                for k, mask in groups.items()
            }
            rr[name] = row["rr"]
            if key.startswith("fixed.products.") and key.endswith((".base", ".mixed.native")):
                local[name] = channels(g, truth, score, m, coeff[key.split(".")[2]], groups)
            if key.startswith("orders.") and key.split(".")[1] in view[1]:
                policy = key.split(".")[1]
                old, _, responses = view[1][policy]
                pos = gate.overlap(old, m)
                bounds_by_policy[policy] = {}
                for reader, delta in zip(gate.physical.READERS, responses, strict=True):
                    interval = bounds(m, slot, pos, delta[0])
                    bounds_by_policy[policy][reader] = combine(role, labels, interval).tolist()
        partial[arm] = bounds_by_policy
    return rr, results, partial, local


def run(role, pin, scope):
    views, doc, labels, anchor = attach(role, pin)
    rr, descriptions, partial, local = evaluate(role, views, labels)
    keys = [k.removeprefix(issue.ORIGINAL + ".") for k in rr if k.startswith(issue.ORIGINAL + ".")]
    pairs = [
        (f"{a}.{k}", f"{b}.{k}")
        for k in keys
        for a, b in (("mixed", "structure"), ("balanced", "structure"), ("balanced", "mixed"))
    ]
    points, bands = judge.common.intervals(role, labels.family, labels.cells, rr, pairs)
    old = {k: rr[f"{issue.ORIGINAL}.orders.{k}"] for k in gate.rank.POLICIES}
    judge.grade.opening(role, old, labels, (old,), anchor)
    for policy in gate.physical.inputs.POLICIES:
        require(
            abs(points[f"structure.orders.{policy}"] - anchor["prices"][policy + ".joint.base"]) < 1e-12,
            "new gate control",
        )
        for reader in gate.physical.READERS:
            lo, hi = partial[issue.ORIGINAL][policy][reader]
            point = points[f"structure.fixed.{policy}.joint.{reader}.native"]
            require(max(abs(lo - point), abs(hi - point)) < 1e-12, "baseline bound did not collapse")
    for key in keys:
        if key.startswith("fixed."):
            ref = anchor["prices"][key.removeprefix("fixed.")]
            require(abs(points[issue.ORIGINAL + "." + key] - ref) < 1e-12, "changed fixed response")
    result = dict(
        prices=points,
        primary=bands[PRIMARY],
        contrasts=bands,
        partial=partial,
        channel_derivatives=local,
        derivative_terms=["fingerprint", "learned", "reduction", "native"],
        summary=descriptions,
        support={k: x["support"] for k, x in doc["reports"][role]["models"].items()},
        issuer=pin,
        upstream=doc["binding"]["upstream"],
        grader=data.digest(__file__),
        original=ORIGINAL[role],
        truth=anchor["truth"],
        family=anchor["family"],
        owners=anchor["owners"],
        draws=8192,
        loss_terms=["formula", "structure", "sum"],
        parts=["newly_retained", "displaced", "common"],
        caution="Production only. Exposed, with possible additional contacts. No scores for new physical work.",
        deployment_only=True,
        allow_evaluation=False,
    )
    print("Primary", result["primary"], flush=True)
    publication.publish(gate.ROOT / role, role, scope, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=gate.ROLES)
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as usage_scope, threadpool_limits(limits=1):
        run(args.role, args.pin, usage_scope)
