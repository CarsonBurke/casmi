"""Adjudicate the three sealed carrier policies. The visible test has no outcome route."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import metric, usage
from scripts.discovery import observed_issue as base
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_transfer as core
from scripts.discovery import observed_transfer_issue as issue
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_issue, round_grade, system_grade
from scripts.discovery.refit_model_data import require

PIN = "834d4d63f0b76ab0f2da8f3ef2705b71235da2032e0a43c87a45de34962f8891"
REFERENCE = {
    "history": "e1f3ac96ca7918710a2ff3e006b4e673944c21d7bd5e9efd385edcf9fa947d7d",
    "prospective": "aff406f97b0dde4fc3bb5de16c51ed3a06800c7847565c2ee7e668adc0543547",
}
TRANSPORTS = ("preserve", "cross")
PRIMARY = "evidence.joint.preserve"


def comparisons():
    pairs = []
    for name in rank.POLICIES:
        for arm in core.ARMS:
            x = f"{name}.{arm}"
            pairs += [(x + ".preserve", name), (x + ".cross", name), (x + ".cross", x + ".preserve")]
        for method in TRANSPORTS:
            pairs += [
                (f"{name}.joint.{method}", f"{name}.{arm}.{method}") for arm in ("transfer", "provenance")
            ]
    for other in ("native", "conditional"):
        pairs.append(("evidence", other))
        pairs += [(f"evidence.joint.{method}", f"{other}.joint.{method}") for method in TRANSPORTS]
    return tuple(pairs)


def verify(menus, scores, doc):
    """Anchor every column to a fresh opening of the signed physical menu."""
    require(
        tuple(menus) == tuple(scores) == rank.POLICIES and issue.reports(menus, scores) == doc["orders"],
        "different base ordering or candidate decisions",
    )
    inputs = core.union(menus)
    seen = np.zeros((len(core.ARMS), len(inputs.graph)), np.float32)
    for i, p in enumerate(rank.POLICIES):
        m = menus[p]
        actual = scores[p]
        rebuilt = core.transport(m, actual.delta)
        require(
            doc["owners"] == data.sha(m.ids)
            and np.array_equal(rebuilt.preserve, actual.preserve)
            and np.array_equal(rebuilt.cross, actual.cross)
            and actual.arms == core.ARMS,
            "changed release, formula mass or owner axis",
        )
        seen[:, inputs.index[i][m.valid]] = actual.delta[:, m.valid]
    for i, p in enumerate(rank.POLICIES):
        ok = menus[p].valid
        require(
            np.array_equal(seen[:, inputs.index[i][ok]], scores[p].delta[:, ok]),
            "inconsistent physical correction across policies",
        )


def target_slots(m, labels):
    """At most one representative may cover a key, including aliases on other formulas."""
    n, k = m.sid.shape
    require(len(labels.offered) == n, "changed labels")
    target = np.full(n, k)
    for i, keys in enumerate(labels.offered):
        require((keys >= 0).all(), "padding as answer")
        hits = np.flatnonzero(np.isin(m.sid[i], keys))
        require(len(hits) <= 1, "more than one answer representative")
        if len(hits):
            pos = hits[0]
            at = np.flatnonzero(keys == m.sid[i, pos])
            require(
                len(at) == 1
                and labels.groups[i][at[0]] == m.groups[i, pos]
                and labels.positions[i][at[0]] == m.positions[i, pos],
                "changed answer address",
            )
            target[i] = pos
    return target


def outcome(m, target, scores):
    """The retained matched representative defines the within-inventory comparison."""
    n, k = m.sid.shape
    row = np.arange(n)
    hit = target < k
    slot = np.minimum(target, k - 1)
    ok = m.sid >= 0
    require(
        scores.shape == ok.shape
        and (target >= 0).all()
        and (target <= k).all()
        and ok[row[hit], slot[hit]].all()
        and np.isfinite(scores).all()
        and not scores[~ok].any(),
        "invalid rank inputs",
    )
    live = ok & hit[:, None]
    price = scores[row, slot, None]
    group = m.groups == m.groups[row, slot, None]
    above, tied = metric.place(scores, price)

    def credit(mask):
        better = np.where(hit, (above & mask).sum(1), metric.MAX_RANK)
        equal = np.where(hit, (tied & mask).sum(1) - 1, 0)
        require((equal >= 0).all(), "lost own answer")
        return round_grade.frozen.credit(better, equal)

    rr, first, paid = credit(live).T
    within = credit(live & group)[:, 0]
    before = ((scores > price) | ((scores == price) & (np.arange(k) < slot[:, None]))) & live
    order = np.where(hit, 1 + before.sum(1), 0)
    ordered = hit & (order <= metric.MAX_RANK)
    legal = np.divide(1.0, order, out=np.zeros(n), where=ordered)
    # Pure ordering oracle. Place the answer at its best existing group price.
    best = np.max(scores, where=live & group, initial=-np.inf, axis=1)
    above, tied = metric.place(scores, best[:, None])
    oracle = credit(live)[:, 0]
    top = np.where(ok, scores, -np.inf).argmax(1)
    require(np.all(rr <= within + 1e-12), "cross-inventory displacement went negative")
    return dict(
        rr=rr,
        first=first,
        paid=paid,
        within=within,
        oracle=oracle,
        ordered=legal,
        rank=order,
        top=top,
        match=hit,
        correct_group=hit & group[row, top],
        competitors=hit & ((live & group).sum(1) > 1),
    )


def opening(role, menus, labels, rank_work, report):
    doc = json.loads(rel_issue._read(base.ROOT / role / "grade.json", REFERENCE[role], 16 << 20))
    require(
        doc["role"] == role
        and doc["owner_axis"] == report["owners"]
        and doc["issuer"] == data.digest(judge.__file__)
        and doc["truth"] == data.sha(labels.truth_key)
        and doc["families"] == data.sha(labels.family)
        and doc["allow_promotion"] is False,
        "failed independent base opening",
    )
    expected = doc["report"]["details"]["all"]
    for name in menus:
        require(
            abs(expected["orders"][name]["expected_rr"] - rank_work[0][name].mean()) < 1e-12,
            "different base grade",
        )
    return expected


def grade(menus, scores, labels, reference):
    rows = {}
    cells = dict(labels.cells)
    for policy, m in menus.items():
        target = target_slots(m, labels)
        rows[policy] = native = outcome(m, target, m.scores)
        require(
            np.array_equal(native["rr"], reference[0][policy])
            and np.array_equal(native["rank"], reference[1][policy]),
            "base reciprocal rank or exact tie mismatch",
        )
        if policy == "evidence":
            cells.update(
                evidence_reached=native["match"],
                evidence_with_competitor=native["competitors"],
                evidence_only_at_group=native["match"] & ~native["competitors"],
                evidence_wrong_group=native["match"] & ~native["correct_group"],
                evidence_exact_group=native["match"]
                & (m.groups[np.arange(len(target)), np.minimum(target, m.sid.shape[1] - 1)] == labels.known),
            )
        for method in TRANSPORTS:
            for arm, z in zip(core.ARMS, getattr(scores[policy], method), strict=True):
                rows[f"{policy}.{arm}.{method}"] = outcome(m, target, z)
    return rows, cells


def summarize(rows, use):
    report = {}
    for name, s in rows.items():
        baseline = rows[name.split(".")[0]]
        delta = s["rr"] - baseline["rr"]
        result = {k: float(s[k][use].mean()) for k in ("rr", "first", "paid", "ordered", "within", "oracle")}
        result.update(
            retained=int(s["match"][use].sum()),
            competing=int(s["competitors"][use].sum()),
            first_formula=int(s["correct_group"][use].sum()),
            gain=float(np.maximum(delta[use], 0).mean()),
            cost=float(np.maximum(-delta[use], 0).mean()),
            wins=int((delta[use] > 0).sum()),
            losses=int((delta[use] < 0).sum()),
            spoiled=int(((s["rank"] != 1) & (baseline["rank"] == 1))[use].sum()),
            rescued=int(((s["rank"] == 1) & (baseline["rank"] != 1))[use].sum()),
        )
        report[name] = result
    return dict(n=int(use.sum()), scores=report)


def inference(role, family, rows, cells):
    pairs = comparisons()
    rr = {k: v["rr"] for k, v in rows.items()}
    if role == "history":

        def mix(mask):
            axes = {key: cells[key][mask] for key in ("all", "v13_C1C2", "c3")}
            return system_grade.intervals(family[mask], axes, {k: x[mask] for k, x in rr.items()}, pairs)

        return dict(all=mix(cells["all"]), outside=mix(cells["outside"]))
    require(role == "prospective", "no test outcomes")
    matrix = np.column_stack([rr[a] - rr[b] for a, b in pairs])
    out = {}
    for key, mask in cells.items():
        if mask.sum() < 20:
            continue
        delta = matrix[mask]
        ci, limits = round_grade.intervals(family[mask], delta[..., None], draws=8192)
        out[key] = {
            f"{a} - {b}": dict(
                delta=float(delta[:, i].mean()), ci95=ci[i, 0].tolist(), simultaneous95=limits[i, 0].tolist()
            )
            for i, (a, b) in enumerate(pairs)
        }
    return out


def run(role):
    require(role in REFERENCE, "no visible test judge")
    scores, doc = issue.load(PIN)
    bank, layout, z, menus = rank.open_all(role, *judge.closure()[role])
    release = doc["reports"][role]
    verify(menus, scores[role], release)
    labels = judge.labels(bank, layout, menus)
    reference = judge.compute(layout, z, menus, labels)
    controls = opening(role, menus, labels, reference, release)
    rows, cells = grade(menus, scores[role], labels, reference)
    report = dict(
        role=role,
        fit=issue.FIT,
        scores=PIN,
        base=REFERENCE[role],
        script=data.digest(__file__),
        family=data.sha(labels.family),
        owners=release["owners"],
        simultaneous=len(comparisons()),
        draws=8192,
        controls=controls,
        details={k: summarize(rows, v) for k, v in cells.items() if v.any()},
        inference=inference(role, labels.family, rows, cells),
        allow_promotion=False,
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=tuple(REFERENCE))
    name = p.parse_args().role
    with usage.Scope() as scope:
        result = run(name)
    result.update(usage=usage.process(), scope=scope.report())
    path = issue.ROOT.parent / f"{name}_grade.json"
    with path.open("x") as handle:
        json.dump(result, handle, allow_nan=False, indent=2)
    print(name, data.digest(path), result["usage"], result["scope"])
    print([(k, v["rr"]) for k, v in result["details"]["all"]["scores"].items()])
    cell = result["inference"]["all"]
    print(
        cell["contrasts"][f"{PRIMARY} - evidence"]["exact"]
        if name == "history"
        else cell[f"{PRIMARY} - evidence"]
    )
