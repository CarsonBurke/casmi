"""Independent exposed-only grade for signed joint atom and peak decisions."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from casmi.eval.transfer import checked
from scripts.discovery import atom_menu_inputs as inputs
from scripts.discovery import atom_menu_issue as issue
from scripts.discovery.refit_model_data import digest, require, sha


@dataclass(frozen=True, slots=True, eq=False)
class Reference:
    scores: np.ndarray
    hit: np.ndarray
    family: np.ndarray
    cells: dict
    expected: float
    tie: np.ndarray | None = None
    member: np.ndarray | None = None


def product(menu):
    from scripts.discovery import observed_issue_grade as labels
    from scripts.discovery import observed_search
    from scripts.discovery import writer_balanced_grade as prior

    role = menu.role
    require(role in prior.BASELINE, "unknown product")
    path = inputs.ROOT.parent / "discovery_regate_innovation_20261212" / role / "report.json"
    anchor = json.loads(checked(path, prior.BASELINE[role]).read_bytes())
    search = observed_search.load(role, labels.closure()[role][0])
    source = labels.history if role == "history" else labels.prospective
    family, cells, names, texts, _ = source(search)
    keys = labels.masked_policy.as_keys(names)
    require(
        np.array_equal(menu.owners, search.ids)
        and anchor["scope_owners"] == sha(menu.owners)
        and anchor["family"] == sha(family)
        and anchor["truth"] == sha(keys)
        and anchor["issue"] == inputs.archive.CONTROL
        and not anchor["allow_evaluation"],
        "changed product labels",
    )
    db, _ = prior.issue.inputs.catalogue(role)
    require(
        np.array_equal(db.sid, menu.sid)
        and np.array_equal(db.groups, menu.groups)
        and np.array_equal(db.owners, menu.owners),
        "different product order",
    )
    for field, pin in prior.rank.KEY_TABLES.items():
        checked(prior.rank.catalogue.ISO / (field + ".npy"), pin)
    skeleton = labels.skeletons(texts, workers=labels.grant(), extend=False)
    require(skeleton.all(), "missing skeleton")
    hit, audit = prior.identify(menu.sid, menu.valid, db.shared, skeleton, keys, prior.rank.witnesses)
    require(not audit["empty"], "missing metric witness")
    return Reference(db.prices, hit, family, cells, anchor["prices"]["balanced.D.scalar"])


def historical(menu):
    from scripts.discovery import v13_scalar_audit as archive

    owners, rows, index, loc, shape = inputs.literal(("mk", "score", "member", "written"))
    require(
        np.array_equal(owners, menu.owners)
        and shape == menu.valid.shape
        and np.array_equal(index, menu.sid[loc])
        and not any(rows.null_count().row(0)),
        "changed W1 address",
    )
    panel = archive.align(owners)
    truth = panel["truth_key"].to_numpy().astype("S14")

    def project(array):
        out = np.zeros(shape, array.dtype)
        out[loc] = array
        return out

    scores = project(rows["score"].to_numpy())
    member = project((rows["member"] & ~rows["written"]).to_numpy())
    hit = project(rows["mk"].to_numpy().astype("S14") == truth[loc[0]])
    tie = project(rows["ik14"].rank("dense").to_numpy())
    require(hit.sum() == 792 and np.isfinite(scores).all(), "different W1 release")
    cells = archive.cells(panel)
    family = panel["merged_family"].to_numpy()
    recorded = panel["v13_raw_window"].to_numpy()
    expected = 0.85 * recorded[cells["v13_C1C2"]].mean() + 0.15 * recorded[cells["c3"]].mean()
    ref = Reference(scores, hit, family, cells, expected, tie, member)
    rr = outcomes(ref, menu.groups, scores, menu.valid)["rr"]
    require(np.allclose(rr, recorded, atol=1e-8, rtol=0), "changed literal W1 decisions")
    return ref


def outcomes(ref, groups, score, support):
    """Tie-aware exact catalogue grading, or literal archived lexical order, including empty rows."""
    hit = ref.hit & support
    require((hit.sum(1) <= 1).all(), "ambiguous answer")
    i = np.arange(len(hit))
    slot = hit.argmax(1)
    live = hit.any(1)
    price = score[i, slot, None]
    if ref.tie is None:
        above, equal = metric.place(score, price)
    else:
        above = (score > price) | ((score == price) & (ref.tie < ref.tie[i, slot, None]))
        equal = hit

    def credit(mask):
        n = np.where(live, (mask & above).sum(1), metric.MAX_RANK)
        t = np.where(live, (mask & equal).sum(1) - 1, 0)
        require((t >= 0).all(), "lost truth position")
        return metric.expected_rr(n, t), (n == 0) / (t + 1)

    rr, first = credit(support)
    within, _ = credit(support & (groups == groups[i, slot, None]))
    delta = score[live].astype(np.float64) - price[live]
    loss = np.logaddexp.reduce(np.where(support[live], delta, -np.inf), axis=1)
    return dict(
        rr=rr,
        first=first,
        within=within,
        retained=int(live.sum()),
        nll=float(loss.mean()) if live.any() else None,
    )


def reprice(groups, base, effect, active):
    """Add a logit to eligible choices without moving any source/formula mass."""
    from scripts.discovery.observed_transfer import _groups

    out = base.astype(np.float64, copy=True)
    if not active.any():
        return out
    row, col, start = _groups(np.where(active, groups, -1))
    length = np.diff(np.r_[start, len(row)])
    old = out[row, col]
    raw = old + effect[row, col]
    before = np.logaddexp.reduceat(old, start)
    after = np.logaddexp.reduceat(raw, start)
    moved = raw + np.repeat(before - after, length)
    moved[start[length == 1]] = old[start[length == 1]]
    require(np.allclose(np.logaddexp.reduceat(moved, start), before, atol=1e-10, rtol=0), "shifted mass")
    out[row, col] = moved
    return out


def compare(menu, z, eligible, ref):
    from scripts.discovery import observed_context_grade as common

    require(not ref.hit[~menu.valid].any(), "answer on padding")
    rows, contrasts, support = {}, [], {}

    def add(name, price, ok, control=None):
        rows[name] = outcomes(ref, menu.groups, price, ok)
        if control is not None:
            contrasts.append((name, control))

    add("base", ref.scores, menu.valid)
    subsets = {"all": eligible}
    group = menu.groups
    if ref.member is not None:
        subsets.update(member=eligible & ref.member, generated=eligible & ~ref.member)
        group = 2 * menu.groups + ref.member
    for subset, mask in subsets.items():
        support[subset] = dict(
            owners=int(mask.any(1).sum()), positions=int(mask.sum()), hits=int(ref.hit[mask].sum())
        )
        anchor = subset + ".matched"
        add(anchor, ref.scores, mask)
        for arm in issue.ARMS:
            add(subset + "." + arm, z[arm], mask, anchor)
        contrasts.extend((subset + "." + a, subset + "." + b) for a, b in (("joint", "ion"), ("ion", "atom")))
    for arm in issue.ARMS:
        for slope in (0.25, 1.0):
            fused = reprice(group, ref.scores, slope * z[arm].astype(np.float64), eligible)
            for subset, mask in subsets.items():
                key = f"{subset}.{arm}.{slope:g}"
                add(key, np.where(mask, fused, ref.scores), menu.valid, "base")

    role = "history" if menu.role == "w1" else menu.role
    cells = dict(ref.cells)
    for subset, ok in subsets.items():
        cells[subset + "_answer_eligible"] = (ref.hit & ok).any(1)
    rr = {k: v["rr"] for k, v in rows.items()}
    points, ci = common.intervals(role, ref.family, cells, rr, contrasts)
    require(abs(points["base"] - ref.expected) < 1e-12, "control replay failed")
    weights = np.full(len(ref.family), 1 / len(ref.family))
    if role == "history":
        weights = np.where(cells["c3"], 0.15 / 238, 0.85 / 607)
    summary = {}
    for name, row in rows.items():
        summary[name] = dict(
            retained=row["retained"],
            nll=row["nll"],
            first=float(weights @ row["first"]),
            within=float(weights @ row["within"]),
        )
    strata = {
        k: dict(n=int(cell.sum()), rr={name: float(values[cell].mean()) for name, values in rr.items()})
        for k, cell in cells.items()
        if cell.any()
    }
    print(menu.role, support, points, flush=True)
    return dict(
        points=points, confidence=ci, stats=summary, cells=strata, support=support, family=sha(ref.family)
    )


def grade(run, pin):
    panels = issue.load(run, pin)
    out = {}
    for role, (menu, pred, eligible) in panels.items():
        reference = historical(menu) if role == "w1" else product(menu)
        out[role] = compare(menu, pred, eligible, reference)
    return dict(
        run=run, receipt=pin, program=digest(__file__), reports=out, draws=8192, allow_evaluation=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = grade(args.run, args.pin)
    inputs.archive.publish(issue.directory(args.run) / "grade.json", scope, **report)
