"""Post-issuance aggregate audit of measured composition and structure decisions."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_early_grade as prior
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_search_chemistry as arms
from scripts.discovery import observed_search_inventory as inventory
from scripts.discovery import observed_search_rank as orders
from scripts.discovery import observed_search_release as model
from scripts.discovery import observed_transfer_grade as metric
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade, system_grade
from scripts.discovery.refit_model_data import require

PIN = "a0865ede1cf68a84c504eb1b13138ad5e497d3d2ec50982d031d2e2ada5df44e"
BASE = {
    "history": "4ed7d99062d07e0ba6f020b355bf41309a3c4e09109ef1beb3cdc0149635ffd1",
    "prospective": "1621171f83996cf0fc839b8fdd105c9915a758cbd3525e8576333e4bfe66d3e9",
}


def formula(r, known):
    """Unrepresented truths are distinct unseen outcomes. No rank credit or fake loss."""
    q, p = r.owner, r.probability
    n = len(known)
    selected = r.group == known[q]
    target = r.active & selected
    likelihood = np.zeros(n)
    likelihood[q[target]] = p[target]
    offered = likelihood > 0
    rankable = offered[q] & r.active
    ahead = rankable & ((p > likelihood[q]) | ((p == likelihood[q]) & (r.group < known[q])))
    rank = np.where(offered, 1 + np.bincount(q[ahead], minlength=n), 0)
    conf = np.zeros(n)
    np.maximum.at(conf, q, p)
    entropy = np.bincount(q[r.active], weights=-p[r.active] * np.log(p[r.active]), minlength=n)
    brier = 1 + np.bincount(q, weights=p * p, minlength=n) - 2 * likelihood
    nll = np.zeros(n)
    nll[offered] = -np.log(likelihood[offered])
    return dict(
        reached=offered,
        visible=~r.unknown,
        removed=np.bincount(q[selected & ~r.active], minlength=n) > 0,
        declared=np.bincount(q[target & r.declared], minlength=n) > 0,
        top1=rank == 1,
        top3=offered & (rank <= 3),
        top5=offered & (rank <= 5),
        top25=offered & (rank <= 25),
        rank=rank,
        nll=nll,
        confidence=conf,
        brier=brier,
        entropy=entropy,
    )


def calibration(row, mask):
    selected = mask & row["reached"]
    confidence = row["confidence"][mask]
    top = row["top1"][mask]
    bins = np.minimum((confidence * 10).astype(np.int64), 9)
    signed = np.bincount(bins, weights=confidence - top, minlength=10)
    result = {
        k: int(row[k][mask].sum())
        for k in ("visible", "declared", "reached", "top1", "top3", "top5", "top25")
    }
    result.update(
        confidence=float(confidence.mean()),
        brier=float(row["brier"][mask].mean()),
        entropy=float(row["entropy"][mask].mean()),
        ece=float(abs(signed).sum() / len(confidence)),
        nll_reached=float(row["nll"][selected].mean()) if selected.any() else None,
    )
    return result


def deltas(family, mask, scores, reference, fields, draws=8192):
    comparisons = [k for k in scores if k != reference]
    block = np.stack(
        [
            np.column_stack(
                [scores[name][k][mask].astype(float) - scores[reference][k][mask] for k in fields]
            )
            for name in comparisons
        ],
        axis=1,
    )
    intervals, simultaneous = round_grade.intervals(family[mask], block, draws=draws)
    return {
        name: {
            k: dict(
                delta=float(block[:, i, j].mean()),
                ci95=intervals[i, j].tolist(),
                simultaneous95=simultaneous[i, j].tolist(),
            )
            for j, k in enumerate(fields)
        }
        for i, name in enumerate(comparisons)
    }


def structure(row, base, mask):
    rescued = mask & (row["rank"] == 1) & (base["rank"] != 1)
    lost = mask & (base["rank"] == 1) & (row["rank"] != 1)
    delta = row["rr"][mask] - base["rr"][mask]
    added = mask & row["match"] & ~base["match"]
    dropped = mask & ~row["match"] & base["match"]
    return dict(
        **{k: float(row[k][mask].mean()) for k in ("rr", "first", "paid", "within", "oracle", "ordered")},
        retained=int(row["match"][mask].sum()),
        added=int(added.sum()),
        dropped=int(dropped.sum()),
        rescued=int(rescued.sum()),
        spoiled=int(lost.sum()),
        gain=float(np.maximum(delta, 0).mean()),
        loss=float(-np.minimum(delta, 0).mean()),
    )


def collect_masks(role, labels, panel):
    masks = dict(labels.cells)
    masks["formula_absent"] = labels.known < 0
    masks["structure_absent"] = ~labels.visible
    masks["structure_offered"] = labels.cells["offered"]
    masks["structure_outside_cone"] = labels.visible & ~labels.cells["offered"]
    if role == "prospective":
        from scripts.discovery import prospective_judge, prospective_masks

        table = prospective_masks.counts(panel.ids, prospective_judge.PIN)
        require(
            np.array_equal(table["n_raw"].to_numpy(), panel.total)
            and np.array_equal(table["n_supported"].to_numpy(), panel.counts),
            "different acquisition support",
        )
        masks.update(
            previously_eligible=table["n_old_usable"].to_numpy() > 0,
            fails_only_ppm=table["failed_only_ppm"].to_numpy().astype(bool),
            fails_before_ppm=table["failed_before_ppm"].to_numpy().astype(bool),
            mixed_ppm=(table["n_in_corpus_20"].to_numpy() > 0)
            & (table["n_in_corpus_20"].to_numpy() < table["n_in_corpus"].to_numpy()),
            dimer=table["n_dimers"].to_numpy() > 0,
            dimer_only=table["n_dimers"].to_numpy() == panel.total,
            unrecognized=panel.counts < panel.total,
            unsupported_only=panel.counts == 0,
        )
    return masks


def observations(panel, native, known):
    return dict(
        one_precursor=panel.precursors == 1,
        multi_precursor=panel.precursors >= 2,
        no_precursor=panel.precursors == 0,
        no_live_group=(panel.counts > 0) & panel.routes.unknown,
        known_not_selected=(known >= 0) & ~native["reached"],
        out_of_window=(known >= 0) & ~native["removed"] & ~native["reached"] & (panel.counts > 0),
        removed_group=native["removed"],
        alternate_only=native["reached"] & ~native["declared"],
        declared=native["declared"],
        represented=native["reached"],
        unrepresented=~native["reached"],
    )


def compare(role, labels, physical, scope, original):
    panel = arms.load(role, scope, inventory.PIN)
    require(np.array_equal(panel.ids, original.ids), "changed roster")
    raw = panel.routes
    rows = {"native": formula(raw, labels.known)}
    adjustments = model.adjustments(role, raw, scope=scope)
    for name, increment in adjustments.items():
        rows[name] = formula(model.update(raw, increment), labels.known)
    masks = collect_masks(role, labels, original)
    masks.update(observations(panel, rows["native"], labels.known))
    details = {}
    for name, mask in masks.items():
        if not mask.any():
            continue
        details[name] = dict(
            n=int(mask.sum()),
            scans=int(panel.total[mask].sum()),
            usable=int(panel.counts[mask].sum()),
            formulas={k: calibration(row, mask) for k, row in rows.items()},
        )
        if scope == "monomer":
            details[name]["structures"] = {
                k: structure(row, physical["full"], mask) for k, row in physical.items()
            }
    sensitivity = {}
    for name in ("all", "one_precursor", "multi_precursor", "train_clear", "previously_eligible"):
        if name not in masks:
            continue
        active = masks[name]
        sensitivity[name] = dict(
            formula=deltas(labels.family, active, rows, "native", ("top1", "top5", "brier")),
            nll=deltas(labels.family, active & rows["native"]["reached"], rows, "native", ("nll",)),
        )
        if scope == "monomer":
            sensitivity[name]["structure"] = deltas(
                labels.family, active, physical, "full", ("rr", "first", "paid")
            )
    out = dict(details=details, sensitivity=sensitivity)
    return out, rows["joint"]


def reference(role, labels, owner_sha, physical):
    path = prior.basis.ROOT / f"{role}_grade.json"
    require(data.digest(path) == BASE[role], "different early grade")
    ref = json.loads(path.read_bytes())
    require(
        ref["orders"] == orders.CONTROL
        and ref["owners"] == owner_sha
        and ref["family"] == data.sha(labels.family),
        "different grade assignment",
    )
    full = ref["details"]["all"]["scores"]["full"]
    require(
        all(
            abs(float(physical[k].mean()) - full[k]) < 1e-12
            for k in ("rr", "first", "paid", "oracle", "within")
        ),
        "changed baseline credit",
    )
    return ref["inference"]["scores"]["exact"]


def grade(role):
    locked, doc = orders.load(PIN)
    require(role in BASE, "grade is available only for the two development panels")
    bank, layout, _, menus = rank.open_all(role, *judge.closure()[role])
    summary = doc["roles"][role]
    original = arms.load(role, "monomer", inventory.PIN)
    require(
        data.sha(original.ids) == summary["owners"]
        and np.array_equal(bank.ids, original.ids)
        and np.array_equal(bank.search.routes.group, original.routes.group),
        "changed physical support",
    )
    labels = judge.labels(bank, layout, menus)
    physical = {
        name: metric.outcome(m, metric.target_slots(m, labels), m.scores) for name, m in locked[role].items()
    }
    earlier = reference(role, labels, summary["owners"], physical["full"])
    report = {}
    joint = {}
    for scope in arms.ARMS if role == "prospective" else ["monomer"]:
        report[scope], joint[scope] = compare(role, labels, physical, scope, original)
    if role == "history":
        selected = {k: labels.cells[k] for k in ("all", "v13_C1C2", "c3")}
        scores = {k: row["rr"] for k, row in physical.items()}
        pairs = tuple((name, "full") for name in model.ARMS)
        report["mixed"] = system_grade.intervals(labels.family, selected, scores, pairs, draws=8192)
    else:
        report["expanded_delta"] = deltas(
            labels.family, labels.cells["all"], joint, "monomer", ("reached", "top1", "top5", "brier")
        )
    return dict(
        role=role,
        code=data.digest(__file__),
        release=PIN,
        control=BASE[role],
        roster=summary["owners"],
        earlier=earlier,
        measurements=report,
        allow_promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=tuple(BASE))
    role = parser.parse_args().role
    path = arms.ROOT / (role + "-grade.json")
    require(not path.exists(), "already graded")
    with usage.Scope() as scope:
        report = grade(role)
        report.update(usage=usage.process(), scope=scope.report())
    with path.open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    print(role, data.digest(path), report["usage"], report["scope"])
    m = report["measurements"]["monomer"]
    print(m["details"]["all"], m["sensitivity"]["all"]["structure"]["joint"])
