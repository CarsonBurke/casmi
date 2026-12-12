"""Evaluate both pre-registered calibration interventions after all rankings are signed."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_context_grade as shared
from scripts.discovery import observed_search_assess as old
from scripts.discovery import observed_search_calibration_diagnostics as diagnostics
from scripts.discovery import observed_search_calibration_rank as rank
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "62a19b0cd188ef9a20e31a7b0d8b80d11944ee30f749b99d8c1320851c9e28eb"
CONTRASTS = (
    ("closure", "products"),
    ("closure", "reverse"),
    ("closure", "bounded"),
    ("closure", "drift"),
    ("drift", "chno"),
    ("bounded", "unbounded"),
)


def read(role, labels, early, late):
    menu = early["products"]
    control = old.metric.target_slots(menu, labels)
    scores = shared.outcomes(late, menu, control)
    for name, row in scores.items():
        require(
            np.allclose(row["within"], scores["products"]["within"], atol=1e-10, rtol=0),
            "changed within-formula rank",
        )
    outputs = {}
    for k, m in early.items():
        at = old.metric.target_slots(m, labels)
        outputs[k] = shared.outcomes({k: m.scores}, m, at)[k]
    series = {
        k: {name: r["rr"] for name, r in results.items()}
        for k, results in (("early", outputs), ("late", scores))
    }
    return (
        outputs,
        scores,
        {k: shared.intervals(role, labels.family, labels.cells, v, CONTRASTS) for k, v in series.items()},
    )


def compare(role, pin, routes, labels, grid):
    base = old.model.adjustments(role, routes)["products"].astype(float)
    corrections = rank.fit.increments(pin, role, routes)
    summaries = {}
    effects = {}
    for name in rank.ARMS:
        increment = base if name == "products" else base + corrections[name]
        current = old.model.update(routes, increment)
        summaries[name] = old.formula(current, labels.known)
        effects[name] = diagnostics.confusions(current, labels.known, grid)
    return summaries, effects


def cell(selection, batch, rows, early, late):
    def outputs(group):
        out = {}
        for name, values in group.items():
            present = selection & values["match"]
            item = old.structure(values, group["products"], selection)
            item["nll"] = float(values["nll"][present].mean()) if present.any() else None
            out[name] = item
        return out

    return dict(
        n=int(selection.sum()),
        scans=int(batch.observed[selection].sum()),
        formulas={name: old.calibration(v, selection) for name, v in rows.items()},
        early=outputs(early),
        late=outputs(late),
    )


def assess(role):
    require(role in ("history", "prospective"), "development only")
    early, late, doc = rank.load(PIN, role)
    model = doc["binding"]["model"]
    head = rank.fit.load(model)
    _, diag, meta = rank.fit.response.load(head["projection"], role)
    bank, layout, z, menus = old.rank.open_all(role, *old.judge.closure()[role])
    del z
    raw = bank.search
    panel = old.arms.load(role, "monomer", old.inventory.PIN)
    require(
        data.sha(raw.ids) == doc["roles"][role]["owners"] == data.sha(panel.ids)
        and data.sha(raw.routes.group) == meta["axes"]["groups"]
        and data.sha(raw.observed) == meta["axes"]["scans"],
        "mismatched physical census",
    )
    labels = old.judge.labels(bank, layout, menus)
    del bank, layout, menus
    grid = rank.fit.response.pilot.obs.catalogue()
    gate, final, points = read(role, labels, early, late)
    formulas, confusions = compare(role, model, raw.routes, labels, grid)
    masks = diagnostics.masks(role, labels, raw, grid, panel)
    masks.update(old.observations(panel, formulas["products"], labels.known))
    focus = {
        k: masks[k]
        for k in (
            "all",
            "multi_precursor",
            "one_precursor",
            "heavy",
            "tims",
            "tims_heavy",
            "all_clear",
            "all_clear_novel",
            "all_clear_seen",
        )
        if masks[k].any()
    }
    physical = diagnostics.diagnostics(raw, raw.batch, grid, labels.known, diag, focus)
    summaries = {name: cell(mask, raw, formulas, gate, final) for name, mask in masks.items() if mask.any()}
    intervals = {}
    for name, mask in focus.items():
        joined = {
            arm: dict(top1=row["top1"], gate=gate[arm]["rr"], late=final[arm]["rr"])
            for arm, row in formulas.items()
        }
        if mask.sum() >= 20:
            intervals[name] = old.deltas(labels.family, mask, joined, "products", ("top1", "gate", "late"))
    return dict(
        role=role,
        release=PIN,
        code=data.digest(__file__),
        diagnostics=data.digest(diagnostics.__file__),
        family=data.sha(labels.family),
        owners=data.sha(raw.ids),
        summaries=summaries,
        measures=physical,
        confusions=confusions,
        comparisons=points,
        intervals=intervals,
        allow_promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=("history", "prospective"))
    args = parser.parse_args()
    with usage.Scope() as job:
        doc = assess(args.role)
        doc.update(usage=usage.process(), scope=job.report())
    result = rank.ROOT.parent / (args.role + "-grade.json")
    with result.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)
    print(args.role, data.digest(result), doc["usage"], doc["scope"])
    for name, (points, comparisons) in doc["comparisons"].items():
        print(name, points, comparisons["closure - products"])
