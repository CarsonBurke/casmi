"""Authorized post-issuance read of signed mass and declaration effects."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import chem, usage
from scripts.discovery import observed_context_grade as shared
from scripts.discovery import observed_search_assess as old
from scripts.discovery import observed_search_calibration_diagnostics as diagnostics
from scripts.discovery import observed_search_calibration_grade as previous
from scripts.discovery import observed_search_regime_rank as rank
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "1b05d8102e4ac6776d686cf9802892063704140b52e3fd63e8b3a3368689e6c7"
CONTRASTS = (
    ("signed", "products"),
    ("signed", "declared"),
    ("signed", "even"),
    ("signed", "reflected"),
    ("fixed", "products"),
)


def score(role, labels, early, late):
    base = early["products"]
    after = shared.outcomes(late, base, old.metric.target_slots(base, labels))
    require(
        all(
            np.allclose(row["within"], after["products"]["within"], atol=1e-10, rtol=0)
            for row in after.values()
        ),
        "changed within-formula order",
    )
    before = {
        k: shared.outcomes({k: m.scores}, m, old.metric.target_slots(m, labels))[k] for k, m in early.items()
    }
    comparisons = {
        k: shared.intervals(
            role, labels.family, labels.cells, {arm: row["rr"] for arm, row in v.items()}, CONTRASTS
        )
        for k, v in (("early", before), ("late", after))
    }
    return before, after, comparisons


def responsibilities(positions, branch):
    """Report source-weighted mean responsibilities without assigning true carrier labels."""
    live = positions >= 0
    require((positions[live] < len(branch)).all(), "unknown branch")
    weight = branch[positions[live], 1:]
    require((weight >= 0).all() and (weight.sum(1) <= 1.00001).all(), "invalid prior responsibilities")
    return dict(
        n=int(live.sum()),
        carrier=float(weight[:, 0].sum(dtype=np.float64)),
        isotope=float(weight[:, 1].sum(dtype=np.float64)),
        carrier_majority=int((weight[:, 0] > 0.5).sum()),
        isotope_majority=int((weight[:, 1] > 0.5).sum()),
    )


def chemistry(role, labels, grid, raw):
    routing = raw.routes
    measured = rank.fit.measured
    _, branch, info = measured.load(rank.fit.FULL, role)
    base = old.model.adjustments(role, routing)["products"].astype(float)
    corrections = rank.fit.increments(rank.MODEL, role, routing)
    require(
        data.sha(routing.group) == info["groups"] and np.array_equal(branch[:, 0], corrections["fixed"]),
        "different branch controls",
    )
    positions = diagnostics.anatomy.positions(routing, labels.known)
    states = {"truth": responsibilities(positions, branch)}
    table = {}
    errors = {}
    for arm in rank.ARMS:
        current = old.model.update(routing, base if arm == "products" else base + corrections[arm])
        row = old.formula(current, labels.known)
        require(np.array_equal(row["reached"], positions >= 0), "altered support")
        table[arm] = row
        errors[arm] = diagnostics.confusions(current, labels.known, grid)
        first, _ = diagnostics.anatomy.leaders(current)
        states[arm] = responsibilities(first, branch)
    return table, states, errors


def polarities(observed, adduct, vocabulary):
    positive = np.array([chem.parse_adduct(a).charge > 0 for a in vocabulary])
    owner = np.repeat(np.arange(len(observed)), observed)
    count = np.bincount(owner[positive[adduct]], minlength=len(observed))
    return dict(
        positive_only=(observed > 0) & (count == observed),
        negative_only=(observed > 0) & (count == 0),
        mixed_sign=(count > 0) & (count < observed),
    )


def masks(role, labels, raw, grid, panel, formulas):
    masks = diagnostics.masks(role, labels, raw, grid, panel)
    masks.update(old.observations(panel, formulas["products"], labels.known))
    masks.update(polarities(raw.observed, raw.batch.adduct_id, raw.batch._vocab))
    masses = np.zeros(len(raw.ids))
    known = labels.known >= 0
    masses[known] = grid.mass[labels.known[known]]
    masks["mass550"] = masses > 550
    masks["tims_mass550"] = masks["mass550"] & masks["tims"]
    masks["tims_mass550_clear_novel"] = masks["tims_mass550"] & masks["all_clear_novel"]
    for k in ("positive_only", "negative_only", "mixed_sign"):
        masks["tims_" + k] = masks[k] & masks["tims"]
    return masks


def intervals(labels, rows, before, after, selections):
    joined = {
        k: dict(top1=row["top1"], early=before[k]["rr"], late=after[k]["rr"], nll=row["nll"])
        for k, row in rows.items()
    }
    return {
        name: old.deltas(
            labels.family,
            mask,
            joined,
            "products",
            ("nll",) if name == "represented" else ("top1", "early", "late"),
        )
        for name, mask in selections.items()
        if name
        in (
            "all",
            "represented",
            "tims",
            "tims_mass550",
            "mass550",
            "heavy",
            "all_clear_novel",
            "all_clear_seen",
            "tims_clear_novel",
            "positive_only",
            "negative_only",
            "one_precursor",
            "multi_precursor",
        )
        and mask.sum() >= 20
    }


def assess(role):
    require(role in ("history", "prospective"), "development only")
    early, late, doc = rank.load(PIN, role)
    bank, layout, z, menus = old.rank.open_all(role, *old.judge.closure()[role])
    del z
    raw = bank.search
    panel = old.arms.load(role, "monomer", old.inventory.PIN)
    require(
        data.sha(raw.ids) == doc["roles"][role]["owners"] == data.sha(panel.ids),
        "different physical population",
    )
    labels = old.judge.labels(bank, layout, menus)
    del bank, layout, menus
    grid = rank.fit.measured.observation.obs.catalogue()
    before, after, points = score(role, labels, early, late)
    formulas, states, confusions = chemistry(role, labels, grid, raw)
    selections = masks(role, labels, raw, grid, panel, formulas)
    summaries = {k: previous.cell(m, raw, formulas, before, after) for k, m in selections.items() if m.any()}
    return dict(
        role=role,
        release=PIN,
        model=rank.MODEL,
        code=data.digest(__file__),
        diagnostics=data.digest(diagnostics.__file__),
        summary=data.digest(previous.__file__),
        family=data.sha(labels.family),
        owners=data.sha(raw.ids),
        summaries=summaries,
        branches=states,
        confusions=confusions,
        comparisons=points,
        intervals=intervals(labels, formulas, before, after, selections),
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
        json.dump(doc, f, indent=2, allow_nan=False)
    print(args.role, data.digest(result), doc["usage"], doc["scope"])
    for name, (points, comparison) in doc["comparisons"].items():
        print(name, points, comparison["signed - products"])
