"""Blind batch adaptation of held discovery odds and external development scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

from casmi.eval.replay import require, roster
from casmi.eval.screen import PINS, anchors
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import anchor
from scripts.discovery import anchor_diagnose as audit
from scripts.discovery import incidence_model as model

ROOT = anchor.choice.base


def issue(p, menu, prev, weights, train, held, witnesses, train_event):
    """Query-matched coefficient replay. This function sees only training labels."""
    require(prev["train"] == train.sum() and prev["test"] == held.sum(), "changed fit size")
    require(not np.any(train & held), "held labels in train")
    coef = np.asarray(prev["weights"]["global"])
    g = menu.x["global"] @ coef[:6]
    outside = menu.outside["global"] @ coef[6:]
    odds = np.asarray(weights["discovery"])
    scores, probs = anchor.model.issue(p, g, outside, np.asarray(weights["within"]), odds)
    old, best, _ = anchor.model.source_terms(p, g, outside)
    z = best + p.source @ odds - old
    eligible = np.isfinite(best)
    source, target = train & eligible, held & eligible
    require(train_event.shape == (source.sum(),), "unbound training outcomes")
    if not target.any():
        for arm in model.ARMS:
            scores[arm], probs[arm] = scores["anchor"], probs["anchor"]
        return scores, probs, dict(n=0)
    shifts, info = model.fit_batch(witnesses[source], z[source], train_event, witnesses[target], z[target])
    slots = p.new & held[p.owner]
    for arm, shift in shifts.items():
        adjusted = scores["anchor"].copy()
        adjusted[slots] += shift
        scores[arm] = adjusted
        probs[arm] = probs["anchor"].copy()
        probs[arm][target] = expit(z[target] + shift)
        actual = probs[arm][target].mean()
        expected = np.clip(info["projected"][arm], model.EPS, 1 - model.EPS)
        require(abs(actual - expected) < 1e-10, "incorrect incidence")
    return scores, probs, info


def adapted(p, menu, truth, groups, axis, active, library, fits, archived):
    candidates = (*model.ARMS, "anchor", "redistribute", "tail")
    estimates = {k: np.full(len(truth), np.nan) for k in candidates}
    pred = {k: np.full(len(active), np.nan) for k in (*model.ARMS, "anchor", "global")}
    offered = np.logical_or.reduceat(p.new, p.start)
    event = np.logical_or.reduceat(truth & p.new, p.start)
    witnesses = model.witness(p, menu.x["global"][:, 3])
    batches = {}
    for label in np.unique(axis[active]):
        key = str(label)
        held = active & (axis == label)
        train = active & ~np.isin(groups, groups[held])
        require(not (train & held).any(), "family overlap")
        w = archived["weights"][key]
        require(w["positive"] == int(event[train].sum()), "changed positives")
        scores, probs, info = issue(p, menu, fits[key], w, train, held, witnesses, event[train & offered])
        for k, v in scores.items():
            estimates[k][held[p.owner]] = v[held[p.owner]]
        for k, v in probs.items():
            pred[k][held] = v[held]
        batches[key] = dict(info, actual=int(event[held].sum()), anchor=float(probs["anchor"][held].sum()))
    eligible = active & offered
    calibration = {}
    for arm, prob in pred.items():
        v = prob[eligible]
        summary = anchor.calibration(event[eligible], v)
        if arm in ("anchor", "global"):
            require(archived["calibration"][arm] == summary, "probabilities changed")
        calibration[arm] = dict(summary, split=audit.decompose(event[eligible], v, library[eligible]))
    rr = {}
    for arm, score in estimates.items():
        require(np.isfinite(score[active[p.owner] & ~(p.new & (arm == "tail"))]).all(), "missing estimate")
        values = np.where(np.isfinite(menu.fallback), menu.fallback, score)
        rr[arm] = np.nan_to_num(grouped_rr(menu.start, truth, values), nan=0.0)[active]
    return rr, dict(batches=batches, calibration=calibration)


def population(p, menu, d, truth, groups, folds, library, active, refs, cells, prior, earlier, archive):
    result = {}
    detail = {}
    selected = {k: cells[k][active] for k in anchor.choice.audit.VIEWS}
    new = np.logical_or.reduceat(truth & p.new, p.start)[active]
    for prefix, axis, key, gate in (
        ("transfer_", library, "libraries", "library"),
        ("", folds, "panel", "gate"),
    ):
        fits = prior["fits"][key]
        methods, info = adapted(p, menu, truth, groups, axis, active, library, fits, archive["detail"][key])
        methods.update(anchor.old_scores(menu, d, truth, axis, fits, earlier["fits"][gate], active))
        info["changes"] = {
            k: dict(
                new_rr=float(v[new].sum()),
                existing_rr_cost=float((methods["tail"] - v)[~new].sum()),
                wins=int((v > methods["global"] + 1e-9).sum()),
                losses=int((v < methods["global"] - 1e-9).sum()),
            )
            for k, v in methods.items()
        }
        result.update({prefix + k: v for k, v in methods.items()})
        detail[key] = info
    result.update({k: v[active] for k, v in refs.items()})
    require(len(result) == 35, "different model menu")
    report = anchor.choice.compare(groups[active], selected, result, prior)
    for cell, row in archive["scores"].items():
        for arm, value in row.items():
            require(abs(report["scores"][cell][arm] - value) < 1e-11, f"changed control {cell} {arm}")
    pairs = report["comparisons"]
    report["tested_pairs"] = len(pairs)
    # Trim storage after simultaneous inference over the entire menu.
    report["comparisons"] = {
        label: values
        for label, values in pairs.items()
        if label.split(" - ")[0] in ("excess", "transfer_excess")
        or label.split(" - ")[1]
        in ("global", "transfer_global", "direct", "transfer_direct", "anchor", "transfer_anchor")
    }
    report["detail"] = detail
    return report


def run():
    report = json.loads(checked(ROOT.ROOT / "anchor.json", audit.REPORT).read_bytes())
    checked(Path(anchor.__file__), report["judge"]["sha256"])
    checked(Path(anchor.model.__file__), report["model"]["sha256"])
    prior, earlier = anchor.controls()
    ids, d, keys, menu, p = anchor.build()
    panel, masks = roster(ROOT.DATA)
    frame, qids = anchor.domains._design(ROOT.DATA, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    rows = panel.filter(pl.Series(exact))
    require(rows["uid"].equals(ids), "changed roster")
    groups = frame[qids]["family"].to_numpy()
    library = frame[qids]["library"].to_numpy()
    path = ROOT.DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(path, PINS["panel_meta"]).read_bytes())
    folds = np.array([meta["uid_to_fold"][u] for u in ids])
    y = keys == rows["truth_key"].to_numpy()[d.owner]
    refs = {k: v[exact] for k, v in anchors(ROOT.DATA, panel).items()}
    refs.update(writer=d.judge(y, d.writer)[0], equal=d.judge(y, d.equal)[0])
    cells = {k: v[exact] for k, v in masks.items()}
    result = {}
    for key in ("refit", "full"):
        active = np.ones(len(ids), bool) if key == "full" else ~anchor.choice.audit.exclusion(ids, groups)
        result[key] = population(
            p,
            menu,
            d,
            y[d.retain],
            groups,
            folds,
            library,
            active,
            refs,
            cells,
            prior[key],
            earlier[key],
            report[key],
        )
        print(key, result[key]["comparisons"]["transfer_excess - transfer_global"]["exact"], flush=True)
    return dict(
        **result,
        anchor=audit.REPORT,
        judge=file_digest(Path(__file__)),
        model=file_digest(Path(model.__file__)),
        scope="Development only, conditional on analysis batches, historical fits and prior adaptation.",
        allow_promotion=False,
        usage=process(),
    )


if __name__ == "__main__":
    target = ROOT.ROOT / "incidence.json"
    require(not target.exists(), "already measured")
    result = run()
    with target.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result["usage"])
