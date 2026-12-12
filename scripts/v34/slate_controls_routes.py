"""Does one answer-bearing key explain the mask probe? Post-hoc external judge only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier

from casmi.eval.replay import require, roster
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import Scope, process
from scripts.discovery.arbitrate_sensitivity import exclusion
from scripts.posterior import domains
from scripts.v34 import slate_controls as probe
from scripts.v34 import slate_controls_auc as auc
from scripts.v34 import slate_inputs, slate_prior
from scripts.v34.slate_judge_inputs import panel_folds

INPUTS = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
PRIOR = "e1b477c981dcf444223bc7ff10d2451b9b55b800482afeea90fa260fe2a614d6"
ORIGINAL_CONTROL = "c564e246a23ce1e9e962bcd26ac325f42ae9565d9cfd014a3054ae0a367d5c91"
RESULT = "d93139ad19a7aa46fe74d92608dcd3064a45b52cfdef49137ef0c4f7b007d637"
OUTPUT = probe.OUTPUT.with_name("routes.json")


def counterfactuals(predict, counts, hit):
    """Remove one contribution from each test vector. Average predictions, not inputs."""
    require(
        counts.ndim == 2
        and counts.shape == hit.shape
        and counts.shape[1] == 6
        and (counts >= hit).all()
        and (hit >= 0).all()
        and (hit.sum(1) == 1).all(),
        "require exactly one supported answer",
    )
    owner, category = np.nonzero(counts)
    changed = counts[owner].copy()
    changed[np.arange(len(owner)), category] -= 1
    reduced = np.zeros_like(counts, dtype=float)
    reduced[owner, category] = predict(changed)
    matched = counts * np.repeat(hit.reshape(-1, 3, 2).sum(2), 2, axis=1)
    return dict(
        original=predict(counts),
        answer=(reduced * hit).sum(1),
        same_proposer=(reduced * matched).sum(1) / matched.sum(1),
        uniform=(reduced * counts).sum(1) / counts.sum(1),
    )


def inputs():
    control = json.loads(probe.OUTPUT.read_bytes())
    probe.verify(control, probe.RESULT)
    projection = json.loads(checked(slate_inputs.ROOT / "receipt.json", INPUTS).read_bytes())
    prior = json.loads(checked(slate_prior.ROOT / "receipt.json", PRIOR).read_bytes())
    require(
        control["inputs"]["slots"] == prior["slots"] == projection["slots"]
        and prior["projection"] == INPUTS
        and control["probe"] == probe.MODEL
        and all(control["inputs"][k] == prior["arrays"][k] for k in ("channel", "generated")),
        "wrong prior, projection or classifier",
    )
    with np.load(checked(slate_prior.ROOT / "prior.npz", prior["predictions"]), allow_pickle=False) as f:
        start, channel, generated = f["start"], f["channel"], f["generated"]
    for k, v in (("start", start), ("generated", generated)):
        p = checked(slate_inputs.ROOT / f"{k}.npy", projection["files"][f"{k}.npy"])
        require(np.array_equal(np.load(p, allow_pickle=False), v), "different slate order")
    with np.load(checked(slate_inputs.ROOT / "judge.npz", projection["judge"]), allow_pickle=False) as f:
        truth, target, families = f["truth"], f["masked"], f["family"]
    panel, cells = roster(Path("data"))
    frame, qids = domains._design(Path("data"), panel, cells)
    exact = cells["v13_C1C2"] | cells["c3"]
    ids = panel["uid"].filter(pl.Series(exact))
    require(
        np.array_equal(cells["c3"][exact], target)
        and np.array_equal(frame[qids]["family"].to_numpy(), families)
        and truth.shape == channel.shape == (34615,),
        "wrong external roster",
    )
    library = frame[qids]["library"].to_numpy()
    keep = ~exclusion(ids, families)
    routes = (2 * channel + generated)[:, None] == np.arange(6)
    counts = np.add.reduceat(routes, start, axis=0)[keep]
    hit = np.add.reduceat(routes & truth[:, None], start, axis=0)[keep]
    require(
        counts.sum(0).tolist() == control["refit"]["totals"]["route"] and (hit.sum(1) <= 1).all(),
        "unexpected route or answer counts",
    )
    return counts, hit, target[keep], families[keep], panel_folds(ids)[keep], library[keep], control


def summarize(counts, hit):
    reached = hit.sum(1) > 0
    return dict(
        owners=len(counts),
        misses=int((~reached).sum()),
        answer_counts=hit.sum(0).tolist(),
        mean_on_reached=counts[reached].mean(0).tolist(),
        mean_without_answer=(counts[reached] - hit[reached]).mean(0).tolist(),
    )


def run():
    counts, hit, target, family, fold, library, control = inputs()
    reached = hit.sum(1) > 0
    weights = auc.family_draws(family, probe.DRAWS)
    _, source = np.unique(library, return_inverse=True)
    blocks = np.unique(np.column_stack((source, fold)), axis=0, return_inverse=True)[1]
    cells = {"matched": np.ones(len(reached), bool), **{k: library == v for k, v in probe.SOURCES.items()}}
    result = {"cells": {}}
    for cell, mask in cells.items():
        for label, exposure in (("masked", target), ("member", ~target)):
            part = mask & exposure
            result["cells"][f"{cell}_{label}"] = summarize(counts[part], hit[part])
    for mode, axis, block in (("panel", fold, blocks), ("held_library", source, source)):
        scores = {}
        check = np.full(len(target), np.nan)
        for _, train, test in probe.partitions(family, axis):
            model = HistGradientBoostingClassifier(**probe.MODEL).fit(counts[train], target[train])
            check[test] = model.predict_proba(counts[test])[:, 1]
            active = test & reached
            if not active.any():
                continue
            predicted = counterfactuals(
                lambda x, model=model: model.predict_proba(x)[:, 1], counts[active], hit[active]
            )
            for k, value in predicted.items():
                scores.setdefault(k, np.full(len(target), np.nan))[active] = value
        require(np.array_equal(check[reached], scores["original"][reached]), "missing test owners")
        unchanged = auc.compare(target, block, {"route": check}, weights, contrast=None)
        expected = control["refit"][mode]["matched"]["auc"]["route"]
        require(unchanged["auc"]["route"] == expected, "mismatched primary classifier")
        result[mode] = {}
        for cell, mask in cells.items():
            valid = mask & reached
            values = {k: v[valid] for k, v in scores.items()}
            result[mode][cell] = auc.compare(
                target[valid], block[valid], values, weights[valid], contrast=("answer", "same_proposer")
            )
    return dict(
        **result,
        purpose="Judge-only, conditional on support and original classifier fits",
        references=dict(projection=INPUTS, prior=PRIOR, control=ORIGINAL_CONTROL),
        code=file_digest(Path(__file__)),
        allow_promotion=False,
    )


if __name__ == "__main__":
    with Scope() as scope:
        report = run()
    report.update(scope=scope.report(), process=process())
    probe.record(OUTPUT, report, RESULT)
    print(report["panel"]["matched"], report["process"])
