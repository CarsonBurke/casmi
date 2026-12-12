"""Judge discovery insertion and historical controls on identical development rosters."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

from casmi.eval.replay import require, roster
from casmi.eval.screen import PINS, anchors
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import anchor_model as model
from scripts.discovery import choice
from scripts.discovery import choice_attribution as history
from scripts.posterior import domains, selection


def controls():
    prior = json.loads(checked(choice.base.ROOT / "choice.json", history.PRIMARY).read_bytes())
    checked(Path(choice.__file__), prior["judge"]["sha256"])
    for module, pin in zip(
        (choice.choice_model, choice.choice_inputs, choice.choice_observations), prior["sources"], strict=True
    ):
        checked(Path(module.__file__), pin["sha256"])
    earlier = json.loads(checked(choice.base.ROOT / "arbiter_sensitivity.json", choice.CONTROL).read_bytes())
    return prior, earlier


def build():
    ids, d, keys, tab, _ = choice.choice_inputs.inputs()
    with np.load(checked(choice.choice_observations.TARGET, choice.OBSERVED), allow_pickle=False) as f:
        obs = dict(f)
    require(
        obs["slots"].item() == choice.choice_observations.slot_hash(tab["uid"], keys[d.retain]),
        "changed evidence",
    )
    physical = tab.select("log_p_ppm", "log_p_iso", "log_L_E").to_numpy()
    menu = choice.choice_model.menus(d, physical, obs)
    return ids, d, keys, menu, model.Proposals.build(menu, obs["direct"])


def calibration(event, prob):
    require(
        event.any() and (~event).any() and (prob >= 0).all() and (prob <= 1).all(), "invalid calibration set"
    )
    n = event.sum()
    auc = (rankdata(prob)[event].sum() - n * (n + 1) / 2) / (n * (len(event) - n))
    order = np.argsort(-prob)
    ends = np.r_[np.flatnonzero(np.diff(prob[order])), len(event) - 1]
    hits = np.cumsum(event[order])[ends]
    ap = (np.diff(np.r_[0, hits]) * hits / (ends + 1)).sum() / n
    return dict(
        n=int(len(event)),
        positive=int(n),
        expected=float(prob.sum()),
        auc=float(auc),
        average_precision=float(ap),
        brier=float(np.mean((event - prob) ** 2)),
        log_loss=float(-np.log(np.maximum(1e-15, np.where(event, prob, 1 - prob))).mean()),
    )


def compare_counts(family, cells, values):
    _, group = np.unique(family, return_inverse=True)
    draws, _ = selection._resample(selection._group_sums(group, cells, values), 8192)
    return {
        name: {
            part: dict(delta=float(v[0, j]), ci95=np.quantile(v[1:, j], [0.025, 0.975]).tolist())
            for j, part in enumerate(("writer_only", "existing"))
        }
        for name, v in draws.items()
    }


def new_scores(menu, p, truth, active, groups, axis, history_fits):
    estimates = {k: np.full(len(truth), np.nan) for k in ("anchor", "redistribute", "tail")}
    probabilities = {k: np.full(len(active), np.nan) for k in ("global", "anchor")}
    coefficients = {}
    for label in np.unique(axis[active]):
        held = active & (axis == label)
        train = active & ~np.isin(groups, groups[held])
        require(train.any() and not (train & held).any(), "bad partition")
        prev = history_fits[str(label)]
        require(prev["train"] == train.sum() and prev["test"] == held.sum(), "changed training support")
        w = np.asarray(prev["weights"]["global"])
        g = menu.x["global"] @ w[:6]
        outside = menu.outside["global"] @ w[6:]
        beta, odds = model.fit(p, g, outside, train, truth & train[p.owner])
        scores, probs = model.issue(p, g, outside, beta, odds)
        coefficients[str(label)] = {
            "within": beta.tolist(),
            "discovery": odds.tolist(),
            "positive": int((truth & p.new & train[p.owner]).sum()),
        }
        for name, v in scores.items():
            estimates[name][held[p.owner]] = v[held[p.owner]]
        for name, v in probs.items():
            probabilities[name][held] = v[held]
    eligible = active & np.logical_or.reduceat(p.new, p.start)
    event = np.logical_or.reduceat(truth & p.new, p.start)
    assess = {k: calibration(event[eligible], v[eligible]) for k, v in probabilities.items()}
    rr = {}
    for name, v in estimates.items():
        require(
            np.isfinite(v[active[p.owner] & ~(p.new & (name == "tail"))]).all(), "unscored held prediction"
        )
        y = np.where(np.isfinite(menu.fallback), menu.fallback, v)
        rr[name] = np.nan_to_num(grouped_rr(menu.start, truth, y), nan=0.0)[active]
    return rr, {"weights": coefficients, "calibration": assess}


def old_scores(menu, d, truth, axis, fits, gate, active):
    # Existing controls can be evaluated only on the owners assigned to
    # the corresponding held fit. No ensemble or in-sample calibration.
    scores = {}
    for name in choice.choice_model.ARMS:
        y = history.reconstruct(menu, axis, fits, name)
        scores[name] = np.nan_to_num(grouped_rr(menu.start, truth, y), nan=0.0)[active]
    values = np.full(len(truth), np.nan)
    x = d.x[d.retain]
    for k, v in gate.items():
        rows = axis.astype(str)[menu.owner] == k
        values[rows] = x[rows] @ np.array([v["coefficients"][name] for name in choice.base.FEATURES])
    require(np.isfinite(values[active[menu.owner]]).all(), "missing gate coefficients")
    scores["gate"] = np.nan_to_num(
        grouped_rr(menu.start, truth, np.where(np.isfinite(menu.fallback), menu.fallback, values)), nan=0.0
    )[active]
    return scores


def population(menu, p, d, truth, refs, groups, folds, library, active, cells, prior, earlier):
    out = {}
    detail = {}
    selected = {k: cells[k][active] for k in choice.audit.VIEWS}
    new = np.logical_or.reduceat(truth & p.new, p.start)[active]
    for prefix, axis, key, gate in (
        ("", folds, "panel", "gate"),
        ("transfer_", library, "libraries", "library"),
    ):
        fits = prior["fits"][key]
        methods, info = new_scores(menu, p, truth, active, groups, axis, fits)
        methods.update(old_scores(menu, d, truth, axis, fits, earlier["fits"][gate], active))
        out.update({prefix + k: v for k, v in methods.items()})
        dx = methods["anchor"] - methods["global"]
        info["components"] = compare_counts(groups[active], selected, np.column_stack((dx * new, dx * ~new)))
        info["new_answer"] = {k: float(v[new].mean()) for k, v in methods.items()}
        info["anchor_vs_tail"] = {
            "new_rr_sum": float(methods["anchor"][new].sum()),
            "old_rr_loss_sum": float((methods["tail"] - methods["anchor"])[~new].sum()),
        }
        info["domain_delta"] = {
            str(label): float(dx[axis[active] == label].mean()) for label in np.unique(axis[active])
        }
        detail[key] = info
    out.update({k: v[active] for k, v in refs.items()})
    result = choice.compare(groups[active], selected, out, prior)
    for k, row in result["scores"].items():
        for source in (prior, earlier):
            for arm, value in source["scores"][k].items():
                name = "transfer_gate" if arm == "library" else arm
                require(abs(row[name] - value) < 1e-11, f"changed {k} score {name}")
    result["detail"] = detail
    return result


def run():
    prior, earlier = controls()
    ids, d, keys, menu, p = build()
    panel, masks = roster(choice.base.DATA)
    frame, qids = domains._design(choice.base.DATA, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    rows = panel.filter(pl.Series(exact))
    require(rows["uid"].equals(ids), "wrong external roster")
    groups = frame[qids]["family"].to_numpy()
    library = frame[qids]["library"].to_numpy()
    path = choice.base.DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(path, PINS["panel_meta"]).read_bytes())
    folds = np.array([meta["uid_to_fold"][u] for u in ids])
    refs = {k: v[exact] for k, v in anchors(choice.base.DATA, panel).items()}
    y = keys == rows["truth_key"].to_numpy()[d.owner]
    refs.update(writer=d.judge(y, d.writer)[0], equal=d.judge(y, d.equal)[0])
    cells = {k: v[exact] for k, v in masks.items()}
    result = {}
    for key in ("refit", "full"):
        active = np.ones(len(ids), bool) if key == "full" else ~choice.audit.exclusion(ids, groups)
        result[key] = population(
            menu, p, d, y[d.retain], refs, groups, folds, library, active, cells, prior[key], earlier[key]
        )
        print(key, result[key]["comparisons"]["transfer_anchor - transfer_global"]["exact"], flush=True)
    return dict(
        **result,
        choice=history.PRIMARY,
        arbiter=choice.CONTROL,
        model=file_digest(Path(model.__file__)),
        judge=file_digest(Path(__file__)),
        scope="Development only, conditional on historical upstream models and prior adaptation.",
        allow_promotion=False,
        usage=process(),
    )


if __name__ == "__main__":
    target = choice.base.ROOT / "anchor.json"
    require(not target.exists(), "already measured")
    result = run()
    with target.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result["usage"])
