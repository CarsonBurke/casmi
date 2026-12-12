"""External judge and registered runner for the expanded V5 candidate policy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require, roster
from casmi.eval.screen import PINS, anchors
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import arbitrate as base
from scripts.discovery import arbitrate_sensitivity as audit
from scripts.discovery import choice_inputs, choice_model, choice_observations
from scripts.posterior import domains, selection

OBSERVED = "bff0a7d0724de333a5fec112258e70df6c05ee443d8d8be71a2d4627e147c51d"
CONTROL = "fa28604428d5dd33f93a777f76f846ff999be2818982d7f9b35641ad206083bd"


def numerical_menu():
    ids, d, keys, table, _ = choice_inputs.inputs()
    with np.load(checked(choice_observations.TARGET, OBSERVED), allow_pickle=False) as f:
        obs = dict(f)
    require(
        obs["slots"].item() == choice_observations.slot_hash(table["uid"], keys[d.retain]), "changed key rows"
    )
    search = np.isfinite(d.base[d.retain])
    require(
        np.allclose(obs["direct"][search, 0], table["s_ret"].to_numpy()[search], atol=3e-5, rtol=0),
        "inverse parity",
    )
    physical = table.select("log_p_ppm", "log_p_iso", "log_L_E").to_numpy()
    return ids, keys[d.retain], choice_model.menus(d, physical, obs)


def compare(family, cells, rr, registered):
    _, groups = np.unique(family, return_inverse=True)
    names = list(rr)
    block = selection._group_sums(groups, cells, np.column_stack(list(rr.values())))
    measures, _ = selection._resample(block, 8192)
    scores = {k: dict(zip(names, v[0].tolist(), strict=True)) for k, v in measures.items()}
    for name in ("v32", "global", "v13_oracle", "v13_raw_window"):
        for k, result in scores.items():
            require(abs(result[name] - registered["scores"][k][name]) < 1e-12, f"changed {k} control {name}")
    pairs, critical = selection._contrasts(measures, names)
    return dict(
        n=len(family),
        families=len(np.unique(groups)),
        counts={k: int(v.sum()) for k, v in cells.items()},
        scores=scores,
        comparisons=pairs,
        critical=critical,
    )


def fit_policy(menu, truth, group, folds, library, cells, reference, active, registered):
    rr, fits = choice_model.crossfit(menu, truth, group, folds, active)
    transferred, transfer_fits = choice_model.crossfit(menu, truth, group, library, active)
    # Use exactly the archived global fit. Reconstructing it verifies the
    # same training support, priors, held folds and owner purges.
    for k, v in fits.items():
        w = registered["fits"]["global"][k]["coefficients"]
        original = [w[name] for name in base.GLOBAL + base.OUTSIDE]
        require(np.allclose(v["weights"]["global"], original, atol=1e-7, rtol=0), "changed global fit")
    refs = {k: v[active] for k, v in reference.items()}
    measured = {**rr, **{"transfer_" + k: v for k, v in transferred.items()}, **refs}
    selected = {k: cells[k][active] for k in audit.VIEWS}
    result = compare(group[active], selected, measured, registered)
    result["fits"] = {"panel": fits, "libraries": transfer_fits}
    result["libraries"] = {}
    for label in np.unique(library[active]):
        sub = library[active] == label
        averages = {k: float(v[sub].mean()) for k, v in measured.items()}
        result["libraries"][label] = dict(n=int(sub.sum()), scores=averages)
    result["changes"] = {}
    for target in ("global", "v32"):
        dx = measured["competitors"] - measured[target]
        result["changes"][target] = {
            k: dict(wins=int((dx[m] > 1e-9).sum()), losses=int((dx[m] < -1e-9).sum()))
            for k, m in selected.items()
        }
    return result


def run():
    ids, keys, menu = numerical_menu()
    panel, masks = roster(base.DATA)
    frame, qids = domains._design(base.DATA, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    exact_rows = panel.filter(pl.Series(exact))
    require(ids.equals(exact_rows["uid"]), "wrong external question ordering")
    truth = keys == exact_rows["truth_key"].to_numpy()[menu.owner]
    group = frame[qids]["family"].to_numpy()
    library = frame[qids]["library"].to_numpy()
    path = base.DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(path, PINS["panel_meta"]).read_bytes())
    folds = np.array([meta["uid_to_fold"][u] for u in ids])
    refs = {k: v[exact] for k, v in anchors(base.DATA, panel).items()}
    cells = {k: v[exact] for k, v in masks.items()}
    controls = json.loads(checked(base.ROOT / "arbiter_sensitivity.json", CONTROL).read_bytes())
    result = {}
    for name in ("full", "refit"):
        keep = np.ones(len(ids), bool) if name == "full" else ~audit.exclusion(ids, group)
        result[name] = fit_policy(menu, truth, group, folds, library, cells, refs, keep, controls[name])
        print(
            name,
            result[name]["scores"]["exact"],
            result[name]["comparisons"]["competitors - global"]["exact"],
            process(),
            flush=True,
        )
    return dict(
        **result,
        features=[*base.GLOBAL, *choice_model.DIRECT, *choice_model.PAIR, *base.OUTSIDE],
        sources=[file_digest(Path(m.__file__)) for m in (choice_model, choice_inputs, choice_observations)],
        judge=file_digest(Path(__file__)),
        observations=OBSERVED,
        control=CONTROL,
        scope="Development. Upstream conditional search, eight historical copy matches and possible non-nesting.",
        allow_promotion=False,
        usage=process(),
    )


if __name__ == "__main__":
    destination = base.ROOT / "choice.json"
    require(not destination.exists(), "already measured")
    report = run()
    with destination.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
