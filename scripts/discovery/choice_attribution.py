"""Post-read accounting of reciprocal-rank changes on the fixed 845 cross-fits."""

from __future__ import annotations

import json
from itertools import permutations
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require, roster
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from casmi.metric import expected_rr, place
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import choice
from scripts.posterior.domains import _design

PRIMARY = "476ae63b21a14b9936b677365f033c63a2b521c7199cd5b34df0e34840f59bf9"
ROUTES = ("search_only", "writer_only", "both")


def counts(menu, truth, score, origin):
    best = np.maximum.reduceat(np.where(truth, score, -np.inf), menu.start)
    above, tied = place(score, best[menu.owner])
    # A missing truth remains a zero under every combination of counts.
    good = np.isfinite(best)[menu.owner] & ~truth
    mask = good[:, None] & (origin[:, None] == np.arange(3))
    return np.stack(
        [np.add.reduceat((mask & flag[:, None]).astype(int), menu.start, axis=0) for flag in (above, tied)]
    )


def attribute(old, new, present):
    """Integrate marginal rank effects over all orders of rival replacement."""

    def rr(bin_counts):
        return expected_rr(*bin_counts) * present

    total = old.sum(axis=-1)
    baseline = rr(total)
    effect = np.zeros_like(old[0], dtype=float)
    for order in permutations(range(3)):
        state = total.copy()
        before = baseline
        for i in order:
            state += new[..., i] - old[..., i]
            after = rr(state)
            effect[:, i] += after - before
            before = after
    effect /= 6
    delta = rr(new.sum(axis=-1)) - baseline
    require(np.allclose(effect.sum(axis=1), delta, atol=1e-12, rtol=0), "rank imbalance")
    return delta, effect


def reconstruct(menu, axis, weights, arm):
    x = menu.x[arm]
    score = np.empty(len(x))
    for label in np.unique(axis):
        rows = (axis == label)[menu.owner]
        coef = np.array(weights[str(label)]["weights"][arm])
        score[rows] = x[rows] @ coef[: x.shape[1]]
    return np.where(np.isfinite(menu.fallback), menu.fallback, score)


def run():
    base = choice.base
    previous = json.loads(checked(base.ROOT / "choice.json", PRIMARY).read_bytes())
    checked(Path(choice.__file__), previous["judge"]["sha256"])
    for src, entry in zip(
        (choice.choice_model, choice.choice_inputs, choice.choice_observations),
        previous["sources"],
        strict=True,
    ):
        checked(Path(src.__file__), entry["sha256"])
    panel, masks = roster(base.DATA)
    frame, qids = _design(base.DATA, panel, masks)
    exact = masks["c3"] | masks["v13_C1C2"]
    rows = panel.filter(pl.Series(exact))
    ids, keys, menu = choice.numerical_menu()
    require(ids.equals(rows["uid"]), "wrong roster")
    truth = keys == rows["truth_key"].to_numpy()[menu.owner]
    present = np.logical_or.reduceat(truth, menu.start)
    x = menu.x["global"]
    origin = x[:, 2].astype(int) + 2 * x[:, 4].astype(int)
    answer = np.maximum.reduceat(np.where(truth, origin, -1), menu.start)
    path = base.DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(path, PINS["panel_meta"]).read_bytes())
    folds = np.array([meta["uid_to_fold"][u] for u in ids])
    library = frame[qids]["library"].to_numpy()
    report = previous["full"]
    cells = {k: masks[k][exact] for k in choice.audit.VIEWS}
    result = {}
    for key, axis, prefix in (("panel", folds, ""), ("libraries", library, "transfer_")):
        fits = report["fits"][key]
        old = counts(menu, truth, reconstruct(menu, axis, fits, "global"), origin)
        for arm in ("direct", "competitors"):
            new = counts(menu, truth, reconstruct(menu, axis, fits, arm), origin)
            delta, effect = attribute(old, new, present)
            target = prefix + arm + " - " + prefix + "global"
            pieces = np.column_stack([delta * (answer == i) for i in range(3)])
            require(np.allclose(pieces.sum(axis=1), delta), "answer imbalance")
            out = {}
            for name, mask in cells.items():
                expected = report["comparisons"][target][name]["delta"]
                require(abs(delta[mask].mean() - expected) < 1e-12, f"different {name} grade")
                out[name] = {
                    "delta": expected,
                    "by_rival": effect[mask].mean(axis=0).tolist(),
                    "by_answer": pieces[mask].mean(axis=0).tolist(),
                }
            result[target] = out
    return dict(
        routes=ROUTES,
        primary=PRIMARY,
        results=result,
        scope="Descriptive rank movements only",
        program=file_digest(Path(__file__)),
        usage=process(),
    )


if __name__ == "__main__":
    payload = run()
    with (choice.base.ROOT / "choice_attribution.json").open("x") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    for target, cells in payload["results"].items():
        print(target)
        for name in ("v13_C1C2", "c3", "pub"):
            print(name, *[np.round(cells[name][k], 5) for k in ("by_rival", "by_answer")])
    print(payload["usage"])
