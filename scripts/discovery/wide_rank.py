"""Cross training and inference support on the locked Direct + V5 candidate census."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import ANCHOR_SHA
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import arbitrate_sensitivity, choice_attribution
from scripts.discovery import shortlist as sl
from scripts.discovery import wide_rank_inputs as observations
from scripts.discovery import wide_rank_model as model
from scripts.posterior.domains import _design

PROJECTION = "92c74abe65076c634cec11619eb134142ab51fd6758ecfce645b3d801ed01453"
PRIOR = "6e37c448a3cc3c003ed333f3054f5dfff7ff1d0c434311c61369309ade2765f2"
DEST = observations.DEST
CONTRASTS = (
    ("wide_all", "old_all"),
    ("wide_head", "old_head"),
    ("wide_all", "old_head"),
    ("wide_all", "wide_head"),
    ("old_all", "old_head"),
    ("offset_all", "wide_all"),
    ("offset_head", "wide_head"),
)


def numerical_menu():
    data, inverse = observations.read(PROJECTION)
    evidence = np.column_stack((inverse, data.tail.select(sl.PHYSICAL).to_numpy()))
    menu = model.assemble(data.d, data.menu.x["direct"], evidence, data.centers, sl.SCALE)
    require(
        np.array_equal(menu.fallback[menu.retain], data.menu.fallback, equal_nan=True),
        "fallback drift",
    )
    return menu, data.ids, data.keys, data.folds


def judge(ids, menu, keys, folds):
    panel, masks = roster(sl.choice.base.DATA)
    frame, qids = _design(sl.choice.base.DATA, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    rows = panel.filter(pl.Series(exact))
    require(ids.equals(rows["uid"]), "wrong evaluation roster")
    pool = pl.read_parquet(
        checked(sl.ROOT / "reach_vs_order_20261211/per_query.parquet", ANCHOR_SHA), columns=["uid", "pool"]
    ).sort("uid")
    require(pool["uid"].equals(panel["uid"]), "wrong diagnostic roster")
    truth = keys == rows["truth_key"].to_numpy()[menu.owner]
    cells = {k: mask[exact] for k, mask in masks.items()}
    cells["np97"] = (pool["pool"].to_numpy()[exact] == "np") & cells["c3"]
    cells["e180_masked"] = (pool["pool"].to_numpy()[exact] == "e180") & cells["c3"]
    require((cells["np97"].sum(), cells["e180_masked"].sum()) == (97, 141), "wrong masked cells")
    split = dict(panel=folds, libraries=frame[qids]["library"].to_numpy())
    require((truth.sum(), truth[menu.retain].sum()) == (816, 792), "wrong answer support")
    return truth, frame[qids]["family"].to_numpy(), split, cells


def summary(menu, truth, cells, score, outside, slopes):
    """Grade identical held scores on each support, preserving every missing answer."""
    member = cells["v13_C1C2"]
    weights = np.where(member, 0.85 / member.sum(), 0.15 / (~member).sum())
    late = truth & ~menu.retain
    owners = menu.owner[late]
    original = np.where(np.isfinite(menu.fallback), menu.fallback, score["old"])
    anchor = np.where(menu.retain, original, -np.inf)
    leaders = menu.start + np.array([np.argmax(v) for v in np.split(anchor, menu.start[1:])])
    delta = menu.x[leaders[owners], :2] - menu.x[late, :2]
    rr, statistics, graded = {}, {}, {}
    for arm in model.ARMS:
        issued = np.where(np.isfinite(menu.fallback), menu.fallback, score[arm])
        for support, logits in [("head", np.where(menu.retain, issued, np.nan)), ("all", issued)]:
            key = arm + "_" + support
            rr[key] = np.nan_to_num(grouped_rr(menu.start, truth, logits), nan=0.0)
        loss = model.losses(menu.start, truth, score[arm], outside[arm])
        graded[arm + "_loss"] = loss
        late_rr = rr[arm + "_all"][owners]
        change = rr[arm + "_all"] - rr["old_all"]
        statistics[arm] = dict(
            log_loss=float(loss.mean()),
            log_loss_omitted=float(loss[owners].mean()),
            rank_penalty=float(np.median((delta * slopes[arm][owners]).sum(1))),
            mean_slopes=slopes[arm].mean(0).tolist(),
            omitted_top25=int((late_rr > 0).sum()),
            omitted_members=int(((late_rr > 0) & member[owners]).sum()),
            omitted_exact=float(weights[owners] @ late_rr),
            formerly_retained_exact=float(weights @ rr[arm + "_all"] - weights[owners] @ late_rr),
            wins=int((change > 1e-10).sum()),
            losses=int((change < -1e-10).sum()),
            gain=float(weights @ np.maximum(0, change)),
            cost=float(weights @ np.maximum(0, -change)),
        )
    return rr, statistics, graded


def validate(fits, registered):
    require(fits.keys() == registered.keys(), "different partitions")
    worst = 0.0
    for key, fit in fits.items():
        reference = registered[key]
        for name in ("train", "test", "purged"):
            require(fit[name] == reference[name], "training roster drift")
        error = np.abs(np.asarray(fit["weights"]["old"]) - reference["weights"]["direct"])
        worst = max(worst, float(error.max()))
    require(worst < 1e-7, f"control fit changed by {worst}")
    return worst


def archive(path, frame):
    require(not path.exists(), "held predictions already exist")
    frame.write_parquet(path)
    return dict(**file_digest(path), rows=len(frame))


def evaluate(population, menu, ids, keys, truth, families, splits, cells, registered, prior):
    predictions = {
        "uid": ids.gather(menu.owner),
        "mk": keys,
        "retain": menu.retain,
        "fallback": menu.fallback,
    }
    owners = {"uid": ids, "family": families, **splits}
    scores, statistics, fits, contrasts, diagnostics = {}, {}, {}, [], {}
    for axis, split in splits.items():
        raw, outside, slopes, fitted = model.crossfit(menu, truth, families, split)
        err = validate(fitted, registered["fits"][axis])
        rr, reads, metrics = summary(menu, truth, cells, raw, outside, slopes)
        for k, s in raw.items():
            predictions[axis + "_" + k] = s
            owners[axis + "_" + k + "_outside"] = outside[k]
        scores.update({axis + "_" + k: x for k, x in rr.items()})
        owners.update({axis + "_" + k: x for k, x in metrics.items()})
        contrasts.extend((axis + "_" + a, axis + "_" + b) for a, b in CONTRASTS)
        statistics[axis], fits[axis] = reads, fitted
        diagnostics[axis] = dict(control_coefficient_error=err)
        print(population, axis, "fits verified", process(), flush=True)
    report = paired(families, cells, scores, contrasts, draws=8192)
    for axis, prefix in [("panel", ""), ("libraries", "transfer_")]:
        for name, baseline in registered["scores"].items():
            observed = report["scores"][name][axis + "_old_head"]
            require(abs(observed - baseline[prefix + "direct"]) < 1e-10, f"control drift {name}")
        if population == "full":
            for name, baseline in prior["scores"].items():
                observed = report["scores"][name][axis + "_old_all"]
                require(abs(observed - baseline[axis + "_full"]) < 1e-10, f"all-key control drift {name}")
    report.update(
        statistics=statistics,
        fits=fits,
        diagnostics=diagnostics,
        held=archive(DEST / f"{population}_held.parquet", pl.DataFrame(predictions)),
        owners=archive(DEST / f"{population}_owners.parquet", pl.DataFrame({**owners, **scores})),
    )
    return report


def run():
    destination = DEST / "report.json"
    require(not destination.exists(), "already graded")
    menu, ids, keys, folds = numerical_menu()
    truth, families, splits, cells = judge(ids, menu, keys, folds)
    prior = json.loads(checked(sl.ROOT / "shortlist_20261211/report.json", PRIOR).read_bytes())
    registered = json.loads(
        checked(sl.choice.base.ROOT / "choice.json", choice_attribution.PRIMARY).read_bytes()
    )
    require(set(cells) == set(prior["counts"]), "changed diagnostic cells")
    report = dict(
        scope="Adaptive development only. Upstream training may be non-nested. Earlier scan exposures remain.",
        allow_promotion=False,
        observations=PROJECTION,
        choice=choice_attribution.PRIMARY,
        shortlist=PRIOR,
        primary="refit: libraries_wide_all - libraries_old_all",
        sources=[file_digest(Path(p)) for p in (__file__, model.__file__, model.arbitrate.__file__)],
        held_schema="Raw per-key scores. Use the finite fallback where available, then apply the support.",
    )
    report["full"] = evaluate(
        "full", menu, ids, keys, truth, families, splits, cells, registered["full"], prior
    )
    active = ~arbitrate_sensitivity.exclusion(ids, families)
    require(active.sum() == 839, "exposure exclusion changed")
    selected = active[menu.owner]
    report["refit"] = evaluate(
        "refit",
        menu.subset(active),
        ids.filter(pl.Series(active)),
        keys[selected],
        truth[selected],
        families[active],
        {k: x[active] for k, x in splits.items()},
        {k: x[active] for k, x in cells.items()},
        registered["refit"],
        prior,
    )
    report["usage"] = process()
    with destination.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["refit"]["contrasts"]["libraries_wide_all - libraries_old_all"]["exact"])
    print(file_digest(destination), report["usage"])


if __name__ == "__main__":
    run()
