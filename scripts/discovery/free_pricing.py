"""Evaluate the paired writer evidence on the signed Direct development support."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import metric, receipt, usage
from casmi.eval import replay
from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from scripts.discovery import (
    anchor,
    c3_survival,
    choice,
    choice_attribution,
    choice_model,
    free_grade,
    free_resolve,
    inverse_mechanism,
    system_grade,
    system_reach,
)
from scripts.discovery import free_pricing_features as features
from scripts.posterior import domains

RESOLUTION = "21bffec33ea0d78295dc5bbba14d3dc0afca25ebac8cde42c10d812aeb150a5a"
OUT = Path("data/tmp/discovery_free_pricing_20261211/receipt.json")
SOURCES = {
    free_resolve: "e2995205477641b949d7eac2d18fd8e74fdce90ad6d709d6e250f88b73fd5ad6",
    free_grade: "e080c9a72e8ecfb480f60eb2ae6eff06794fabcafea207698f3f884bef317051",
    c3_survival: "38ce75fb0f84c072fab4bf028c4154a520956fa30984761a7b52b6eb29a58e6e",
}
PAIRS = [("both", "direct"), ("native", "direct"), ("free", "direct"), ("both", "native"), ("both", "free")]
INTERACTIONS = (("both", "native", "free", "direct"),)
DRAWS = 8192


def population(ids, keys, menu):
    """Judge-only ledger. Bind the receiving axes and veto the entire exposed family."""
    root = choice.base.DATA
    panel, masks = roster(root)
    frame, qids = domains._design(root, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    rows = panel.filter(pl.Series(exact))
    require(ids.equals(rows["uid"]), "changed development roster")
    target, _, family, old = free_grade.ledger(ids.to_numpy())
    group = frame[qids]["family"].to_numpy()
    library = frame[qids]["library"].to_numpy()
    require(
        np.array_equal(rows["truth_key"], target)
        and len(set(zip(group, family, strict=True))) == len(np.unique(group)) == 581,
        "incompatible answer or family",
    )
    path = root / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(path, PINS["panel_meta"]).read_bytes())
    folds = np.array([meta["uid_to_fold"][u] for u in ids])
    drop = choice.audit.exclusion(ids, group)
    require(
        len(np.unique(folds)) == 5
        and len(np.unique(library)) == 8
        and drop.sum() == 6
        and len(np.unique(group[drop])) == 3,
        "wrong partitions",
    )
    axes = dict(panel=folds, libraries=library)
    active = dict(full=np.ones(len(ids), bool), refit=~drop)
    truth = keys == target[menu.owner]
    origin = menu.x["direct"]
    writer = np.logical_or.reduceat(truth & (origin[:, 2] == 1), menu.start)
    shared = np.logical_or.reduceat(truth & (origin[:, 4] == 1), menu.start)
    cells = {k: m[exact] for k, m in masks.items()}
    old["masked_e180"] = old.pop("e180")
    for k, m in old.items():
        require(k not in cells or np.array_equal(cells[k], m), "different ledger classes")
        cells[k] = m
    cells.update(
        writer_only=cells["c3"] & writer,
        np_shared=cells["NP97"] & shared,
        np_writer_only=cells["NP97"] & writer,
        e180_shared=cells["masked_e180"] & shared,
        e180_writer_only=cells["masked_e180"] & writer,
        member_shared=cells["v13_C1C2"] & shared,
        member_writer_only=cells["v13_C1C2"] & writer,
        exposed_family=drop,
    )
    require(
        cells["writer_only"].sum() == 32
        and cells["np_shared"].sum() == 71
        and cells["v13_writer_only_c3"].sum() == 88,
        "changed route support",
    )
    for name in np.unique(library):
        cells[f"library/{name}"] = library == name
    return target, truth, group, axes, active, cells


def summary(group, cells, rr, rank):
    """Count literal top 1 and top 25 transitions, retaining every absent answer."""
    result = {}
    for cell, mask in cells.items():
        if not mask.any():
            continue
        counts = {}
        old = rank["direct"][mask]
        for arm in rr:
            current = rank[arm][mask]
            delta = rr[arm][mask] - rr["direct"][mask]
            literal = (current > 0) / np.maximum(current, 1)
            counts[arm] = dict(
                literal_rr=float(literal.mean()),
                differs_on_ties=int((np.abs(literal - rr[arm][mask]) > 1e-12).sum()),
                rr=float(rr[arm][mask].mean()),
                first=int((current == 1).sum()),
                paid=int((current > 0).sum()),
                first_saved=int(((current == 1) & (old != 1)).sum()),
                first_lost=int(((current != 1) & (old == 1)).sum()),
                paid_saved=int(((current > 0) & (old == 0)).sum()),
                paid_lost=int(((current == 0) & (old > 0)).sum()),
                wins=int((delta > 0).sum()),
                harms=int((delta < 0).sum()),
                gross_gain=float(np.maximum(delta, 0).sum()),
                gross_loss=float(np.maximum(-delta, 0).sum()),
            )
        result[cell] = dict(n=int(mask.sum()), families=len(np.unique(group[mask])), arms=counts)
    return result


def attribution(menu, truth, axis, fits, scores, active, cells):
    """Freeze the strongest Direct challenger and take score differences after fitting."""
    start = menu.start
    n = len(menu.owner)
    first = menu.x["direct"].shape[1]
    width = menu.x["both"].shape[1]
    x = menu.x["both"]
    split = [0, first, first + len(features.WRITER), first + 2 * len(features.WRITER), width]
    terms = np.zeros((4, n))
    for label in np.unique(axis[active]):
        selected = (axis == label)[menu.owner]
        beta = np.asarray(fits[str(label)]["weights"]["both"])
        local = x[selected]
        for j, (a, b) in enumerate(zip(split[:-1], split[1:], strict=True)):
            terms[j, selected] = local[:, a:b] @ beta[a:b]
    terms[0] -= scores["direct"]
    terms[:, np.isfinite(menu.fallback)] = 0
    valid = active[menu.owner]
    require(
        np.allclose(
            terms[:, valid].sum(axis=0), (scores["both"] - scores["direct"])[valid], atol=1e-10, rtol=0
        ),
        "logit accounting drift",
    )
    other = inverse_mechanism.strongest_wrong(start, menu.owner, truth, scores["direct"])
    hit = np.maximum.reduceat(np.where(truth, np.arange(n), -1), start)
    present = active & (hit >= 0)
    rows = {}
    for name, mask in cells.items():
        observed = mask & present
        if not observed.any():
            continue
        ans, rival = hit[observed], other[observed]
        base = scores["direct"][ans] - scores["direct"][rival]
        effects = terms[:, ans] - terms[:, rival]
        new = effects[1:].sum(axis=0)
        total = effects.sum(axis=0)
        rows[name] = dict(
            n=len(ans),
            below=int((base < 0).sum()),
            median_direct_margin=float(np.median(base)),
            mean_refit=float(effects[0].mean()),
            mean_native=float(effects[1].mean()),
            mean_free=float(effects[2].mean()),
            mean_joint=float(effects[3].mean()),
            mean_writer=float(new.mean()),
            median_writer=float(np.median(new)),
            mean_total=float(total.mean()),
            helped_by_writer=int((new > 0).sum()),
            hurt_by_writer=int((new < 0).sum()),
            crossed_up=int(((base < 0) & (base + total > 0)).sum()),
            crossed_down=int(((base > 0) & (base + total < 0)).sum()),
            native_supported=int((x[ans, first] > 0).sum()),
            free_supported=int((x[ans, split[2]] > 0).sum()),
            repeated=int((x[ans, split[3]] > 0).sum()),
            co_lead=int((x[ans, split[3] + 1] > 0).sum()),
        )
    return rows


def evaluate(menu, keys, target, truth, group, axis, active, cells, archive, split, issued=None):
    """Fixed four-arm training, followed by score reconstruction and external controls."""
    rr, fits = choice_model.crossfit(menu, truth, group, axis, active, arms=features.METHODS)
    original = archive["fits"][split]
    require(set(fits) == set(original), "different axis availability")
    for label, item in fits.items():
        previous = original[label]
        require(
            all(item[k] == previous[k] for k in ("train", "test", "purged"))
            and np.allclose(item["weights"]["direct"], previous["weights"]["direct"], rtol=0, atol=1e-7),
            "Direct fit drift",
        )
    scores = {arm: choice_attribution.reconstruct(menu, axis, fits, arm) for arm in features.METHODS}
    rank = {}
    ordered = {}
    for arm, score in scores.items():
        expected = c3_survival.ranks(menu.start, score, truth)["rr"][active]
        require(np.allclose(expected, rr[arm], rtol=0, atol=1e-12), "incompatible tie scoring")
        paid = system_grade.order(menu.start, keys, score)[active]
        if arm == "direct" and issued is not None:
            require(np.array_equal(paid, issued), "Direct order drift")
        ordered[arm] = hashlib.sha256(paid.astype("S14").tobytes()).hexdigest()
        correct = paid == target[active, None]
        rank[arm] = np.where(correct.any(axis=1), correct.argmax(axis=1) + 1, 0)
    local = {k: mask[active] for k, mask in cells.items()}
    points = summary(group[active], local, rr, rank)
    supported = {k: local[k] for k, row in points.items() if row["families"] >= 20}
    report = paired(group[active], supported, rr, PAIRS, DRAWS, interactions=INTERACTIONS)
    control = "direct" if split == "panel" else "transfer_direct"
    for cell, published in archive["scores"].items():
        value = (
            report["scores"][cell]["direct"]
            if cell in report["scores"]
            else points[cell]["arms"]["direct"]["rr"]
        )
        require(abs(value - published[control]) < 1e-12, f"changed published {cell} control")
    report.update(
        changes=points,
        attribution=attribution(menu, truth, axis, fits, scores, active, cells),
        order_sha256=ordered,
        fits=fits,
    )
    return report


def run(sha):
    require(sha == RESOLUTION, "unapproved writer pair")
    for module, pin in SOURCES.items():
        checked(Path(module.__file__), pin)
    ids, keys, baseline = choice.numerical_menu()
    slots = pl.DataFrame({"uid": ids.gather(baseline.owner), "mk": keys})
    require(len(slots) == 34615 and system_reach.slot_digest(slots) == system_grade.SLOTS, "different menu")
    evidence = features.observations(ids.to_numpy(), keys, baseline.start, free_resolve.load(sha))
    menu = features.augment(baseline, **evidence)
    del baseline
    # Only after both numerical treatments are fixed can the judge open the controls and ledger.
    prior, _ = anchor.controls()
    uid, _, retained, _ = c3_survival.incumbent()
    _, roster_uid, rankings = system_grade.read_release(system_reach.POLICY)
    require(
        np.array_equal(uid, roster_uid)
        and np.array_equal(uid, ids)
        and np.array_equal(retained["mk"], keys)
        and np.array_equal(retained["uid"], uid[menu.owner]),
        "different Direct order",
    )
    target, truth, group, axes, variants, cells = population(ids, keys, menu)
    result = {}
    for variant, active in variants.items():
        row = result[variant] = {}
        for split, axis in axes.items():
            arm = "direct" if split == "panel" else "direct_library"
            row[split] = evaluate(
                menu,
                keys,
                target,
                truth,
                group,
                axis,
                active,
                cells,
                prior[variant],
                split,
                rankings[arm] if variant == "full" else None,
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", required=True, choices=[RESOLUTION])
    args = parser.parse_args()
    require(not OUT.exists() and not OUT.is_symlink(), "existing pricing report")
    with usage.Scope() as scope, threadpool_limits(limits=1, user_api="blas"):
        results = run(args.sha)
    doc = dict(
        schema="casmi.discovery.free-pricing.v1",
        scope="Development only, historical upstream projections and priors retained",
        allow_promotion=False,
        primary="refit/libraries/both - direct/exact",
        draws=DRAWS,
        tie_rtol=metric.TIE_RTOL,
        proposal_draws=dict(direct=512, native=768, free=768, both=1024),
        trials=results,
        features=dict(direct=features.DIRECT, added=features.COLUMNS, outside=choice.base.OUTSIDE),
        source=dict(
            resolution=args.sha,
            policy=system_reach.POLICY,
            grade=system_reach.GRADE,
            slots=system_grade.SLOTS,
            raw=choice.OBSERVED,
            archive=choice_attribution.PRIMARY,
            exposure=choice.audit.MASK,
            ledger=free_grade.history.SHA,
            scripts={
                m.__name__: receipt.file_digest(Path(m.__file__))
                for m in (
                    *SOURCES,
                    features,
                    choice.base,
                    choice.audit,
                    system_reach,
                    system_grade,
                    domains,
                    replay,
                    metric,
                    choice_model,
                    choice,
                    choice_attribution,
                    anchor,
                    inverse_mechanism,
                )
            },
            runner=receipt.file_digest(Path(__file__)),
        ),
        usage=dict(process=usage.process(), scope=scope.report()),
    )
    json.dumps(doc, allow_nan=False)
    OUT.parent.mkdir(parents=True, exist_ok=False)
    receipt.write(OUT, doc)
    print(json.dumps(dict(digest=receipt.file_digest(OUT), usage=doc["usage"])))
    for v, splits in results.items():
        for axis, report in splits.items():
            print(v, axis, report["scores"]["exact"], report["contrasts"]["both - direct"]["exact"])


if __name__ == "__main__":
    main()
