"""Judge fixed-spelling V5 scores with entirely matched Direct candidate support.

The score comparison precedes any knowledge of true identities or candidate
origin. Only the external diagnostics use the answer, role and provenance.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import choice_model
from scripts.discovery import density_grade as density
from scripts.discovery import system_grade as grade

ROOT = Path("data/tmp/discovery_uniform_20261211")
REFERENCE = "26ac702d98adb0474d953ea8f2e906ec199273a9e0742df03211f688d0014d5c"
JUDGE = "4a2874c244320ae96a990e3c39dab90c97afd75053d7bb2659438c3917bf8b02"
ROUTE = "4e55e4fc8afe87b471bc569355f27599a0687b1908d2bf089e5e51213c75adc8"
SOURCES = ("prior", "free", "native")
METHODS = (*SOURCES, "lift", "joint")
SPELLINGS = ("original", "uniform")
SPLITS = ("libraries", "panel")
PRIMARY = "libraries/uniform/joint - libraries/original/joint"
ORIGINS = ("search_only", "shared", "writer_only")


def validate(reference, old, new, different):
    """Certify support and exact reuses independently against the original score issue."""
    n = len(reference["length"])
    require(different.shape == (n,) and different.dtype == bool, "invalid token-change axis")
    for tape in (old, new):
        length = tape["length"]
        require(
            tape.keys() == {"length", *SOURCES}
            and length.shape == (n,)
            and length.dtype == np.int64
            and ((length == 0) | ((length >= 2) & (length < 162))).all(),
            "invalid length or sequence fields",
        )
        valid = length > 0
        for k in SOURCES:
            v = tape[k]
            require(
                v.shape == (n,)
                and v.dtype == np.float32
                and np.isfinite(v[valid]).all()
                and (v[valid] <= 0).all()
                and np.isnan(v[~valid]).all(),
                "invalid likelihood or unscored row",
            )
    live = old["length"] > 0
    reuse = live & ~different
    require(
        np.array_equal(live, new["length"] > 0)
        and not (different & ~live).any()
        and np.array_equal(old["length"][live], reference["length"][live])
        and np.array_equal(new["length"][reuse], old["length"][reuse]),
        "inconsistent support or traversal length",
    )
    drift = {}
    for k in SOURCES:
        require(
            np.array_equal(old[k][reuse], reference[k][reuse])
            and np.array_equal(new[k][reuse], reference[k][reuse]),
            "unchanged sequence did not reuse original score",
        )
        delta = old[k][different].astype(float) - reference[k][different]
        drift[k] = dict(
            n_changed=int(np.count_nonzero(delta)),
            signed_min=float(delta.min()) if len(delta) else None,
            signed_max=float(delta.max()) if len(delta) else None,
            absolute_q50_q99=np.quantile(abs(delta), [0.50, 0.99]).tolist() if len(delta) else [],
        )
    return dict(
        slots=n,
        reference_supported=int((reference["length"] > 0).sum()),
        supported=int(live.sum()),
        different=int(different.sum()),
        reused=int(reuse.sum()),
        drift=drift,
    )


def transform(tape, owner, start):
    """Two representations of the same likelihood under a single spelling policy."""
    n = tape["length"]
    live = n > 0
    score = {k: tape[k].astype(float) for k in SOURCES}
    score["lift"] = score["native"] - score["prior"]
    score.update({k + "_token": v / np.maximum(n, 1) for k, v in score.items()})
    x = {}
    for k, v in score.items():
        top = np.maximum.reduceat(np.where(live, v, -np.inf), start)
        column = np.zeros(len(n))
        column[live] = 0.5 * np.arcsinh(v[live] - top[owner[live]])
        x[k] = column
    blocks = {k: np.column_stack((x[k], x[k + "_token"])) for k in METHODS if k != "joint"}
    blocks["joint"] = np.column_stack((blocks["prior"], blocks["lift"]))
    return blocks, score


def build(menu, old, new):
    """Add identically parametrized reader features. No route, target or change mask."""
    base = menu.x["direct"]
    valid = old["length"] > 0
    require(
        base.shape == (len(valid), 16) and np.array_equal(valid, new["length"] > 0),
        "mismatched pricing support",
    )
    single, x = {}, {"direct": base}
    for side, tape in zip(SPELLINGS, (old, new), strict=True):
        evidence, standalone = transform(tape, menu.owner, menu.start)
        for k, block in evidence.items():
            x[f"{side}/{k}"] = np.column_stack((base, 0.5 * ~valid, block))
        single.update({f"spelling/{side}/{k}": v for k, v in standalone.items()})
    require(all(np.isfinite(b).all() for b in x.values()), "nonfinite pricing features")
    return choice_model.Menu(
        menu.owner, menu.start, x, dict.fromkeys(x, menu.outside["direct"]), menu.fallback
    ), single


@dataclass(frozen=True)
class Routes:
    generated: np.ndarray
    origin: np.ndarray
    search_hit: np.ndarray
    formula: np.ndarray


def routes(ids, keys, menu, truth, target, prior):
    """Use the 36301 catalogue-wins-alias rule, including aliases off the shortlist."""
    from casmi.eval.screen import PINS
    from scripts.discovery import incumbent_native as source

    checked(Path(source.__file__), ROUTE)
    search = (
        pl.scan_parquet(checked(source.ROOT / "v32_rows.parquet", PINS["issued_keys"]))
        .filter((pl.col("is_alt_precursor_hyp") == 0) & pl.col("uid").is_in(ids.implode()))
        .select("uid", "mk", "is_c3")
        .collect()
    )
    groups = source.provenance(search)
    require(set(groups) == set(ids), "unbound search owner")
    generated = np.array(
        [key not in groups[u][0] for u, key in zip(ids.gather(menu.owner), keys, strict=True)]
    )
    answers = pl.DataFrame({"uid": ids, "mk": pl.Series(target, dtype=search.schema["mk"])})
    hit = search.join(answers, on=["uid", "mk"], how="semi")
    available = ids.is_in(hit["uid"].implode()).to_numpy()
    origin = prior["channel"]
    kept = np.logical_or.reduceat(truth, menu.start)
    require(
        np.array_equal(kept & available, np.logical_or.reduceat(truth & (origin != 2), menu.start))
        and generated[origin == 2].all()
        and kept.sum() == 792
        and (kept | available).sum() == 816
        and (truth & ~generated).sum() == 569,
        "route or historical answer availability drift",
    )
    return Routes(generated, origin, available, prior["formula_id"])


def availability(menu, truth, tags, reference_live, valid, changed, mask):
    """Explicit denominators for both proposal coverage and spelling changes."""
    rows = mask[menu.owner]
    retained = truth & rows
    eligible = retained & valid
    return dict(
        owners=int(mask.sum()),
        search=int(tags.search_hit[mask].sum()),
        historical_writer=int((retained & (tags.origin != 0)).sum()),
        upstream_union=int((mask & (tags.search_hit | np.logical_or.reduceat(truth, menu.start))).sum()),
        retained=int(retained.sum()),
        originally_supported=int((retained & reference_live).sum()),
        jointly_supported=int(eligible.sum()),
        changed_answers=int((eligible & changed).sum()),
        changed_among_retained=float((eligible & changed).sum() / retained.sum()) if retained.any() else None,
        changed_among_owners=float((eligible & changed).sum() / mask.sum()) if mask.any() else None,
        unchanged_answers=int((eligible & ~changed).sum()),
        slots=int(rows.sum()),
        matched_slots=int((rows & valid).sum()),
        changed_slots=int((rows & changed).sum()),
        owners_any_changed=int(np.logical_or.reduceat(rows & changed, menu.start).sum()),
    )


def opposite(start, selected, generated, scores):
    """Per-owner P(generated > catalogue) on the same set of matched nonanswer pairs."""
    values = np.full(len(start), np.nan)
    for i, (lo, hi) in enumerate(zip(start, np.r_[start[1:], len(scores)], strict=True)):
        sl = slice(lo, hi)
        use = selected[sl]
        g = scores[sl][use & generated[sl]]
        db = scores[sl][use & ~generated[sl]]
        if len(g) and len(db):
            db.sort()
            tol = metric.TIE_RTOL * np.maximum(1.0, np.abs(g))
            lower = np.searchsorted(db, g - tol, side="left")
            upper = np.searchsorted(db, g + tol, side="right")
            values[i] = (lower + upper).mean() / (2 * len(db))
    return values


def role_summary(menu, truth, tags, reference_live, valid, changed, cells, single):
    """Candidate summaries and owner-balanced comparisons. Do not pool them."""
    slices = {"all": np.ones(len(valid), bool), "catalogue": ~tags.generated, "generated": tags.generated}
    slices.update({name: tags.origin == i for i, name in enumerate(ORIGINS)})
    for route in ("catalogue", "generated"):
        for origin in ORIGINS:
            slices[f"{route}/{origin}"] = slices[route] & slices[origin]
    evidence = {k: v for k, v in single.items() if not k.endswith("_token") or k.endswith("native_token")}
    head = {k: opposite(menu.start, valid & ~truth, tags.generated, v) for k, v in evidence.items()}
    result = {}
    for label in ("v13_C1C2", "c3", "NP97", "masked_e180", "writer_only"):
        mask = cells[label]
        owner_mask = mask[menu.owner]
        summary = {}
        for route, included in slices.items():
            for role, slots in (("target", truth), ("decoy", ~truth)):
                subset = owner_mask & included & slots
                if not subset.any():
                    continue
                use = subset & valid
                summary[f"{route}/{role}"] = dict(
                    slots=int(subset.sum()),
                    supported=int(use.sum()),
                    changed=int((use & changed).sum()),
                    mean_scores={k: float(v[use].mean()) for k, v in evidence.items()} if use.any() else {},
                )
        result[label] = dict(
            availability=availability(menu, truth, tags, reference_live, valid, changed, mask),
            generated_beats_catalogue={
                k: dict(
                    owners=int(np.isfinite(x[mask]).sum()),
                    probability=float(np.nanmean(x[mask])) if np.isfinite(x[mask]).any() else None,
                )
                for k, x in head.items()
            },
            by_source=summary,
        )
    return result


@dataclass(frozen=True)
class Ranked:
    credit: density.Credit
    within_route: np.ndarray
    within_origin: np.ndarray


def rank(menu, truth, masks, scores):
    """Rank the same logits against all, same composition, same route or same origin rivals."""
    whole = density.credit(menu, truth, masks["formula"], scores)
    route = density.credit(menu, truth, masks["route"], scores).same
    origin = density.credit(menu, truth, masks["origin"], scores).same
    require((route >= whole.rr).all() and (origin >= whole.rr).all(), "rival deletion decreased RR")
    return Ranked(whole, route, origin)


def fit(menu, truth, masks, family, axis, active, historical):
    """Recompute prices for both representations, with the same historical purges."""
    from scripts.discovery.choice_attribution import reconstruct

    arms = tuple(k for k in menu.x if k != "direct")
    rr, fits = choice_model.crossfit(menu, truth, family, axis, active, arms=arms)
    density.check_splits(historical, fits, axis, family, active)
    direct = reconstruct(menu, axis, historical, "direct")
    ranks = {"direct": rank(menu, truth, masks, direct)}
    for k in arms:
        scores = reconstruct(menu, axis, fits, k)
        ranks[k] = rank(menu, truth, masks, scores)
        np.testing.assert_allclose(ranks[k].credit.rr[active], rr[k], rtol=0, atol=1e-12)
    return direct, ranks, fits


def comparisons():
    pairs = []
    for split in SPLITS:
        for k in METHODS:
            a, b = (f"{split}/{side}/{k}" for side in SPELLINGS)
            pairs.extend([(b, a), (a, f"{split}/direct"), (b, f"{split}/direct")])
        for side in SPELLINGS:
            pairs.append((f"{split}/{side}/joint", f"{split}/{side}/prior"))
    for k in METHODS[:-1]:
        for suffix in ("", "_token"):
            pairs.append((f"spelling/uniform/{k}{suffix}", f"spelling/original/{k}{suffix}"))
    for side in SPELLINGS:
        for suffix in ("", "_token"):
            pairs.append((f"spelling/{side}/native{suffix}", f"spelling/{side}/prior{suffix}"))
    return pairs


def verify_controls(scores, historical):
    """36169's v13cond is a distinct mixture. Check it using its own masked population."""
    for cell, previous in historical.items():
        for split, control in (("panel", "direct"), ("libraries", "transfer_direct")):
            direct = f"{split}/direct"
            if cell == "v13cond":
                current = 0.85 * scores["v13_C1C2"][direct] + 0.15 * scores["v13_C3"][direct]
            else:
                current = scores[cell][direct]
            require(abs(current - previous[control]) < 1e-12, f"changed Direct control {cell}/{split}")


def evaluate(menu, truth, masks, family, axes, active, cells, old, keys, order, singles):
    results, coefficients = {}, {}
    for split in SPLITS:
        direct, ranks, fits = fit(menu, truth, masks, family, axes[split], active, old["fits"][split])
        if order is not None:
            expected = "direct" if split == "panel" else "direct_library"
            require(np.array_equal(grade.order(menu.start, keys, direct), order[expected]), "Direct order")
        results.update({f"{split}/{k}": v for k, v in ranks.items()})
        coefficients[split] = fits
    results.update(singles)
    credits = {k: r.credit for k, r in results.items()}
    views = {k: v[active] for k, v in cells.items() if v[active].any()}
    pairs = comparisons()
    paired = grade.intervals(family[active], views, {k: v.rr[active] for k, v in credits.items()}, pairs)
    verify_controls(paired["scores"], old["scores"])
    changes = {
        f"{a} - {b}": {k: density.contrast(credits[a], credits[b], active & cells[k]) for k in views}
        for a, b in pairs
    }
    summary = density.summary(credits, cells, active)
    for cell, arms in summary.items():
        use = active & cells[cell]
        for name, numbers in arms.items():
            r = results[name]
            numbers.update(
                within_route=float(r.within_route[use].mean()),
                within_origin=float(r.within_origin[use].mean()),
            )
    return dict(paired=paired, summary=summary, changes=changes, fits=coefficients)


def run(sha):
    from scripts.discovery import anchor, choice, choice_attribution, free_pricing, system_reach, uniform
    from scripts.v34 import slate_prior

    checked(Path(density.__file__), JUDGE)
    checked(Path(free_pricing.__file__), density.POPULATION)
    reference, base = density.read(REFERENCE)
    density.verify_token_axis(reference["length"])
    meta = json.loads(grade.verified_bytes(ROOT / "receipt.json", sha), object_pairs_hook=grade.unique)
    require(
        meta["schema"] == "casmi.discovery.uniform.v1"
        and meta["allow_promotion"] is False
        and meta["density"] == REFERENCE
        and meta["slots"] == grade.SLOTS
        and meta["producer"] == base["preparation"]["binding"]
        and meta["producer"]["checkpoint"] == density.CHECKPOINT,
        "wrong paired study",
    )
    checked(Path(uniform.__file__), meta["code"])
    old, new = uniform.load(sha)
    different = uniform.changed(sha)
    health = validate(reference, old, new, different)
    ids, keys, baseline = choice.numerical_menu()
    require(
        len(ids) == 845
        and len(keys) == 34615
        and choice.choice_observations.slot_hash(ids.gather(baseline.owner), keys) == grade.SLOTS,
        "changed candidate slot order",
    )
    menu, single = build(baseline, old, new)
    del baseline
    prior = slate_prior.load(grade.PRIOR)
    require(
        np.array_equal(menu.owner, prior["owner"])
        and np.array_equal(menu.start, prior["start"])
        and np.array_equal(menu.x["direct"][:, :6], prior["origin"]),
        "candidate or formula order changed",
    )
    # All evidence is frozen before the first outcome or role ledger read.
    historical, _ = anchor.controls()
    _, source_uid, order = grade.read_release(system_reach.POLICY)
    require(np.array_equal(ids, source_uid), "incumbent order changed")
    target, truth, family, axes, active, cells = free_pricing.population(ids, keys, menu)
    tags = routes(ids, keys, menu, truth, target, prior)
    del prior
    valid = old["length"] > 0
    masks = {
        name: density.formula_mask(menu, truth, values.astype(np.int64, copy=False))
        for name, values in (("formula", tags.formula), ("route", tags.generated), ("origin", tags.origin))
    }
    changed_target = np.logical_or.reduceat(truth & different, menu.start)
    matched_target = np.logical_or.reduceat(truth & valid, menu.start)
    for role in ("v13_C1C2", "c3"):
        cells[f"{role}/changed_answer"] = cells[role] & changed_target
        cells[f"{role}/same_answer"] = cells[role] & matched_target & ~changed_target
    singles = {k: rank(menu, truth, masks, v) for k, v in single.items()}
    reports = {}
    for mode in ("refit", "full"):
        use = active[mode]
        report = evaluate(
            menu,
            truth,
            masks,
            family,
            axes,
            use,
            cells,
            historical[mode],
            keys,
            order if mode == "full" else None,
            singles,
        )
        report["roles"] = role_summary(
            menu,
            truth,
            tags,
            reference["length"] > 0,
            valid,
            different,
            {k: v & use for k, v in cells.items()},
            single,
        )
        reports[mode] = report
    return dict(
        schema="casmi.discovery.uniform-grade.v1",
        allow_promotion=False,
        primary=reports["refit"]["paired"]["contrasts"][PRIMARY]["exact"],
        health=health,
        reports=reports,
        bindings=dict(
            receipt=sha,
            producer=meta["code"],
            scores=meta["scores"],
            inputs=meta["inputs"],
            reference=REFERENCE,
            reference_scores=base["scores"],
            checkpoint=base["checkpoint"],
            slots=grade.SLOTS,
            controls=choice_attribution.PRIMARY,
            prices=system_reach.POLICY,
            population=density.POPULATION,
            prior=grade.PRIOR,
            contacts=choice.audit.MASK,
            judge=grade.sha(Path(__file__).read_bytes()),
            reference_judge=JUDGE,
            route=ROUTE,
            bootstrap=grade.sha(Path(grade.__file__).read_bytes()),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", required=True, help="Frozen paired score receipt digest")
    sha = parser.parse_args().sha
    require(re.fullmatch("[0-9a-f]{64}", sha), "invalid receipt digest")
    path = ROOT / f"grade_{sha}.json"
    require(not path.exists(), "already graded")
    with usage.Scope() as scope, threadpool_limits(limits=1, user_api="blas"):
        report = run(sha)
    report.update(usage=usage.process(), scope=scope.report())
    # Serialize before opening the one-shot publication path.
    payload = json.dumps(report, allow_nan=False, indent=2) + "\n"
    with path.open("x") as f:
        f.write(payload)
    print(path, grade.sha(payload.encode()), report["usage"], report["primary"])
    primary = report["reports"]["refit"]
    for label in ("exact", "v13_C1C2", "c3", "NP97", "masked_e180", "writer_only"):
        print(
            label,
            {
                k: v
                for k, v in primary["paired"]["scores"][label].items()
                if k.startswith("libraries/") or k.endswith(("/native", "/prior"))
            },
        )
        if label in primary["roles"]:
            print(label, primary["roles"][label]["availability"])


if __name__ == "__main__":
    main()
