"""Evaluate prescribed V5 traversals and a two-drawing probability ratio.

Mask, exposure and route are external diagnostics. All representations use the
same positions, folds, training rows, fallback and matched probability support.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import choice_model
from scripts.discovery import density_grade as density
from scripts.discovery import system_grade as grade
from scripts.discovery import uniform_grade as paired

ROOT = Path("data/tmp/discovery_canonical_20261211")
UNIFORM = "f5fac7d74c7af97d65100ec5e306edfad50f1833feab610f8df05a2b0355aaad"
PAIRED = "32313f3fda5fd4336ca20ad7d8d007f25c9b81e874e329fcb16da613fefe8c5e"
DRAWINGS = (*paired.SPELLINGS, "canonical")
MIX = ("uniform", "canonical", "mixture")
PRIMARY = "libraries/canonical/joint - libraries/direct"


def validate(ref, previous, earlier_change, triples, change):
    """Check each common spelling and the equivalence relation across all three."""
    paired.validate(ref, *previous, earlier_change)
    n = len(ref["length"])
    require(
        len(triples) == 3 and change.shape == (n, 2) and change.dtype == bool,
        "invalid triple axis",
    )
    o, u, c = triples
    fresh = change.any(1)
    # Only all-equal rows use the exact archived scores. A newly scored row
    # may still have one duplicated sequence. Duplicates must agree exactly.
    health = paired.validate(ref, o, c, fresh)
    paired.validate(ref, o, u, fresh)
    live = o["length"] > 0
    dist = change.sum(1) + (earlier_change & live)
    require(
        not (dist == 1).any() and not change[~live].any(),
        "nontransitive spelling changes",
    )
    for a, b, eq in (
        (o, u, live & ~earlier_change),
        (o, c, live & ~change[:, 0]),
        (u, c, live & ~change[:, 1]),
    ):
        require(
            all(np.array_equal(a[name][eq], b[name][eq]) for name in (*paired.SOURCES, "length")),
            "equal spellings differ",
        )
    drift = {}
    for side, tape, old in zip(paired.SPELLINGS, (o, u), previous, strict=True):
        require(
            np.array_equal(tape["length"][live], old["length"][live]),
            "incompatible earlier lengths",
        )
        drift[side] = {}
        for key in paired.SOURCES:
            d = tape[key][live].astype(float) - old[key][live]
            drift[side][key] = dict(
                altered=int(np.count_nonzero(d)),
                rms=float(np.sqrt(np.mean(d * d))) if len(d) else None,
                max_abs=float(np.abs(d).max()) if len(d) else None,
            )
    health.update(
        previous_supported=int((previous[0]["length"] > 0).sum()),
        all_equal=int(((dist == 0) & live).sum()),
        two_distinct=int((dist == 2).sum()),
        all_distinct=int((dist == 3).sum()),
        canonical_changed_original=int(change[:, 0].sum()),
        canonical_changed_uniform=int(change[:, 1].sum()),
        drift_vs_37801=drift,
    )
    return health


def read(sha):
    """Verify the full producer, old controls and sealed triple before outcome access."""
    from scripts.discovery import canonical, uniform

    checked(Path(paired.__file__), PAIRED)
    checked(Path(density.__file__), paired.JUDGE)
    ref, base = density.read(paired.REFERENCE)
    density.verify_token_axis(ref["length"])
    prev = json.loads(
        grade.verified_bytes(paired.ROOT / "receipt.json", UNIFORM), object_pairs_hook=grade.unique
    )
    meta = json.loads(grade.verified_bytes(ROOT / "receipt.json", sha), object_pairs_hook=grade.unique)
    require(
        meta["schema"] == "casmi.discovery.canonical.v1"
        and meta["density"] == prev["density"] == paired.REFERENCE
        and meta["uniform"] == UNIFORM
        and meta["allow_promotion"] is False
        and meta["slots"] == prev["slots"] == grade.SLOTS
        and prev["producer"] == base["preparation"]["binding"]
        and re.fullmatch("[0-9a-f]{64}", meta["spelling"]),
        "wrong triple controls",
    )
    checked(Path(canonical.__file__), meta["code"])
    checked(Path(uniform.__file__), prev["code"])
    checked(ROOT / "triples.npz", meta["scores"])
    previous = uniform.load(UNIFORM)
    old_change = uniform.changed(UNIFORM)
    triples = canonical.load(sha)
    change = canonical.changed(sha)
    health = validate(ref, previous, old_change, triples, change)
    require(health["supported"] > 0, "no common support")
    return triples, change, ref["length"] > 0, health, meta


def mixture(uniform, canonical):
    """Integrate probabilities before taking a ratio. Preserve identical values exactly."""
    live = uniform["length"] > 0
    require(np.array_equal(live, canonical["length"] > 0), "mixture support mismatch")
    out = {}
    for k in ("prior", "native"):
        a = uniform[k].astype(np.float64)
        b = canonical[k].astype(np.float64)
        require(np.isfinite(a[live]).all() and np.isfinite(b[live]).all(), "nonfinite mixture")
        score = np.full(len(a), np.nan)
        score[live] = a[live]
        different = live & (a != b)
        score[different] = np.logaddexp(a[different], b[different]) - np.log(2.0)
        out[k] = score
    out["lift"] = out["native"] - out["prior"]
    return out


def sum_column(menu, v, valid):
    maximum = np.maximum.reduceat(np.where(valid, v, -np.inf), menu.start)
    col = np.zeros(len(v))
    col[valid] = 0.5 * np.arcsinh(v[valid] - maximum[menu.owner[valid]])
    return col


def build(menu, triples):
    """The base price and historical O/U controls are unchanged."""
    old, common, new = triples
    earlier, single = paired.build(menu, old, common)
    valid = old["length"] > 0
    require(np.array_equal(valid, new["length"] > 0), "canonical support mismatch")
    x = earlier.x.copy()
    base = x["direct"]
    add, raw = paired.transform(new, menu.owner, menu.start)
    for k, v in add.items():
        x[f"canonical/{k}"] = np.column_stack((base, 0.5 * ~valid, v))
    single.update({f"spelling/canonical/{k}": v for k, v in raw.items()})
    merged = mixture(common, new)
    single.update({f"spelling/mixture/{k}": v for k, v in merged.items()})
    # No averaged token length or additional missing-state distinction.
    for side in MIX:
        p, lift = (sum_column(menu, single[f"spelling/{side}/{k}"], valid) for k in ("prior", "lift"))
        x[f"{side}/sum_lift"] = np.column_stack((base, 0.5 * ~valid, lift))
        x[f"{side}/sum_joint"] = np.column_stack((base, 0.5 * ~valid, p, lift))
    require(len(x) == 22 and all(np.isfinite(v).all() for v in x.values()), "invalid new evidence")
    return choice_model.Menu(
        menu.owner, menu.start, x, dict.fromkeys(x, menu.outside["direct"]), menu.fallback
    ), single


def comparisons():
    out = []
    for split in paired.SPLITS:
        direct = f"{split}/direct"
        for side in DRAWINGS:
            out.extend((f"{split}/{side}/{k}", direct) for k in paired.METHODS)
        main = f"{split}/canonical/joint"
        out.extend((main, f"{split}/{side}/joint") for side in paired.SPELLINGS)
        out.append((main, f"{split}/canonical/prior"))
        for k in ("sum_joint", "sum_lift"):
            out.extend((f"{split}/{side}/{k}", direct) for side in MIX)
            out.extend((f"{split}/mixture/{k}", f"{split}/{side}/{k}") for side in MIX[:-1])
    for suffix in ("", "_token"):
        out.extend(
            (f"spelling/canonical/{k}{suffix}", f"spelling/uniform/{k}{suffix}")
            for k in (*paired.SOURCES, "lift")
        )
        native = f"spelling/canonical/native{suffix}"
        out.extend(
            (native, f"spelling/{k}{suffix}")
            for k in ("original/native", "canonical/prior", "canonical/free")
        )
    for k in ("native", "lift"):
        out.extend((f"spelling/mixture/{k}", f"spelling/{side}/{k}") for side in MIX[:-1])
    out.append(("spelling/mixture/lift", "spelling/mixture/native"))
    return out


def answer_cells(menu, truth, valid, change, cells):
    """Post-prediction subsets keep unsupported and absent targets out of both spellings."""
    supported = np.logical_or.reduceat(truth & valid, menu.start)
    result = cells.copy()
    for i, reference in enumerate(paired.SPELLINGS):
        altered = np.logical_or.reduceat(truth & valid & change[:, i], menu.start)
        for name, mask in (("changed", altered), ("equal", supported & ~altered)):
            for role in ("v13_C1C2", "c3"):
                result[f"{role}/{reference}/{name}"] = cells[role] & mask
    return result


def evaluate(menu, truth, masks, family, axes, active, cells, control, keys, order, singles):
    """Same historical price checks and emission order as the paired judge."""
    results, fits = {}, {}
    for split in paired.SPLITS:
        direct, ranked, fit = paired.fit(
            menu, truth, masks, family, axes[split], active, control["fits"][split]
        )
        if order is not None:
            label = "direct" if split == "panel" else "direct_library"
            require(np.array_equal(grade.order(menu.start, keys, direct), order[label]), "Direct order")
        results.update({f"{split}/{k}": v for k, v in ranked.items()})
        fits[split] = fit
    results.update(singles)
    credits = {k: v.credit for k, v in results.items()}
    views = {k: v[active] for k, v in cells.items() if v[active].any()}
    pairs = comparisons()
    intervals = grade.intervals(family[active], views, {k: v.rr[active] for k, v in credits.items()}, pairs)
    paired.verify_controls(intervals["scores"], control["scores"])
    changes = {
        f"{a} - {b}": {k: density.contrast(credits[a], credits[b], active & cells[k]) for k in views}
        for a, b in pairs
    }
    summary = density.summary(credits, cells, active)
    for label, arms in summary.items():
        use = cells[label] & active
        for name, values in arms.items():
            ranked = results[name]
            values.update(
                within_route=float(ranked.within_route[use].mean()),
                within_origin=float(ranked.within_origin[use].mean()),
            )
    return dict(paired=intervals, summary=summary, changes=changes, fits=fits)


def run(sha):
    from scripts.discovery import anchor, choice, choice_attribution, free_pricing, system_reach
    from scripts.v34 import slate_prior

    checked(Path(free_pricing.__file__), density.POPULATION)
    triples, change, reference_live, health, meta = read(sha)
    ids, keys, baseline = choice.numerical_menu()
    require(
        len(ids) == 845
        and len(keys) == 34615
        and choice.choice_observations.slot_hash(ids.gather(baseline.owner), keys) == grade.SLOTS,
        "changed Direct menu",
    )
    menu, single = build(baseline, triples)
    valid = triples[2]["length"] > 0
    del baseline, triples
    prior = slate_prior.load(grade.PRIOR)
    require(
        np.array_equal(menu.owner, prior["owner"])
        and np.array_equal(menu.start, prior["start"])
        and np.array_equal(menu.x["direct"][:, :6], prior["origin"]),
        "candidate order changed",
    )
    # No labels, library role, spelling-change flags or diagnostics enter any new evidence.
    historical, _ = anchor.controls()
    _, source_uid, order = grade.read_release(system_reach.POLICY)
    require(np.array_equal(ids, source_uid), "changed incumbent owner order")
    target, truth, family, axes, active, cells = free_pricing.population(ids, keys, menu)
    tags = paired.routes(ids, keys, menu, truth, target, prior)
    del prior
    masks = {
        k: density.formula_mask(menu, truth, values.astype(np.int64, copy=False))
        for k, values in (("formula", tags.formula), ("route", tags.generated), ("origin", tags.origin))
    }
    cells = answer_cells(menu, truth, valid, change, cells)
    singles = {k: paired.rank(menu, truth, masks, v) for k, v in single.items()}
    decoy = {
        k: paired.opposite(menu.start, valid & ~truth, tags.generated, v)
        for k, v in single.items()
        if k.endswith(("/prior", "/native", "/lift"))
    }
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
        report["roles"] = {}
        for label in ("v13_C1C2", "c3", "NP97", "masked_e180", "writer_only"):
            mask = use & cells[label]
            report["roles"][label] = dict(
                availability={
                    name: paired.availability(menu, truth, tags, reference_live, valid, change[:, i], mask)
                    for i, name in enumerate(paired.SPELLINGS)
                },
                generated_beats_catalogue={
                    k: float(np.nanmean(v[mask])) if np.isfinite(v[mask]).any() else None
                    for k, v in decoy.items()
                },
            )
        reports[mode] = report
    return dict(
        schema="casmi.discovery.canonical-grade.v1",
        allow_promotion=False,
        primary=reports["refit"]["paired"]["contrasts"][PRIMARY]["exact"],
        reports=reports,
        health=health,
        bindings=dict(
            receipt=sha,
            producer=meta["code"],
            scores=meta["scores"],
            spelling=meta["spelling"],
            density=paired.REFERENCE,
            uniform=UNIFORM,
            checkpoint=density.CHECKPOINT,
            slots=grade.SLOTS,
            controls=choice_attribution.PRIMARY,
            prices=system_reach.POLICY,
            population=density.POPULATION,
            prior=grade.PRIOR,
            contacts=choice.audit.MASK,
            judge=grade.sha(Path(__file__).read_bytes()),
            paired_judge=PAIRED,
            reference_judge=paired.JUDGE,
            route=paired.ROUTE,
            bootstrap=grade.sha(Path(grade.__file__).read_bytes()),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", required=True, help="Signed triple receipt digest")
    sha = parser.parse_args().sha
    require(re.fullmatch("[0-9a-f]{64}", sha), "invalid receipt digest")
    path = ROOT / f"grade_{sha}.json"
    require(not path.exists(), "already graded")
    with usage.Scope() as scope, threadpool_limits(limits=1, user_api="blas"):
        report = run(sha)
    report.update(usage=usage.process(), scope=scope.report())
    payload = json.dumps(report, allow_nan=False, indent=2) + "\n"
    with path.open("x") as f:
        f.write(payload)
    print(path, grade.sha(payload.encode()), report["usage"], report["primary"])
    primary = report["reports"]["refit"]["paired"]
    keys = [
        "libraries/direct",
        *(f"libraries/{k}/joint" for k in DRAWINGS),
        *(f"spelling/{k}/native" for k in DRAWINGS),
        *(f"spelling/{k}/lift" for k in MIX),
        "libraries/mixture/sum_lift",
    ]
    for role in ("exact", "v13_C1C2", "c3", "NP97", "masked_e180", "writer_only"):
        print(role, {k: round(primary["scores"][role][k], 6) for k in keys})


if __name__ == "__main__":
    main()
