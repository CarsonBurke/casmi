"""Held-library and merged-family grade on frozen Direct and canonical V5 support."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import (
    anchor,
    canonical_grade,
    choice_attribution,
    density_grade,
    direct_issue,
    free_pricing,
    generated_order,
    rival_order,
    system_grade,
    system_reach,
)
from scripts.discovery import generated_order_grade as slots
from scripts.discovery import origin_density_grade as original
from scripts.discovery import origin_density_parts as parts

OUT = Path("data/tmp/discovery_rival_order_20261211/receipt.json")
CANONICAL = "ca167e72a6cd71b6d768377784df023a71e19a33be02e142debab4f47b22949a"
READ = "65767b5454664d21f0e9242ee1b06a4b123c4ebec91d83ed0401db34f85cd739"
PREVIOUS = "b3ef5cf3921d840d6a3b15e8460455349e621620afb9a56bb512c125e23120dc"
OTHERS = ("slots", "nslot", "raw", "raw_plus", "shared")
COMPARE = [("rival", k) for k in ("direct", "native", *OTHERS)] + [(k, "direct") for k in OTHERS]
PRIMARY = "libraries/rival - libraries/direct"


def authenticated(path, sha):
    doc = json.loads(system_grade.verified_bytes(path, sha), object_pairs_hook=system_grade.unique)
    require(doc["allow_promotion"] is False, "changed development scope")
    return doc


def prepare():
    """Verify historical programs and issues. No grade cells or corrections in design."""
    old = authenticated(slots.OUT, PREVIOUS)
    locked = authenticated(original.OUT, parts.FROZEN)
    read = authenticated(canonical_grade.ROOT / f"grade_{CANONICAL}.json", READ)
    source = locked["source"]
    bind = read["bindings"]
    require(
        source["archive"] == bind["controls"] == choice_attribution.PRIMARY
        and source["controls"] == bind["prices"] == system_reach.POLICY
        and source["slots"] == bind["slots"] == system_grade.SLOTS
        and source["prior"] == bind["prior"] == system_grade.PRIOR
        and source["tape"] == bind["density"] == original.TAPE
        and old["source"]["native"] == parts.FROZEN
        and old["source"]["scores"] == source["scores"]
        and bind["receipt"] == CANONICAL,
        "wrong previous scoring controls",
    )
    for dig, prog in (
        (old["source"]["judge"], slots),
        (old["source"]["policy"], generated_order),
        (source["judge"], original),
    ):
        checked(Path(prog.__file__), dig["sha256"])
    checked(Path(canonical_grade.__file__), bind["judge"])
    checked(Path(parts.__file__), slots.RUNNER)
    for name, entry in source["programs"].items():
        checked(
            Path(("src/" if name.startswith("casmi.") else "") + name.replace(".", "/") + ".py"),
            entry["sha256"],
        )
    ids, keys, menu, d, support, proof, _ = original.prepare(original.TAPE)
    require(support == locked["support"] and proof["scores"] == source["scores"], "changed Direct or S")
    triples, _, _, health, meta = canonical_grade.read(CANONICAL)
    require(meta["scores"] == bind["scores"] and health == read["health"], "changed canonical support")
    canonical = triples[2]
    edges = rival_order.design(menu.start, d.origins["route"] == 1, menu.x["direct"], canonical)
    require(np.array_equal(edges.owner, menu.owner), "wrong pair owners")
    return ids, keys, menu, d, edges, canonical["native"].astype(float), support, old, locked, read


def ranked_native(menu, keys, native):
    """N alone abstains when unobserved, Nslot puts those rows last within the generated stream."""
    valid = np.isfinite(native)
    floor = float(native[valid].min()) - 1.0
    z = np.where(valid, native, floor)
    paid = system_grade.order(menu.start, keys, z)
    available = np.add.reduceat(valid.astype(int), menu.start)
    paid[np.arange(paid.shape[1])[None, :] >= available[:, None]] = ""
    return z, paid


def paid_rank(issued, target):
    match = issued == target[:, None]
    return np.where(match.any(axis=1), match.argmax(axis=1) + 1, 0)


def evaluate(
    menu, d, edges, native, keys, target, truth, family, axis, active, views, base_fits, frozen, old
):
    """Score every model against the same real rivals before inspecting answer subsets."""
    route = edges.generated
    base = choice_attribution.reconstruct(menu, axis, base_fits, "direct")
    prev = parts.project(menu, d, axis, family, active, base, frozen["fits"])["both"]
    new, fitted = rival_order.crossfit(edges, truth, family, axis, active, base)
    for label, fit in fitted.items():
        require(all(fit[k] == base_fits[label][k] for k in ("train", "test", "purged")), "repartition")
    nslot, npaid = ranked_native(menu, keys, native)
    methods = dict(direct=base, slots=prev, nslot=nslot, **new)
    rr, ranks, hashes, audit, within, voted = {}, {}, {}, {}, {}, {}
    for name, z in methods.items():
        p, issued, audit[name] = slots.positions(menu, keys, route, base, z, active)
        if name == "direct":
            require(np.array_equal(p.order, p.direct), "Direct order mismatch")
            upper, attainable = slots.ceiling(menu, truth, route, base, p.direct)
        hashes[name] = system_grade.sha(issued[active].astype("S14").tobytes())
        if name in ("direct", "slots"):
            require(hashes[name] == old["orders"][name], "historical emitted order mismatch")
        rr[name] = np.nan_to_num(metric.grouped_rr(menu.start, truth, p.logits), nan=0.0)[active]
        ranks[name] = paid_rank(issued, target)[active]
        require(
            np.array_equal(rr[name][~views["generated_answer"]], rr["direct"][~views["generated_answer"]])
            and np.array_equal(
                ranks[name][~views["generated_answer"]], ranks["direct"][~views["generated_answer"]]
            )
            and (rr[name] <= upper[active] + 1.0e-12).all(),
            "catalogue or absent answer moved, or exceeded position oracle",
        )
        # Compare against generated alternatives alone under inherited D tie bands.
        within[name] = density_grade.credit(menu, truth, route, p.logits).same[active]
        voted[name] = d.origins["nomination"][p.order[menu.start]][active] == 2
    rr["native"] = density_grade.credit(menu, truth, route, native).rr[active]
    ranks["native"] = paid_rank(npaid, target)[active]
    rr["upper"], ranks["upper"] = upper[active], attainable[active]
    changes = free_pricing.summary(family[active], views, rr, ranks)
    for key, mask in views.items():
        represented = mask & views["generated_answer"]
        for name in methods:
            first = ranks[name] == 1
            old_first = ranks["direct"] == 1
            changes[key]["arms"][name].update(
                within_generated=float(within[name][represented].mean()) if represented.any() else None,
                writer_only_leading=int(voted[name][mask].sum()),
                first_lost_to_writer_only=int((mask & old_first & ~first & voted[name]).sum()),
            )
    return rr, dict(fits=fitted, changes=changes, orders=hashes, audit=audit)


def judge(
    menu, d, edges, native, keys, target, truth, family, axes, active, cells, archive, frozen, old, read
):
    views = {k: v[active] for k, v in cells.items() if v[active].any()}
    scores, details, comparisons = {}, {}, []
    for split, axis in axes.items():
        rr, details[split] = evaluate(
            menu,
            d,
            edges,
            native,
            keys,
            target,
            truth,
            family,
            axis,
            active,
            views,
            archive["fits"][split],
            frozen["splits"][split],
            old["splits"][split],
        )
        scores.update({f"{split}/{k}": v for k, v in rr.items()})
        comparisons.extend((f"{split}/{a}", f"{split}/{b}") for a, b in COMPARE)
    paired = system_grade.intervals(family[active], views, scores, comparisons)
    for cell, values in paired["scores"].items():
        for split in axes:
            for policy in ("direct", "slots", "upper"):
                key = f"{split}/{policy}"
                require(abs(values[key] - old["paired"]["scores"][cell][key]) < 1.0e-12, "S grade mismatch")
            if cell in read["paired"]["scores"]:
                baseline = read["paired"]["scores"][cell]["spelling/canonical/native"]
                require(abs(values[f"{split}/native"] - baseline) < 1.0e-12, "N grade mismatch")
    return dict(paired=paired, splits=details)


def run():
    ids, keys, menu, d, edges, native, support, old, locked, read = prepare()
    archive, _ = anchor.controls()
    target, truth, family, axes, population, cells = free_pricing.population(ids, keys, menu)
    gen = np.logical_or.reduceat(truth & edges.generated, menu.start)
    cells.update(
        generated_answer=gen,
        generated_members=gen & cells["v13_C1C2"],
        catalogue_answer=np.logical_or.reduceat(truth & ~edges.generated, menu.start),
        missing_answer=~np.logical_or.reduceat(truth, menu.start),
    )
    reports = {
        k: judge(
            menu,
            d,
            edges,
            native,
            keys,
            target,
            truth,
            family,
            axes,
            mask,
            cells,
            archive[k],
            locked["reports"][k],
            old["reports"][k],
            read["reports"][k],
        )
        for k, mask in population.items()
    }
    return dict(
        schema="casmi.discovery.rival-order.v1",
        allow_promotion=False,
        scope="Conditional pricing diagnostic on exposed development owners",
        primary=reports["refit"]["paired"]["contrasts"][PRIMARY]["exact"],
        reports=reports,
        support=dict(**support, pairs=len(edges.left), canonical_supported=int(np.isfinite(native).sum())),
        source=dict(
            direct=choice_attribution.PRIMARY,
            slots=system_grade.SLOTS,
            previous=PREVIOUS,
            native=parts.FROZEN,
            canonical=CANONICAL,
            canonical_grade=READ,
            judge=receipt.file_digest(Path(__file__)),
            code={
                m.__name__: receipt.file_digest(Path(m.__file__))
                for m in (
                    direct_issue,
                    rival_order,
                    choice_attribution,
                    slots,
                    generated_order,
                    metric,
                    system_grade,
                )
            },
        ),
    )


if __name__ == "__main__":
    require(not OUT.parent.exists() and not OUT.parent.is_symlink(), "already graded")
    with usage.Scope() as scope, threadpool_limits(limits=1, user_api="blas"):
        result = run()
    result["usage"] = dict(process=usage.process(), scope=scope.report())
    json.dumps(result, allow_nan=False)
    OUT.parent.mkdir(parents=True, exist_ok=False)
    receipt.write(OUT, result)
    print(json.dumps(dict(digest=receipt.file_digest(OUT), usage=result["usage"], primary=result["primary"])))
