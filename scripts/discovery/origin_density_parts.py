"""One frozen attribution of 37789's raw native likelihood, without any fit."""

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
    choice_attribution,
    free_pricing,
    origin_tilt,
    system_grade,
    system_reach,
)
from scripts.discovery import (
    origin_density_grade as grade,
)

FROZEN = "f8f9848d622c3a95f24fc31eae00a92ca5fe8a2326b79e4582ed35bd20be063f"
PATH = grade.OUT.with_name("frozen_parts.json")
PAIRS = [
    ("generated", "direct"),
    ("catalogue", "direct"),
    ("both", "direct"),
    ("both", "catalogue"),
    ("both", "generated"),
    ("generated", "catalogue"),
]


def project(menu, d, axis, family, active, base, coefficients):
    """Use the counts and immutable slopes of this exact outer receiving fit."""
    require(set(coefficients) == set(map(str, np.unique(axis[active]))), "missing receiving partition")
    owner = menu.owner
    origin = d.origins["route"]
    n = np.diff(np.r_[menu.start, len(owner)])
    both = base.copy()
    for label in np.unique(axis[active]):
        held = active & (axis == label)
        train = active & ~np.isin(family, family[held])
        fit = coefficients[str(label)]
        require(
            fit["outer"]
            == dict(
                train=int(train.sum()), test=int(held.sum()), purged=int((active & ~train & ~held).sum())
            ),
            "different receiving fold",
        )
        model = origin_tilt.Tilt(**fit["tilts"]["route_native"])
        slots = held[owner]
        both[slots] = origin_tilt.apply(
            model,
            n[held].cumsum() - n[held],
            origin[slots],
            base[slots],
            d.x["route_native"][slots],
            d.valid[slots],
        )
    generated = origin == 1
    require(np.array_equal(both[~d.valid], base[~d.valid]), "unsupported row updated")
    result = dict(
        direct=base,
        generated=np.where(generated, both, base),
        catalogue=np.where(generated, base, both),
        both=both,
    )
    return result


def mass_errors(owner, generated, scores):
    position = 2 * owner + generated
    observed = np.unique(position)

    def mass(z):
        out = np.full(int(position.max()) + 1, -np.inf)
        np.logaddexp.at(out, position, z)
        return out[observed]

    old = mass(scores["direct"])
    drift = {k: float(np.abs(mass(z) - old).max()) for k, z in scores.items()}
    require(max(drift.values()) < 1e-10, "origin mass changed")
    return drift


def readout(menu, keys, truth, target, origin, active, scores, group, cells, locked):
    """Use canonical expected RR and count literal winners in paid order."""
    keep = active[menu.owner]
    n = np.diff(np.r_[menu.start, len(keys)])[active]
    local = n.cumsum() - n
    owner = np.repeat(np.arange(len(n)), n)
    rr, rank, winner, hashes = {}, {}, {}, {}
    for name, score in scores.items():
        raw = metric.grouped_rr(local, truth[keep], score[keep])
        rr[name] = np.nan_to_num(raw, nan=0.0)
        ordered = system_grade.order(local, keys[keep], score[keep])
        hashes[name] = system_grade.sha(ordered.astype("S14").tobytes())
        match = ordered == target[active, None]
        rank[name] = np.where(match.any(axis=1), match.argmax(axis=1) + 1, 0)
        winner[name] = origin[keep][keys[keep] == ordered[owner, 0]]
        require(winner[name].shape == rank[name].shape, "incomplete winner binding")
    require(
        hashes["direct"] == locked["direct"] and hashes["both"] == locked["route_native"],
        "original paid slots differ",
    )
    table = free_pricing.summary(group[active], cells, rr, rank)
    for cell, row in table.items():
        mask = cells[cell]
        for name, arm in row["arms"].items():
            lost = mask & (rank["direct"] == 1) & (rank[name] != 1)
            saved = mask & (rank["direct"] != 1) & (rank[name] == 1)

            def transitions(changed, from_, to):
                return (
                    np.bincount(2 * winner[from_][changed] + winner[to][changed], minlength=4)
                    .reshape(2, 2)
                    .tolist()
                )

            arm["first_lost_by_origin"] = transitions(lost, "direct", name)
            arm["first_saved_by_origin"] = transitions(saved, name, "direct")
    return rr, dict(orders=hashes, changes=table)


def decomposition(values, axis):
    def z(k):
        return values[f"{axis}/{k}"]

    delta_g = z("generated") - z("direct")
    delta_c = z("catalogue") - z("direct")
    joint = z("both") - z("direct")
    interaction = joint - delta_g - delta_c
    return dict(
        interaction=interaction, generated=delta_g + 0.5 * interaction, catalogue=delta_c + 0.5 * interaction
    )


def judge(menu, d, keys, truth, target, group, axes, active, cells, old, frozen):
    views = {k: m[active] for k, m in cells.items() if m[active].any()}
    grades, contrasts, details = {}, [], {}
    for split, axis in axes.items():
        base = choice_attribution.reconstruct(menu, axis, old["fits"][split], "direct")
        locked = frozen["splits"][split]
        scores = project(menu, d, axis, group, active, base, locked["fits"])
        route = d.origins["route"]
        drift = mass_errors(menu.owner, route, scores)
        rr, part = readout(menu, keys, truth, target, route, active, scores, group, views, locked["orders"])
        grades.update({f"{split}/{k}": v for k, v in rr.items()})
        contrasts.extend((f"{split}/{a}", f"{split}/{b}") for a, b in PAIRS)
        details[split] = dict(**part, max_mass_drift=drift)
    current = system_grade.intervals(group[active], views, grades, contrasts)
    previous = frozen["paired"]
    require(current["counts"] == previous["counts"], "changed census")
    for split in axes:
        for cell, values in current["scores"].items():
            for key, prior in (("direct", "direct"), ("both", "route_native")):
                require(
                    abs(values[f"{split}/{key}"] - previous["scores"][cell][f"{split}/{prior}"]) < 1e-12,
                    f"changed original score {split}/{key}/{cell}",
                )
        details[split]["decomposition"] = {k: decomposition(v, split) for k, v in current["scores"].items()}
    return dict(paired=current, splits=details)


def run():
    locked = json.loads(system_grade.verified_bytes(grade.OUT, FROZEN), object_pairs_hook=system_grade.unique)
    source = locked["source"]
    checked(Path(grade.__file__), source["judge"]["sha256"])
    for name, entry in source["programs"].items():
        path = Path(("src/" if name.startswith("casmi.") else "") + name.replace(".", "/") + ".py")
        checked(path, entry["sha256"])
    require(
        source["tape"] == grade.TAPE
        and source["archive"] == choice_attribution.PRIMARY
        and source["controls"] == system_reach.POLICY
        and locked["allow_promotion"] is False,
        "unexpected input",
    )
    ids, keys, menu, d, support, proof, supported = grade.prepare(grade.TAPE)
    require(support == locked["support"] and source["scores"] == proof["scores"], "changed support")
    old, _ = anchor.controls()
    target, truth, group, axes, variants, cells = free_pricing.population(ids, keys, menu)
    route = d.origins["route"]
    cells.update(
        all_supported=np.logical_and.reduceat(supported, menu.start),
        all_eligible=np.logical_and.reduceat(d.valid, menu.start),
        eligible_answer=np.logical_or.reduceat(truth & d.valid, menu.start),
        unsupported_answer=np.logical_or.reduceat(truth & ~supported, menu.start),
        missing_answer=~np.logical_or.reduceat(truth, menu.start),
        generated_answer=np.logical_or.reduceat(truth & (route == 1), menu.start),
        catalogue_answer=np.logical_or.reduceat(truth & (route == 0), menu.start),
    )
    reports = {
        variant: judge(
            menu, d, keys, truth, target, group, axes, use, cells, old[variant], locked["reports"][variant]
        )
        for variant, use in variants.items()
    }
    return dict(
        schema="casmi.discovery.origin-density-parts.v1",
        scope="Post-read decomposition of frozen raw native scores. Development only.",
        allow_promotion=False,
        source=FROZEN,
        judge=receipt.file_digest(Path(__file__)),
        transition_axes="rows true origin, columns wrong origin. Both axes catalogue then generated.",
        reports=reports,
    )


if __name__ == "__main__":
    require(not PATH.exists() and not PATH.is_symlink(), "already decomposed")
    with usage.Scope() as scope, threadpool_limits(limits=1, user_api="blas"):
        doc = run()
    doc["usage"] = dict(process=usage.process(), scope=scope.report())
    json.dumps(doc, allow_nan=False)
    receipt.write(PATH, doc)
    print(json.dumps(dict(digest=receipt.file_digest(PATH), usage=doc["usage"])))
    result = doc["reports"]["refit"]["paired"]
    for k in ("exact", "v13_C1C2", "c3", "NP97", "writer_only"):
        print(
            k,
            {
                name: round(value, 7)
                for name, value in result["scores"][k].items()
                if name.startswith("libraries/")
            },
        )
