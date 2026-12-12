"""Authenticate published rankings and emit retrospective conflict aggregates, without fitting."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from casmi.eval.replay import require
from scripts.discovery import rival_ceiling as rc
from scripts.discovery import system_grade as judge

ROOT = Path("data/tmp/discovery_rival_ceiling_20261211")
ISSUE = "ca167e72a6cd71b6d768377784df023a71e19a33be02e142debab4f47b22949a"
GRADE = "65767b5454664d21f0e9242ee1b06a4b123c4ebec91d83ed0401db34f85cd739"
PREP = "f32c8ef004988237938c3f1ad2a04d02defe3768c66f0e81d4bd4891620fa5b4"
NAMES = {
    "D": "libraries/direct",
    "J": "libraries/canonical/joint",
    "DF": "libraries/canonical/free",
    "DN": "libraries/canonical/native",
    "N": "spelling/canonical/native",
    "F": "spelling/canonical/free",
    "P": "spelling/canonical/prior",
}
PRIMARY = ("v13_C1C2", "c3", "NP97", "masked_e180", "writer_only")
SLICES = (
    *PRIMARY,
    "np_shared",
    "np_writer_only",
    "e180_shared",
    "e180_writer_only",
    "member_shared",
    "member_writer_only",
    "v13_writer_only_c3",
)


def digest(module):
    return judge.sha(Path(module.__file__).read_bytes())


def signed(path, sha):
    return json.loads(judge.verified_bytes(path, sha), object_pairs_hook=judge.unique)


def formulas(start, support):
    from scripts.discovery import density

    p = signed(density.PREP / "prep.json", PREP)
    require(p["schema"] == "casmi.discovery.density.input.v1", "wrong formula preparation")

    def load(name):
        filename = f"{name}.npy"
        pin = p["files"][filename]
        raw = judge.verified_bytes(density.PREP / filename, pin["sha256"])
        require(len(raw) == pin["bytes"], "unexpected formula bytes")
        return np.load(io.BytesIO(raw), allow_pickle=False)

    index, table, slots, group = map(load, ("index", "formula", "slot_owner", "owner"))
    # Encoder order is a permutation of menu owners. Authenticate both the
    # slot projection and the per-owner grouping instead of equating the IDs.
    require(
        judge.sha(slots) == density.PROJECTION["owner"]
        and np.array_equal(np.flatnonzero(np.r_[True, np.diff(slots) != 0]), start)
        and np.array_equal(np.sort(slots[start]), np.arange(len(start)))
        and (index >= 0).sum() == 34454,
        "formula slot alignment",
    )
    return rc.formula_axis(index, table, group, slots, support)


def load():
    from scripts.discovery import (
        anchor,
        canonical,
        choice,
        density_grade,
        free_pricing,
    )
    from scripts.discovery import (
        canonical_grade as cg,
    )
    from scripts.discovery import (
        choice_attribution as attr,
    )
    from scripts.discovery import (
        uniform_grade as paired,
    )
    from scripts.v34 import slate_prior

    record = signed(cg.ROOT / f"grade_{ISSUE}.json", GRADE)
    pin = record["bindings"]
    producer = signed(cg.ROOT / "receipt.json", ISSUE)
    expected = dict(
        receipt=ISSUE,
        producer=digest(canonical),
        scores=producer["scores"],
        slots=judge.SLOTS,
        judge=digest(cg),
        paired_judge=digest(paired),
        reference_judge=digest(density_grade),
        controls=attr.PRIMARY,
        prior=judge.PRIOR,
        contacts=choice.audit.MASK,
        population=digest(free_pricing),
        bootstrap=digest(judge),
        route=paired.ROUTE,
        density=paired.REFERENCE,
        uniform=cg.UNIFORM,
    )
    require(
        record["schema"] == "casmi.discovery.canonical-grade.v1"
        and record["allow_promotion"] is False
        and all(pin[k] == v for k, v in expected.items()),
        "changed canonical-grade binding",
    )
    archive = record["reports"]["refit"]
    tape = canonical.load(ISSUE)[2]
    valid = tape["length"] > 0
    ids, keys, menu = choice.numerical_menu()
    prior = slate_prior.load(judge.PRIOR)
    require(
        len(ids) == 845
        and len(keys) == 34615
        and valid.sum() == 34452
        and choice.choice_observations.slot_hash(ids.gather(menu.owner), keys) == judge.SLOTS
        and np.array_equal(menu.owner, prior["owner"])
        and np.array_equal(menu.start, prior["start"])
        and np.array_equal(menu.x["direct"][:, :6], prior["origin"]),
        "wrong candidate projection",
    )
    formula = formulas(menu.start, valid)
    features, raw = paired.transform(tape, menu.owner, menu.start)
    for name in ("joint", "native", "free"):
        menu.x[f"canonical/{name}"] = np.column_stack((menu.x["direct"], 0.5 * ~valid, features[name]))
    historical, _ = anchor.controls()
    target, truth, family, axes, active, cells = free_pricing.population(ids, keys, menu)
    tags = paired.routes(ids, keys, menu, truth, target, prior)
    use, axis = active["refit"], axes["libraries"]
    require(
        use.sum() == 839
        and len(np.unique(family[use])) == 578
        and [int(cells[k][use].sum()) for k in PRIMARY] == [604, 235, 94, 141, 31],
        "wrong population",
    )
    d, aug = historical["refit"]["fits"]["libraries"], archive["fits"]["libraries"]
    density_grade.check_splits(d, aug, axis, family, use)
    scores = {}
    for k, v in NAMES.items():
        method = v.split("/", 1)[1]
        if k == "D":
            scores[k] = attr.reconstruct(menu, axis, d, method)
        elif v.startswith("libraries/"):
            scores[k] = attr.reconstruct(menu, axis, aug, method)
        else:
            scores[k] = raw[method.split("/")[-1]]
        require(
            np.array_equal(np.isfinite(scores[k]), valid if k in ("P", "F", "N") else np.ones_like(valid)),
            "unsupported scores",
        )
    scores["matched"] = np.where(valid, scores["D"], np.nan)
    s = rc.Slate.make(menu.owner, keys, truth, formula, tags.generated, tags.origin)
    require(np.array_equal(s.start, menu.start), "wrong slate starts")
    ranks = {k: rc.rank(s, v) for k, v in scores.items()}
    for k, v in scores.items():
        rr = np.nan_to_num(metric.grouped_rr(s.start, s.truth, v))
        np.testing.assert_array_equal(rr, ranks[k].rr)
    return s, ranks, tags.formula, use, cells, family, archive, pin


def verify(s, ranks, old, use, cells, archive):
    """All comparisons run against the original formula IDs for replication only."""
    differences = []
    for k, label in NAMES.items():
        r = ranks[k]
        arrays = dict(
            rr=r.rr,
            first=r.first,
            paid=r.paid,
            same=r.within(s, s.equal(old)),
            within_route=r.within(s, s.equal(s.route)),
            within_origin=r.within(s, s.equal(s.origin)),
        )
        for cell in archive["summary"]:
            if cell not in cells:
                continue
            published = archive["summary"][cell][label]
            for field, v in arrays.items():
                x = v[use & cells[cell]]
                mean = x.sum() if field in ("first", "paid") else x.mean()
                differences.append(abs(mean - published[field]))
        exact = sum(
            w * r.rr[use & cells[cell]].mean() for w, cell in zip((0.85, 0.15), PRIMARY[:2], strict=True)
        )
        differences.append(abs(exact - archive["paired"]["scores"]["exact"][label]))
    require(len(differences) >= 210 and max(differences) < 1e-12, "failed historical reproduction")
    return dict(checks=len(differences), max_abs_error=float(max(differences)))


def describe(s, ranks, old, weights):
    """Compare within-formula grades only where the historical and actual masks are both defined."""
    selected = weights > 0
    known = s.formula >= 0
    same = known & s.equal(s.formula)
    comparable = known[s.row]
    out = {}
    for k, r in ranks.items():
        live = selected & r.eligible
        previous = r.within(s, s.equal(old))
        matched_before = r.within(s, known & s.equal(old)) * comparable
        matched_now = r.within(s, same) * comparable
        out[k] = dict(
            rr=float(weights @ r.rr),
            literal=float(weights @ r.literal),
            first=int((selected & (r.position == 1)).sum()),
            paid=int((selected & (r.literal > 0)).sum()),
            retained=int(live.sum()),
            tied=int((selected & (s.count(r.tied) > 0)).sum()),
            same_historical=float(weights @ previous),
            same_historical_known_only=float(weights @ matched_before),
            same_signed_known_only=float(weights @ matched_now),
            same_different=int((selected & (matched_now != matched_before)).sum()),
        )
    return out


def intervals(family, use, cells, effects):
    scores = {"zero": np.zeros(use.sum())}
    for arm, e in effects.items():
        for field in ("expected", "exchanges"):
            for name, value in e[field].items():
                if name == "union_gain" and arm == "F":
                    continue
                scores[f"{arm}/{name}"] = value[use]
    views = {k: cells[k][use] for k in PRIMARY}
    pairs = [(name, "zero") for name in scores if name != "zero"]
    report = judge.intervals(family[use], views, scores, pairs)
    return {k.removesuffix(" - zero"): v for k, v in report["contrasts"].items()}


def run():
    s, ranks, old, use, cells, family, archive, pin = load()
    checks = verify(s, ranks, old, use, cells, archive)
    effects = {arm: rc.effects(s, ranks, arm) for arm in ("N", "F")}
    scopes = {
        k: use & mask
        for k, mask in cells.items()
        if (k in SLICES or k.startswith("library/")) and mask[use].any()
    }
    weights = {k: v / v.sum() for k, v in scopes.items()}
    weights["all"] = use / use.sum()
    weights["exact"] = 0.85 * weights["v13_C1C2"] + 0.15 * weights["c3"]
    groups = {}
    for key, w in weights.items():
        groups[key] = dict(
            n=int((w > 0).sum()),
            families=int(len(np.unique(family[w > 0]))),
            scores=describe(s, ranks, old, w),
            **{arm: rc.summarize(ranks, arm, e, w) for arm, e in effects.items()},
        )
    return dict(
        schema="casmi.discovery.rival-ceiling.v1",
        allow_promotion=False,
        label_assisted=True,
        bindings=dict(
            grade=GRADE,
            preparation=PREP,
            source=pin,
            analysis=digest(rc),
            reader=judge.sha(Path(__file__).read_bytes()),
        ),
        verification=checks,
        drift=dict(projection=rc.drift(s, old, np.ones_like(use)), refit=rc.drift(s, old, use)),
        draws=judge.DRAWS,
        intervals=intervals(family, use, cells, effects),
        groups=groups,
    )


def main():
    path = ROOT / "receipt.json"
    require(not ROOT.is_symlink() and not path.exists(), "aggregate already exists or linked")
    with usage.Scope() as scope, threadpool_limits(limits=1, user_api="blas"):
        result = run()
    result.update(usage=usage.process(), scope=scope.report())
    raw = (json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    ROOT.mkdir(exist_ok=True)
    with path.open("xb") as f:
        f.write(raw)
    print(path, judge.sha(raw), len(raw), result["verification"], result["usage"], result["scope"])
    print(result["drift"])
    for k in ("exact", "all", *PRIMARY):
        g = result["groups"][k]
        print(k, g["n"], {name: round(x["rr"], 6) for name, x in g["scores"].items()})
        for arm in ("N", "F"):
            x = g[arm]
            print(arm, x["wins"], x["losses"], x["first_win"], x["first_loss"], x["expected"])


if __name__ == "__main__":
    main()
