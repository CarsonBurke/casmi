"""External judge for source-mask training on fixed development observations."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import (
    anchor,
    canonical_grade,
    choice,
    choice_attribution,
    density_grade,
    free_pricing,
    inverse_mechanism,
    system_reach,
    uniform_grade,
)
from scripts.discovery import (
    source_mask as model,
)
from scripts.discovery import (
    system_grade as grade,
)

PIN = "ca167e72a6cd71b6d768377784df023a71e19a33be02e142debab4f47b22949a"
GRADE = "65767b5454664d21f0e9242ee1b06a4b123c4ebec91d83ed0401db34f85cd739"
PINS = {
    canonical_grade: "8baff788dada2264dcb5b0821c0d63711801886fb0f8457baa1d2082b060b148",
    choice_attribution: "e533913aa9f6cb5b7d88632ce8e04558fe1e39968f9602f39bea0e88d42c50c8",
    choice.base: "6c523f512ef7c896483b196aa2c9227c071cb12d4cbe075014c23d8b597849c6",
    grade: "d6e63c69103c8b70d1c3b845f7820b0f55baea01ccbc9ee5a0a99f59828336b1",
    free_pricing: density_grade.POPULATION,
}
ROOT = Path("data/tmp/discovery_source_mask_20261211")
PRIMARY = f"{model.MASKED} - {model.NATIVE}"


def prepare():
    """Authenticate the numerical design and every omission before reading answers."""
    from scripts.v34 import slate_prior

    for module, sha in PINS.items():
        checked(Path(module.__file__), sha)
    triples, _, _, health, meta = canonical_grade.read(PIN)
    require(health["supported"] == 34452, "different triple support")
    old, _ = anchor.controls()
    previous = json.loads(
        grade.verified_bytes(canonical_grade.ROOT / f"grade_{PIN}.json", GRADE),
        object_pairs_hook=grade.unique,
    )
    require(
        previous["allow_promotion"] is False
        and previous["bindings"]["receipt"] == PIN
        and previous["bindings"]["controls"] == choice_attribution.PRIMARY
        and previous["bindings"]["contacts"] == choice.audit.MASK
        and previous["bindings"]["scores"] == meta["scores"],
        "unbound controls",
    )
    ids, d, union, table, _ = choice.choice_inputs.inputs()
    keys = union[d.retain]
    owner = d.owner[d.retain]
    start = np.flatnonzero(np.r_[True, np.diff(owner)])
    with np.load(checked(choice.choice_observations.TARGET, grade.OBSERVATIONS), allow_pickle=False) as obs:
        require(
            obs["slots"].item() == grade.SLOTS == choice.choice_observations.slot_hash(table["uid"], keys),
            "changed observations",
        )
        inverse = obs["direct"][:, :4].astype(float)
    search = np.isfinite(d.base[d.retain])
    require(
        np.allclose(inverse[search, 0], table["s_ret"].to_numpy()[search], atol=3e-5, rtol=0),
        "inverse precision",
    )
    physical = table.select("log_p_ppm", "log_p_iso", "log_L_E").to_numpy()
    native = uniform_grade.transform(triples[2], owner, start)[0]["native"]
    extra = np.column_stack((0.5 * (triples[2]["length"] == 0), native))
    menu, views = model.prepare(d, physical, inverse, extra)
    prior = slate_prior.load(grade.PRIOR)
    _, issued, order = grade.read_release(system_reach.POLICY)
    require(
        len(ids) == 845
        and len(keys) == 34615
        and np.array_equal(issued, ids)
        and np.array_equal(prior["owner"], menu.owner)
        and np.array_equal(prior["start"], menu.start)
        and np.array_equal(prior["origin"], menu.x[model.DIRECT][:, :6])
        and all(np.array_equal(grade.order(start, keys, prior[k]), order[k]) for k in grade.CONTROLS),
        "changed reference issue",
    )
    return ids, keys, menu, views, old["refit"], previous["reports"]["refit"]


def fit_folds(menu, views, truth, family, axis, active, direct, native):
    """Each fold sees one factual owner and only its own omissions after the family veto."""
    fits = {}
    state = {k: np.zeros((len(active), 2)) for k in model.ARMS}
    writer = np.logical_or.reduceat(truth & (menu.x[model.DIRECT][:, 2] == 1), menu.start)
    missing = ~np.logical_or.reduceat(truth, menu.start)
    for label in np.unique(axis[active]):
        key = str(label)
        held = active & (axis == label)
        train = active & ~np.isin(family, family[held])
        counts = dict(
            train=int(train.sum()), test=int(held.sum()), purged=int((active & ~held & ~train).sum())
        )
        require(
            train.any()
            and not (train & held).any()
            and all(direct[key][k] == native[key][k] == n for k, n in counts.items()),
            "historical purge drift",
        )
        clean = np.array(native[key]["weights"][model.NATIVE])
        prices, diagnostic = model.fit_partition(menu, views, train, truth, clean)
        prices[model.NATIVE] = clean
        prices[model.DIRECT] = np.array(direct[key]["weights"][model.DIRECT])
        totals = {}
        for arm, beta in prices.items():
            odds, absent = model.masses(menu, arm, beta)
            totals[arm] = float(expit(odds[train]).sum())
            state[arm][held] = np.column_stack((expit(odds[held]), absent[held]))
        require(
            abs(totals[model.NATIVE] - totals[model.CORRECTED]) < 1e-7
            and abs(diagnostic["effective_owners"] - train.sum()) < 1e-8,
            "rate or owner weight drift",
        )
        fits[key] = dict(
            **counts,
            **diagnostic,
            train_writer_answers=int(writer[train].sum()),
            held_writer_answers=int(writer[held].sum()),
            train_forecast=totals,
            weights={k: v.tolist() for k, v in prices.items()},
        )
    scores = {k: choice_attribution.reconstruct(menu, axis, fits, k) for k in model.ARMS}
    return fits, scores, state, writer, missing


def mechanisms(menu, active, cells, truth, axis, fits, scores):
    """Changes to the answer's margin against the *same* strongest clean N rival."""
    rival = inverse_mechanism.strongest_wrong(menu.start, menu.owner, truth, scores[model.NATIVE])
    answer = np.maximum.reduceat(np.where(truth, np.arange(len(truth)), -1), menu.start)
    x = menu.x[model.NATIVE]
    blocks = {
        "search_rank_gap": [0, 1],
        "source": [2, 4],
        "writer_rank": [3, 5],
        "inverse": [6, 7, 8, 9, 13, 14],
        "search_physics": [10, 11, 12, 15],
        "native": [16, 17, 18],
    }
    diff = np.zeros_like(x)
    for label in np.unique(axis[active]):
        params = fits[str(label)]["weights"]
        rows = (axis == label)[menu.owner] & ~np.isfinite(menu.fallback)
        diff[rows] = x[rows] * (np.array(params[model.MASKED][:19]) - params[model.NATIVE][:19])
    require(
        np.allclose(diff.sum(1), scores[model.MASKED] - scores[model.NATIVE], rtol=0, atol=1e-10),
        "incomplete margin accounting",
    )
    out = {}
    for label, mask in cells.items():
        use = active & mask & (answer >= 0)
        if not use.any():
            continue
        p, q = answer[use], rival[use]
        base = scores[model.NATIVE][p] - scores[model.NATIVE][q]
        movement = diff[p] - diff[q]
        shifted = base + movement.sum(1)
        out[label] = dict(
            n=len(p),
            base=float(base.mean()),
            modified=float(shifted.mean()),
            crossed_up=int(((base < 0) & (shifted > 0)).sum()),
            crossed_down=int(((base > 0) & (shifted < 0)).sum()),
            budget={name: float(movement[:, cols].sum(1).mean()) for name, cols in blocks.items()},
        )
    return out


def diagnostics(cells, active, state, writer, missing):
    def summarize(mask):
        observed = np.column_stack((writer[mask], missing[mask]))
        return dict(
            observed=observed.sum(0).tolist(),
            forecasts={k: probs[mask].sum(0).tolist() for k, probs in state.items()},
            brier={k: ((probs[mask] - observed) ** 2).mean(0).tolist() for k, probs in state.items()},
        )

    return {name: summarize(mask & active) for name, mask in cells.items()}


def run():
    ids, keys, menu, views, old, reference = prepare()
    target, truth, family, axes, modes, all_cells = free_pricing.population(ids, keys, menu)
    active = modes["refit"]
    axis = axes["libraries"]
    require(active.sum() == 839 and len(np.unique(family[active])) == 578, "changed eligible owners")
    cells = {k: m for k, m in all_cells.items() if (active & m).any()}
    fits, scores, state, writer, missing = fit_folds(
        menu, views, truth, family, axis, active, old["fits"]["libraries"], reference["fits"]["libraries"]
    )
    require((writer & active).sum() == 31 and (missing & active).sum() == 52, "different missed support")
    credits, orders, literal, rr = {}, {}, {}, {}
    for name, z in scores.items():
        require(np.isfinite(z).all(), "incomplete predictions")
        rr[name] = np.nan_to_num(metric.grouped_rr(menu.start, truth, z))[active]
        credits[name] = density_grade.credit(menu, truth, np.ones_like(truth), z)
        require(np.allclose(credits[name].rr[active], rr[name], rtol=0, atol=1e-14), "metric disagreement")
        ordered = grade.order(menu.start, keys, z)[active]
        orders[name] = grade.sha(ordered.astype("S14").tobytes())
        paid = grade.paid(ordered, target[active])
        literal[name] = dict(mean=float(paid.mean()), changed_ties=int((abs(paid - rr[name]) > 1e-12).sum()))
    contrasts = [(b, a) for a, b in combinations(model.ARMS, 2)]
    intervals = grade.intervals(family[active], {k: m[active] for k, m in cells.items()}, rr, contrasts)
    for label, results in intervals["scores"].items():
        for arm in (model.DIRECT, model.NATIVE):
            control = reference["paired"]["scores"][label][f"libraries/{arm}"]
            require(abs(results[arm] - control) < 1e-12, f"37820 drift {arm} {label}")
    changes = {}
    for a, b in contrasts:
        effect = {}
        for k, mask in cells.items():
            row = density_grade.contrast(credits[a], credits[b], active & mask)
            row.pop("same_delta")
            effect[k] = row
        changes[f"{a} - {b}"] = effect
    totals = {
        label: {k: dict(first=v["first"], paid=v["paid"]) for k, v in arms.items()}
        for label, arms in density_grade.summary(credits, cells, active).items()
    }
    return dict(
        schema="casmi.discovery.source_mask.v1",
        allow_promotion=False,
        bindings=dict(
            triple=PIN,
            controls=GRADE,
            population=density_grade.POPULATION,
            contacts=choice.audit.MASK,
            direct=choice_attribution.PRIMARY,
            components={module.__name__: sha for module, sha in PINS.items()},
            trainer=grade.sha(Path(model.__file__).read_bytes()),
            judge=grade.sha(Path(__file__).read_bytes()),
        ),
        design=dict(
            eligible_slots=int(active[menu.owner].sum()),
            shared=int((active[views.owner] & (views.removed >= 0)).sum()),
            views=int(active[views.owner].sum()),
            augmented_slots=int(active[menu.owner[views.slots]].sum()),
        ),
        primary=intervals["contrasts"][PRIMARY]["exact"],
        paired=intervals,
        changes=changes,
        totals=totals,
        fits=fits,
        literal=literal,
        orders=orders,
        margin=mechanisms(menu, active, cells, truth, axis, fits, scores),
        calibration=diagnostics(cells, active, state, writer, missing),
    )


def main():
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    with usage.Scope() as scope, threadpool_limits(limits=1, user_api="blas"):
        result = run()
    result.update(usage=usage.process(), scope=scope.report())
    payload = (json.dumps(result, allow_nan=False, indent=2) + "\n").encode()
    ROOT.mkdir()
    with (ROOT / "receipt.json").open("xb") as f:
        f.write(payload)
    print(len(payload), grade.sha(payload), result["primary"], result["usage"])
    for label in ("exact", "v13_C1C2", "c3", "np_shared", "writer_only", "masked_e180"):
        print(label, result["paired"]["scores"][label])


if __name__ == "__main__":
    main()
