"""Independent sealed judge for withheld keys on one signed local acquisition role."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import physical_correction_judge as paired
from scripts.v33.physical_correction_fit import digest
from scripts.v33.response_tree import publish
from scripts.v34 import nomination_hold as identity
from scripts.v34 import nomination_hold_grid as grid
from scripts.v35 import hold, hold_judge, nested_route, provenance

ARMS = ("hard", "nested", "summary")
ROOT = Path("data/tmp/v35_nested_20261211")
HELD = ROOT / "held"
GRADE = HELD / "grade.json"
DRAWS = 4096
READER = "4dc7af0b247b14466999c78f7619b762a7df336d63747e4a4e64e28beaac805d"
GRID = "c803065d25ab3f39a9a60bb64c9da108f39ac8b944888fd40dfc5dd8a799a698"
TEACHER = "a30278f8992c03fef54916429c0b1e9ef65429a1f2a12831f57ef0829bda6631"
REFERENCE = "7f73562f57422fd15093b149816d5162fe1732cede22f211138aa780e13d9077"
FIT = "f7d2c320bb655f6b061eadd9ac4592f54efba772af83e8b13263d9a8c451373a"
ISSUER = "34a69e8a57954d612d46d8b901907926966ae789b4a4ff832829adaa91e01133"


def widths(start):
    require(
        isinstance(start, np.ndarray)
        and start.dtype == np.int64
        and start.ndim == 1
        and len(start) >= 2
        and start[0] == 0
        and (start[1:] > start[:-1]).all()
        and (start % 2 == 0).all(),
        "expected nonempty even slates",
    )
    return np.diff(start)


def first_half(start):
    counts = widths(start)
    local = np.arange(start[-1]) - np.repeat(start[:-1], counts)
    return local < np.repeat(counts // 2, counts)


def visible(start):
    """Construct canonical visibility independently of the issuer."""
    widths(start)
    _, position, permuted = hold.anonymous.arrangement(start, second=False)
    result = np.empty(start[-1], dtype=bool)
    result[position] = first_half(permuted)
    return result


def _check(start, mask, full, seen, outside):
    n = widths(start)
    require(
        isinstance(mask, np.ndarray)
        and mask.dtype == bool
        and mask.shape == (start[-1],)
        and np.array_equal(np.add.reduceat(mask, start[:-1]), n // 2),
        "wrong visible count",
    )
    for v in (full, seen, outside):
        require(
            isinstance(v, np.ndarray) and v.dtype == np.float64 and v.shape == mask.shape,
            "invalid slot vector",
        )
    require(
        np.isfinite(full).all() and np.isfinite(seen[mask]).all() and np.isneginf(seen[~mask]).all(),
        "wrong visible support",
    )
    require(
        np.isfinite(outside).all() and np.array_equal(outside, np.repeat(outside[start[:-1]], n)),
        "outside log odds must be finite and identical within a scan",
    )


def validate(start, scores):
    expected = {"visible"} | {f"{k}_{suffix}" for k in ARMS for suffix in ("full", "seen", "outside")}
    require(set(scores) == expected, "missing or unexpected score columns")
    require(np.array_equal(visible(start), scores["visible"]), "incorrect first-half membership")
    for arm in ARMS:
        full, seen, outside = (scores[f"{arm}_{k}"] for k in ("full", "seen", "outside"))
        _check(start, scores["visible"], full, seen, outside)
        require(
            np.array_equal(full, scores["nested_full"]) and np.array_equal(seen, scores["nested_seen"]),
            "conditional scores must be fixed across arms",
        )


def measure(start, truth, visible, full, seen, outside):
    """All vectors are per scan. Conditional loss is zero on a withheld answer."""
    _check(start, visible, full, seen, outside)
    require(
        isinstance(truth, np.ndarray)
        and truth.dtype == np.int64
        and truth.shape == start[:-1].shape
        and ((start[:-1] <= truth) & (truth < start[1:])).all(),
        "need one absolute full target slot per scan",
    )
    hidden = ~visible[truth]
    owner = np.repeat(np.arange(len(truth)), np.diff(start))

    def loss(logits, use):
        best = np.maximum.reduceat(logits, start[:-1])
        mass = np.add.reduceat(np.exp(logits - best[owner]), start[:-1])
        values = np.zeros(len(best))
        values[use] = (best[use] - logits[truth[use]]) + np.log(mass[use])
        return values

    conditional = loss(seen, ~hidden)
    result = dict(
        conditional_nll=conditional,
        full_nll=loss(full, np.ones(len(truth), dtype=bool)),
        full_rr=nested_route.rr25(start, truth, full),
        seen_rr=nested_route.rr25(start, truth, seen),
    )
    require(all(np.isfinite(v).all() for v in result.values()), "nonfinite measurement")
    require(not result["seen_rr"][hidden].any(), "withheld answers received rank credit")
    return event(hidden, outside[start[:-1]], result)


def event(hidden, risk, conditional):
    outside_nll = np.logaddexp(0.0, np.where(hidden, -risk, risk))
    probability = expit(risk)
    joint_nll = outside_nll + conditional["conditional_nll"]
    require(np.isfinite(joint_nll).all(), "nonfinite joint loss")
    return dict(
        conditional,
        escape_probability=probability,
        outside_nll=outside_nll,
        brier=(probability - hidden) ** 2,
        escape_correct=0.5 + 0.5 * np.sign(risk) * np.where(hidden, 1, -1),
        joint_nll=joint_nll,
    )


def auc(hidden, logits):
    """Compare every withheld/visible pair by grouped counts with half credit at equality."""
    if not hidden.any() or hidden.all():
        return None
    _, group = np.unique(logits, return_inverse=True)
    visible_count = np.bincount(group, weights=~hidden)
    credit = np.cumsum(visible_count) - 0.5 * visible_count
    return float(credit[group[hidden]].mean() / visible_count.sum())


def describe(hidden, logits, metrics):
    out = {k: float(v.mean()) for k, v in metrics.items()}
    out["auroc"] = auc(hidden, logits)
    for name, keep in (("withheld", hidden), ("visible", ~hidden)):
        out[name] = {k: float(v[keep].mean()) if keep.any() else None for k, v in metrics.items()}
    for name in ("outside_nll", "escape_correct", "escape_probability", "brier"):
        out["balanced_" + name] = (
            (out["visible"][name] + out["withheld"][name]) / 2 if hidden.any() and not hidden.all() else None
        )
    return out


def estimates(columns, component, draws):
    values = np.column_stack(list(columns.values()))
    ci = paired.intervals(values, component, draws=draws)
    return {
        key: dict(mean=float(point), ci95=bounds.tolist())
        for key, point, bounds in zip(columns, values.mean(0), ci, strict=True)
    }


def summarize(hidden, component, metric, risk, *, draws=DRAWS):
    """Keep every question for decision value. Use a separate visible-only denominator."""
    scores = {k: describe(hidden, risk[k], metric[k]) for k in risk}
    common = metric["nested"]
    contrasts = {}
    for k in ("hard", "summary", "half"):
        contrasts[k] = estimates(
            {
                name: common[name] - metric[k][name]
                for name in ("outside_nll", "joint_nll", "brier", "escape_correct")
            },
            component,
            draws,
        )
    present = ~hidden
    conditional = None
    if present.any():
        conditional = estimates(
            {k: common[k][present] for k in ("conditional_nll", "seen_rr", "full_rr")},
            component[present],
            draws,
        )
    routing = nested_route.report(
        common["seen_rr"],
        common["full_rr"],
        {k: risk[k] for k in ARMS},
        component,
        draws=draws,
    )
    return dict(
        scans=len(component),
        components=len(np.unique(component)),
        withheld=int(hidden.sum()),
        prevalence=float(hidden.mean()),
        scores=scores,
        nested_minus=contrasts,
        visible_only=conditional,
        routing=routing,
    )


def slot_cost(width, seen_rr, full_rr, risk):
    """Charge only newly exposed slots, independent of how scores were computed."""
    slots = width // 2
    gain = full_rr - seen_rr
    out = {}
    for k in ("uniform", *ARMS):
        priority = np.zeros(len(width)) if k == "uniform" else risk[k]
        weights = nested_route._weights(priority)
        matched = np.empty_like(weights)
        for w in np.unique(width):
            keep = width == w
            matched[keep] = nested_route._weights(priority[keep])
        require(
            np.isclose(matched.sum(), 0.25 * len(slots)) and np.isclose(matched @ slots, 0.25 * slots.sum()),
            "width-matched routing budget drift",
        )
        out[k] = dict(
            added_slots=float(weights @ slots),
            width_matched_slots=float(matched @ slots),
            width_matched_rr=float(np.mean(seen_rr + gain * matched)),
        )
    return out


def cohorts(start, truth, scores, component, *, clean_multi=None, draws=DRAWS):
    validate(start, scores)
    width = np.diff(start)
    require(component.shape == width.shape and component.dtype == np.int64, "component axis drift")
    fixed = scores["nested_full"], scores["nested_seen"]
    mask = scores["visible"]
    logits = {k: scores[k + "_outside"] for k in ARMS}
    logits["half"] = np.zeros(len(mask))
    common = measure(start, truth, mask, *fixed, logits["nested"])
    hidden = ~mask[truth]
    values = {k: common if k == "nested" else event(hidden, v[start[:-1]], common) for k, v in logits.items()}
    cells = {}
    populations = dict(multi=width >= 4, binary=width == 2, all=width > 0)
    if clean_multi is not None:
        populations["clean_multi"] = clean_multi
    for name, keep in populations.items():
        if keep.any():
            risk = {arm: v[start[:-1][keep]] for arm, v in logits.items()}
            cells[name] = summarize(
                hidden[keep],
                component[keep],
                {arm: {k: v[keep] for k, v in row.items()} for arm, row in values.items()},
                risk,
                draws=draws,
            )
            cells[name]["cost"] = slot_cost(
                width[keep], common["seen_rr"][keep], common["full_rr"][keep], risk
            )
    return cells


def lineage(sha):
    """Authenticate source and weight files without importing the training runtime."""
    meta = json.loads(checked(HELD / "receipt.json", sha).read_bytes())
    require(
        meta["schema"] == "casmi.v35.nested.held.v1"
        and tuple(meta["arms"]) == ARMS
        and meta["allow_promotion"] is False
        and meta["shape"] == "first-half"
        and meta["teacher"] == TEACHER
        and meta["grid"] == GRID == provenance.HELD
        and meta["order"] == "canonical"
        and meta["verification"] == hold.anonymous.VERIFY_SHA
        and meta["fit"] == FIT
        and meta["issuer"] == ISSUER == digest(Path(__file__).with_name("nested_issue.py"))
        and digest(Path(hold.__file__)) == READER,
        "incorrect held issue",
    )
    errors = meta["permutation_errors"]
    for role, keys in (("visible", {"choice", *ARMS}), ("expansion", {"choice"})):
        require(
            set(errors[role]) == keys and all(0 <= e <= 1e-11 for e in errors[role].values()),
            "incorrect permutation witness",
        )
    training = ROOT / "fit"
    fit = json.loads(checked(training / "receipt.json", meta["fit"]).read_bytes())
    require(
        fit["schema"] == "casmi.v35.nested.fit.v1"
        and fit["teacher"] == TEACHER
        and fit["allow_promotion"] is False
        and tuple(fit["arms"]) == ARMS
        and fit["grid"] == provenance.FIT
        and fit["shape"] == "first-half"
        and fit["epochs"] == 16
        and fit["scans"] == 27292
        and fit["weights"] == digest(training / "weights.pt"),
        "wrong teacher, fit, width or training role",
    )
    files = [
        Path(__file__).with_name(f"{name}.py")
        for name in (
            "choices",
            "train",
            "nested_view",
            "provenance",
            "nested_train",
            "features",
            "choice_plan",
        )
    ]
    files.extend([Path("src/casmi/models/v35/nested.py"), Path("src/casmi/models/v35/choice.py")])
    require(fit["sources"] == {p.name: digest(p) for p in files}, "fit source changed")
    source = {
        ("scripts.v35." if p.parent == Path(__file__).parent else "casmi.v35.") + p.stem: digest(p)
        for p in files
        if p.stem != "choices"
    }
    source.update({m.__name__: digest(Path(m.__file__)) for m in (hold, hold.anonymous, hold.grid)})
    require(meta["dependencies"] == source, "issue source changed")
    return meta


def compare_teacher(start, full):
    original, receipt = hold_judge.load(hold.ROOT, REFERENCE)
    require(receipt["fit"] == TEACHER and receipt["grid"] == GRID, "wrong frozen teacher")
    old = original["full"]
    distance = float(np.max(np.abs(old - full)))
    owner = np.repeat(np.arange(len(start) - 1), np.diff(start))
    order = np.lexsort((old, owner))
    keep = np.diff(owner[order]) == 0
    require(
        distance <= 1e-11
        and np.array_equal(np.sign(np.diff(old[order])[keep]), np.sign(np.diff(full[order])[keep])),
        "teacher logits or ranks differ from the 37244 control",
    )
    return distance


def load(sha):
    meta = lineage(sha)
    with np.load(checked(HELD / "scores.npz", meta["scores"]), allow_pickle=False) as tape:
        require(len(tape.files) == len(set(tape.files)), "duplicate tape fields")
        scores = {k: tape[k] for k in tape.files}
    data = provenance.load("held", GRID)
    layout = hold._verified()
    require(
        all(grid.digest(data[k]) == layout[k] for k in ("start", "candidate", "ion_off")),
        "held candidate or observation layout changed",
    )
    start = data["start"]
    validate(start, scores)
    _, _, bounds = hold.anonymous.arrangement(start, second=False)
    restored = hold.restore(first_half(bounds).astype(np.float64), second=False)
    require(np.array_equal(restored, scores["visible"]), "wrong canonical mask")
    teacher_error = compare_teacher(start, scores["nested_full"])
    # The candidate index is the owning acquisition in the canonical held
    # roster. Recheck its unique slot after validating all score identities.
    n = np.diff(start)
    owner = np.repeat(np.arange(len(n)), n)
    truth = np.flatnonzero(owner == data["candidate"])
    roster = (
        pl.scan_parquet(checked(identity.PAIRS, identity.PAIR_SHA))
        .filter(pl.col("fold") == 0)
        .select("component", "similarity")
        .collect()
    )
    component, populations = hold_judge.masks(start, roster)
    # Component identities are opaque hashes. Only equality enters resampling.
    _, component = np.unique(component, return_inverse=True)
    require(
        len(owner) == 29448
        and len(component) == len(n) == 6408
        and (n >= 4).sum() == 2998
        and len(np.unique(component)) == 1190
        and len(np.unique(component[n >= 4])) == 312
        and np.array_equal(owner[truth], np.arange(len(n))),
        "changed population or full identity",
    )
    return meta, start, truth, scores, component, teacher_error, populations["clean_multi"]


def grade(sha):
    require(not GRADE.exists(), "already judged")
    meta, start, truth, scores, component, teacher_error, clean = load(sha)
    cells = cohorts(start, truth, scores, component, clean_multi=clean)
    return dict(
        schema="casmi.v35.nested.grade.v1",
        role="local_component_zero",
        allow_promotion=False,
        issued=sha,
        fit=meta["fit"],
        grid=GRID,
        teacher_reference=REFERENCE,
        audit=hold_judge.comparison.AUDIT,
        max_teacher_difference=teacher_error,
        sources={Path(m).name: digest(Path(m)) for m in (__file__, paired.__file__, nested_route.__file__)},
        draws=DRAWS,
        cells=cells,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sha")
    args = parser.parse_args()
    with Scope() as scope:
        result = grade(args.sha)
    result.update(usage=process(), scope=scope.report())
    print(json.dumps(dict(sha=publish(GRADE, result), usage=result["usage"], scope=result["scope"])))
