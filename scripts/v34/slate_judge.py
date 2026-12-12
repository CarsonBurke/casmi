"""Independent development judge for the complete, frozen Direct candidate order.

No fits, candidate pruning or model selection. All acquisition scores are fixed
before the judge sees answers. Ancestry changes which slots may move, never the
set of candidates used upstream by the scorer or the grading denominator.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.discovery.loss_atlas import STAGES
from scripts.posterior import selection
from scripts.v34 import slate_inputs, slate_judge_reference
from scripts.v34 import slate_judge_tapes as inputs

ROOT = Path("data/tmp/v34_slate_judge_20261211")
MATCHED = {"library_pool": "direct_library", "clear_pool": "direct_clear"}
SCOPES = {"strict": ("", ""), "skeleton": ("_skeleton", ""), "unseen_formula": ("", "_formula")}
SMALL = 20


@dataclass(frozen=True)
class Slots:
    """Incumbent destinations in descending order within each eligible group."""

    incumbent: np.ndarray
    index: np.ndarray
    groups: np.ndarray

    @classmethod
    def build(cls, incumbent, owner, key, eligible, formula=None):
        idx = np.flatnonzero(eligible)
        parts = [key[idx], -incumbent[idx]]
        if formula is not None:
            parts.append(formula[idx])
        parts.append(owner[idx])
        idx = idx[np.lexsort(tuple(parts))]
        change = np.diff(owner[idx]) != 0
        if formula is not None:
            change |= np.diff(formula[idx]) != 0
        groups = np.cumsum(np.r_[False, change][: len(idx)])
        return cls(incumbent, idx, groups)

    def apply(self, proposed):
        require(
            proposed.shape == self.incumbent.shape and np.isfinite(proposed[self.index]).all(),
            "missing challenger score on eligible slot",
        )
        # Stable sort preserves incumbent order on equal challengers. Reuse
        # the actual slot scores so the metric sees the original Direct ties.
        dest = self.index[np.lexsort((-proposed[self.index], self.groups))]
        result = self.incumbent.copy()
        result[dest] = self.incumbent[self.index]
        return result


def supports(c, d, masks):
    available = np.diff(d["slot_off"]) > 0
    nscan = np.bincount(d["scan_owner"], minlength=len(c.start))
    passing = np.bincount(d["scan_owner"][d["supported"]], minlength=len(c.start))
    require(np.array_equal(masks["condition_owner"], passing > 0), "changed original acquisition support")
    cells = dict(c.cells)
    cells.update(old_any=passing > 0, old_none=passing == 0, old_all=(nscan > 0) & (passing == nscan))
    gate = {"technical": available}
    for scope, (response, forward) in SCOPES.items():
        for axis, size in (("owner", len(c.start)), ("endpoint", len(c.owner))):
            for k in ("response_" + axis + response, "forward_" + axis + forward):
                require(masks[k].dtype == bool and masks[k].shape == (size,), f"wrong exposure axis {k}")
                if axis == "owner":
                    require(not np.isin(c.family[masks[k]], c.family[~masks[k]]).any(), "split family")
        owners = masks["response_owner" + response] & masks["forward_owner" + forward]
        endpoints = masks["response_endpoint" + response] & masks["forward_endpoint" + forward]
        gate[scope] = available & owners[c.owner] & endpoints
        cells[scope + "/owner"] = owners
    require(
        not (gate["strict"] & ~gate["skeleton"]).any()
        and not (gate["unseen_formula"] & ~gate["strict"]).any(),
        "inconsistent ancestry scopes",
    )
    coverage = {}
    for name, use in gate.items():
        counts = np.add.reduceat(use.astype(int), c.start)
        complete = np.logical_and.reduceat(use, c.start)
        cells[name + "/any"] = counts > 0
        cells[name + "/complete"] = complete
        cells[name + "/complete_supported"] = complete & cells["old_any"]
        for group in ("v13_C1C2", "c3"):
            cells[name + "/complete/" + group] = complete & c.cells[group]
        cells[name + "/partial"] = (counts > 0) & ~complete
        coverage[name] = dict(
            eligible_slots=int(use.sum()),
            fixed_slots=int((~use).sum()),
            at_least_two=int((counts >= 2).sum()),
            complete=int(complete.sum()),
            partial=int(((counts > 0) & ~complete).sum()),
            no_slots=int((counts == 0).sum()),
            eligible_truths=int((use & c.truth).sum()),
            fixed_truths=int((~use & c.truth).sum()),
        )
    for key, mask in c.cells.items():
        if key.startswith(("instrument/", "library/")):
            cells[f"strict/{key}"] = mask & cells["strict/owner"]
    if "instrument/timstof" in cells:
        tims = cells["instrument/timstof"]
        for group in ("v13_C1C2", "c3", "strict/complete"):
            cells[f"timstof/{group}"] = tims & cells[group]
    return gate, cells, coverage


def changes(rr, control, weight, retained):
    diff = rr - control
    losses = np.maximum(-diff, 0)
    return dict(
        wins=int((diff > 1e-12).sum()),
        losses=int((diff < -1e-12).sum()),
        top1_rescued=int(((rr == 1) & (control < 1)).sum()),
        top1_lost=int(((control == 1) & (rr < 1)).sum()),
        gross_gain=float(weight @ np.maximum(diff, 0)),
        gross_loss=float(weight @ losses),
        loss_missing=float(weight @ (losses * ~retained)),
        loss_retained=float(weight @ (losses * retained)),
        net=float(weight @ diff),
    )


def account(c, scored, baseline, control):
    result = c.grade(scored)
    rr = result["rr"]
    if control is None:
        control = rr
    support = result["support"]
    parts = dict(zip(STAGES, (c.weight @ result["pieces"]).tolist(), strict=True))
    report = dict(
        control=baseline,
        mixed=float(c.weight @ rr),
        retained=int(support.sum()),
        top1=float(c.weight @ result["top1"]),
        top25=float(c.weight @ result["top25"]),
        parts=parts,
        vs_control=changes(rr, control, c.weight, support),
        vs_proposal={name: changes(rr, c.outcomes[name], c.weight, support) for name in ("v32", "writer")},
    )
    for label in ("v13_C1", "v13_C2", "v13_C1C2", "c3", "enveda-np-examples/c3", "enveda-180/c3"):
        keep = c.cells[label]
        report[label] = changes(rr[keep], control[keep], np.full(keep.sum(), 1 / keep.sum()), support[keep])
    return rr, report


def _contrast_stats(estimates, left, right, *, joint):
    """Bound memory by reducing a block of contrasts into one maximum per family draw."""
    delta = np.empty(len(left))
    ci = np.empty((2, len(left)))
    se = np.empty(len(left)) if joint else None
    extreme = np.zeros(len(estimates) - 1) if joint else None
    # At 8192 draws a block is 2 MiB. The growing menu need not allocate a
    # draws-by-contrasts matrix or retain every difference for the joint interval.
    for start in range(0, len(left), 32):
        sl = slice(start, start + 32)
        diff = estimates[:, left[sl]] - estimates[:, right[sl]]
        delta[sl] = diff[0]
        error = diff[1:]
        ci[:, sl] = np.quantile(error.T, [0.025, 0.975], axis=1, overwrite_input=not joint)
        if joint:
            # Preserve bootstrap draw order across blocks for the centered
            # maximum standardized error statistic. Constant comparisons add zero.
            error -= diff[0]
            scale = error.std(axis=0, ddof=1)
            scale[scale < 1e-14] = 0
            se[sl] = scale
            error[:, scale == 0] = 0
            np.divide(error, scale, where=scale > 0, out=error)
            np.abs(error, out=error)
            np.maximum(extreme, np.max(error, axis=1), out=extreme)
    critical = float(np.quantile(extreme, 0.95)) if joint else None
    return delta, ci, se, critical


def _cell_estimates(key, mask, groups, values, counts):
    """Combine equal policy columns within this cell, using the original shared family draws."""
    representatives = {}
    columns = np.array([representatives.setdefault(row.tobytes(), j) for j, row in enumerate(values[mask].T)])
    unique, back = np.unique(columns, return_inverse=True)
    block = selection._group_sums(groups, {key: mask}, values[:, unique])[key]
    present = block[:, -1] > 0
    sums = np.vstack((block.sum(0), counts[:, present] @ block[present]))
    return selection._mean(sums), back


def intervals(family, cells, scores, pairs, *, draws=8192):
    """Paired block bootstrap. Keep only class means for the joint exact-mix interval."""
    values = np.column_stack(list(scores.values()))
    require(np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1, "invalid grades")
    _, groups = np.unique(family, return_inverse=True)
    n = int(groups.max()) + 1
    rng = np.random.default_rng(20261211)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
    names = list(scores)
    indexes = {k: i for i, k in enumerate(names)}
    left, right = np.array([(indexes[a], indexes[b]) for a, b in pairs]).T
    labels = [f"{a} - {b}" for a, b in pairs]
    contrasts = {k: {} for k in labels}
    point, axes, saved = {}, {}, {}
    require(len(contrasts) == len(pairs), "duplicate contrast")

    def evaluate(key, estimates, column):
        point[key] = dict(zip(names, estimates[0, column].tolist(), strict=True))
        # On a whole clean owner or an unmodified instrument, several
        # policies yield identical observations. Compute each contrast once.
        a, b = column[left], column[right]
        code = np.where(a == b, 0, a * len(column) + b)
        _, keep, back = np.unique(code, return_index=True, return_inverse=True)
        delta, ci, se, critical = _contrast_stats(estimates, a[keep], b[keep], joint=key == "exact")
        for name, j in zip(labels, back, strict=True):
            row = dict(delta=float(delta[j]), ci95=ci[:, j].tolist())
            if critical is not None:
                half = critical * se[j]
                row.update(
                    paired_se=float(se[j]), simultaneous95=[float(delta[j] - half), float(delta[j] + half)]
                )
            contrasts[name][key] = row
        return critical

    seen = {}
    for key, mask in cells.items():
        count = len(np.unique(groups[mask]))
        axes[key] = dict(n=int(mask.sum()), families=count)
        if count < SMALL:
            if count:
                point[key] = dict(zip(names, values[mask].mean(0).tolist(), strict=True))
            continue
        prior = seen.setdefault(mask.tobytes(), key)
        if prior != key and key not in ("v13_C1C2", "c3"):
            point[key] = point[prior]
            for row in contrasts.values():
                row[key] = row[prior]
            continue
        estimates, back = _cell_estimates(key, mask, groups, values, counts)
        evaluate(key, estimates, back)
        if key in ("v13_C1C2", "c3"):
            saved[key] = estimates[:, back]
        del estimates
    del counts
    critical = evaluate("exact", 0.85 * saved["v13_C1C2"] + 0.15 * saved["c3"], np.arange(len(names)))
    return dict(draws=draws, n_families=n, critical=critical, counts=axes, scores=point, contrasts=contrasts)


def original_arm(name):
    tape, arm = name.split("/")
    if tape == "nomination_domains":
        arm = arm.replace("nomd_", "nom_", 1)
    return tape.removesuffix("_domains") + "/" + arm


def comparisons(name, names):
    """Contrast each treatment with controls under the same observation policy."""
    tape, arm = name.split("/")
    role = tape.removesuffix("_domains")
    corrected = role != tape
    model = "model_domains" if corrected else "model"
    if corrected and (old := original_arm(name)) in names:
        yield old
    if arm in MATCHED:
        return
    if name != model + "/raw":
        yield model + "/raw"
    if name not in (model + "/raw", model + "/conditional"):
        yield model + "/conditional"
    if role == "unary" and (balance := "balance" + tape[len(role) :] + "/balance") in names:
        yield balance
    if role == "nomination" and arm.endswith("_selection"):
        for control in ("pair", "complete", "independent", "nominee"):
            yield name.removesuffix("selection") + control
    if name == "v35_domains/full":
        yield "v35_domains/unary"
        yield "nomination_domains/nomd_complete"
    if tape == "hard_domains":
        if arm == "hard_uniform":
            yield "nomination_domains/nomd_complete"
            yield "v35_domains/full"
        else:
            yield "hard_domains/hard_uniform"
        if arm == "hard_stable":
            yield "hard_domains/hard_placebo"


def judge(c, d, masks, predictions, prior):
    gates, cells, coverage = supports(c, d, masks)
    outcomes = dict(c.outcomes)
    reports, pairs = {}, []
    surfaces = {"direct": c.score}
    treatments = {}
    tims = c.cells["instrument/timstof"][c.owner]
    for name, proposed in predictions.items():
        arm = name.split("/")[1]
        original = original_arm(name)
        if name != original and original in predictions:
            np.testing.assert_array_equal(proposed[tims], predictions[original][tims])
        if arm in MATCHED.values():
            np.testing.assert_array_equal(proposed, prior[arm])
            surfaces[arm] = proposed
        else:
            treatments[name] = proposed
    for name, scores in surfaces.items():
        outcomes[name], reports[name] = account(c, scores, name, None)
    for scope, use in gates.items():
        for policy, formula in [("all", None), ("same_formula", d["formula_id"])]:
            prefix = scope + "/" + policy + "/"
            buckets = {
                base: Slots.build(score, c.owner, c.key, use, formula) for base, score in surfaces.items()
            }
            for name, proposed in treatments.items():
                baseline = MATCHED.get(name.split("/")[1], "direct")
                key = prefix + name
                scored = buckets[baseline].apply(proposed)
                rr, row = account(c, scored, baseline, outcomes[baseline])
                outcomes[key], reports[key] = rr, row
                pairs.append((key, baseline))
                pairs.extend((key, prefix + ref) for ref in comparisons(name, treatments))
    grade = intervals(c.family, cells, outcomes, pairs)
    # A small difference can mean similar orders or large offsetting errors.
    retained = np.logical_or.reduceat(c.truth, c.start)
    grade["gross"] = {f"{a} - {b}": changes(outcomes[a], outcomes[b], c.weight, retained) for a, b in pairs}
    for contrast, gross in grade["gross"].items():
        delta = grade["contrasts"][contrast]["exact"]["delta"]
        require(abs(delta - gross["net"]) < 1e-12, "inconsistent mixed score denominator")
    return dict(coverage=coverage, summary=reports, paired=grade)


def run(tapes, projection, ancestry):
    meta, d = inputs.projection(projection)
    predictions, hashes = inputs.read_all(tapes, meta["slots"], d)
    masks = inputs.ancestry(ancestry)
    c = slate_judge_reference.reference()
    prior = inputs.check_projection(c, meta, d)
    result = judge(c, d, masks, predictions, prior)
    return dict(
        **result,
        projection=projection,
        slots=c.slots,
        ancestry=ancestry,
        receipts=hashes,
        prior=inputs.PRIOR,
        atlas=slate_judge_reference.ATLAS,
        source={
            Path(path).name: slate_inputs.sha(path)
            for path in (__file__, inputs.__file__, slate_judge_reference.__file__)
        },
        allow_promotion=False,
        scope="Reused Direct development roster. Eligibility restricts slot exchange only. "
        "All-scan scores can depend on excluded rivals. Complete-slate slices have no excluded endpoints.",
        fallback="Retain the exact incumbent slot. Tied challengers keep incumbent order and metric-key order.",
        metric="Expected RR25 of the reassigned incumbent scores, .85 member and .15 masked, misses zero.",
        simultaneous="Centered max statistic over all listed exact-mix contrasts, conditional on these fixed arms.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection", default=inputs.PROJECTION)
    parser.add_argument("--ancestry", default=inputs.ANCESTRY)
    parser.add_argument("--menu", choices=inputs.MENUS, required=True)
    args = parser.parse_args()
    path = ROOT / (args.menu + ".json")
    require(not path.exists(), "menu already graded")
    with Scope() as scope:
        result = run(inputs.registered(args.menu), args.projection, args.ancestry)
    result.update(usage=process(), resources=scope.report())
    ROOT.mkdir(exist_ok=True)
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(path, slate_inputs.sha(path), result["coverage"], result["usage"])
    for label, item in result["paired"]["contrasts"].items():
        if label.startswith(("technical/all/", "strict/all/")):
            print(label, item["exact"])


if __name__ == "__main__":
    main()
