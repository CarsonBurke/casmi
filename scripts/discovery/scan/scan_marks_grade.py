"""Compare scan-conditioned and residual-density trials after their primary grades.

The two models are always scored independently. All chemical quantities below
remove the frozen additive transfer term. No scores from one fit enter another.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from scripts.discovery import (
    cross_formula_grade,
    cross_formula_issue,
    path_scan_table,
    rel_ions,
    yield_reissue,
)
from scripts.discovery import event_grade as grade
from scripts.discovery import path_alias_grade as audit
from scripts.discovery import residual_background_issue as density
from scripts.discovery import scan_marks_issue as scan
from scripts.discovery.refit_model_data import require, sha

PINS = {
    scan: dict(
        receiver="19c150c8c91ac369684aeeb75efb2394748b52dce25e23ca9b0670870aaae530",
        historical="1ed7998873b1066178106937ee0e683dc21b82e43045d26530a442158ed866a8",
    ),
    density: dict(
        receiver="012be4c6580a9037b9a1decaf33f459f589e585be6f2986878b4a521e473e11f",
        historical="3ae87e0b761155840ac2512af0094a36eafe623aafea6104bf24fc25ad3ab7c1",
    ),
}
PAIRS = (
    ("complete", "cross"),
    ("complete", "quality"),
    ("complete", "erased"),
    ("complete", "reverse"),
    ("complete_joint", "cross_joint"),
)


def strata(active, scans, omitted, direct, recovered):
    """Support is any positive kernel weight from an omitted observation on another scan."""
    total = active.sum(1)
    require(
        total.min() > 0
        and scans.shape == total.shape
        and (scans > 0).all()
        and not direct[~active].any()
        and not recovered[~active].any()
        and (direct <= recovered).all(),
        "bad anchor support",
    )
    n = direct.sum(1)
    high = 2 * n >= total
    require(not (direct.any(1) & (~omitted | (scans < 2))).any(), "impossible omitted witness")
    return dict(
        all_retained=~omitted,
        omitted_without_direct=omitted & (n == 0),
        omitted_low=(n > 0) & ~high,
        omitted_high=high,
        no_recurrence=~recovered.any(1),
        recurrent_half=2 * recovered.sum(1) >= total,
    )


def context(role, history):
    doc, fields = path_scan_table.columns(role)
    features = fields["features"].read()[0]
    if role == "historical":
        order = fields["historical"].read()[0]
        require(np.array_equal(np.sort(order), np.arange(len(features))), "wrong historical scan addresses")
        features = features[order]
        ions = history.values
        require(sha(ions) == doc["historical"], "wrong historical measurements")
    else:
        ions = rel_ions.load_receiver().values
        require(sha(ions) == doc["values"], "wrong receiver measurements")
    active = ions[..., 2] > 0
    names = doc["binding"]["fields"]

    def field(name):
        # These fields are nonnegative, so BF16 bit patterns preserve zero.
        return features[..., names.index(name)] != 0

    require(
        np.array_equal(field("scan_peaks"), active) and active.sum() == doc["audit"]["retained"],
        "changed retained anchors",
    )
    scans = ions[np.arange(len(ions)), active.argmax(1), 9].astype(int)
    omitted = field("owner_tail_tic").any(1)
    direct = field("omitted_support")
    recovered = field("corrected_support")
    return (
        strata(active, scans, omitted, direct, recovered),
        scans,
        dict(anchors=int(active.sum()), omitted_direct=int(direct.sum()), direct=int(recovered.sum())),
    )


def matched(scans, high, low, delta):
    """Overlap-weighted means on identical scan counts, excluding unmatched strata."""
    require(not (high & low).any(), "overlapping support classes")
    n = int(scans.max()) + 1
    c, d = (np.bincount(scans[v], minlength=n) for v in (high, low))
    overlap = (c > 0) & (d > 0)
    if not overlap.any():
        return {}
    weights = np.minimum(c, d)[overlap]
    means = []
    for v, counts in ((high, c), (low, d)):
        sums = np.bincount(scans[v], weights=delta[v], minlength=n)
        means.append(float(np.average(sums[overlap] / counts[overlap], weights=weights)))
    return dict(strata=int(overlap.sum()), effective_pairs=int(weights.sum()), high=means[0], low=means[1])


def by_context(p, masks, scans):
    m = p.metrics
    out = {}
    for k, flag in masks.items():
        bands = grade.intervals(m.names, m.rank[flag, :, :1], ("rr",), p.family[flag], PAIRS, p.draws)
        out[k] = dict(
            n=int(flag.sum()),
            comparisons={name: [v["rr"]["delta"], *v["rr"]["simultaneous95"]] for name, v in bands.items()},
        )
    high = masks["omitted_high"]
    low = masks["omitted_low"] | masks["omitted_without_direct"]
    out["matched"] = {
        f"{a} - {b}": matched(
            scans, high, low, m.rank[:, m.names.index(a), 0] - m.rank[:, m.names.index(b), 0]
        )
        for a, b in PAIRS
    }
    return out


def centered(z, base):
    """Chemical correction centered per owner with zeros for all padded positions."""
    valid = np.isfinite(base)
    require(np.array_equal(np.isfinite(z), valid) and valid.any(1).all(), "different offsets")
    energy = np.zeros(base.shape, float)
    np.subtract(z, base, where=valid, out=energy, dtype=float)
    np.subtract(energy, (energy.sum(1) / valid.sum(1))[:, None], where=valid, out=energy)
    return energy


def scale_fraction(old, new):
    """Share of change energy parallel to the old preference, constrained to preserve direction."""
    norm = np.einsum("ij,ij->i", old, old)
    prod = np.einsum("ij,ij->i", old, new)
    factor = np.maximum(0.0, np.divide(prod, norm, out=np.zeros_like(prod), where=norm > 0))
    total = np.square(new - old).sum()
    return float(1 - np.square(new - factor[:, None] * old).sum() / total) if total else None


def switches(target, new, old, aligned, control):
    """On a first-place flip, did the chemistry alone switch which molecule it prefers?"""
    stats = []
    for winner, wrong in ((new, old), (old, new)):
        row = np.flatnonzero((winner == target) & (wrong != target))
        signs = []
        for z in (aligned, control):
            a, b = z[row, target[row]], z[row, wrong[row]]
            above, tied = metric.place(a, b)
            signs.append(np.where(tied, 0, np.where(above, 1, -1)))
        x, y = signs
        stats.append([len(row), int((x * y < 0).sum()), int((x * y == 0).sum())])
    return stats


def describe(tape, p, base, primary, others):
    """Primitive chemical preference accuracy, magnitude and changed leader directions."""
    m = p.metrics
    ok = np.isfinite(base)
    active = m.count > 0
    i = tape.arms.index(primary)
    aligned = centered(tape.logits[i], base)
    out = {}
    delta = None
    for name in (primary, *others):
        j = tape.arms.index(name)
        x = aligned if name == primary else centered(tape.logits[j], base)
        if name == "cross":
            delta = aligned - x
        row = np.flatnonzero(active)
        above, tied = metric.place(x[row], x[row, p.target[row], None])
        uncertain = (tied & ok[row]).sum(1) - 1
        losses = (above & ok[row]).sum(1)
        auc = 1 - (losses + 0.5 * uncertain) / m.count[row]
        out[name] = dict(
            auc=auc.mean(),
            rms=np.sqrt(np.square(x).sum() / ok.sum()),
            scale=scale_fraction(x, aligned) if name != primary else None,
            switches=switches(p.target, m.first[:, i], m.first[:, j], aligned, x),
        )
    return out, delta


def overlap(populations, changes):
    left, right = changes
    norm = np.sqrt(np.square(left).sum() * np.square(right).sum())
    out = dict(cosine=float((left * right).sum() / norm))
    for suffix in ("", "_joint"):
        rescued, lost, diff = [], [], []
        for p, key in zip(populations, ("complete", "chemistry"), strict=True):
            m = p.metrics
            i, j = m.names.index(key + suffix), m.names.index("cross" + suffix)
            rescued.append((m.first[:, i] == p.target) & (m.first[:, j] != p.target))
            lost.append((m.first[:, i] != p.target) & (m.first[:, j] == p.target))
            diff.append(m.rank[:, i, 0] - m.rank[:, j, 0])
        out["transfer" if not suffix else "joint"] = dict(
            common_rescues=int(np.logical_and(*rescued).sum()),
            common_losses=int(np.logical_and(*lost).sum()),
            rr_correlation=float(np.corrcoef(*diff)[0, 1]),
        )
    return out


def run(role):
    ref = grade.context.reference(role)
    predecessor, parent = audit.reopen(cross_formula_issue, role, cross_formula_grade.PINS[role], ref)
    base = grade.old.cleavage_base.load(role)
    require(base.menu == ref["menu"] and base.sha256 == ref["offsets"], "wrong original offset")
    history = grade.live.inputs.load(ref["menu"]) if role == "historical" else None
    lexical = history.keys[history.selected()] if history is not None else None
    out, changes, populations = {}, [], []
    for trial, main, alternatives in (
        (scan, "complete", ("cross", "quality", "assignments", "reverse", "erased")),
        (density, "chemistry", ("cross", "flat", "without", "erased")),
    ):
        doc, tape = audit.reopen(trial, role, PINS[trial][role], ref)
        require(predecessor["fit"] == trial.PARENT and doc["primary"] == main + " - cross", "bad benchmark")
        p = grade.population(role, tape, ref)
        require(sha(p.target) == ref["target"] and sha(p.family) == ref["family"], "changed exposed answers")
        order = {}
        for key in ("cross", "cross_joint", "repeat", "repeat_joint"):
            replay = yield_reissue.positions(
                parent.logits[parent.arms.index(key)], tape.logits[tape.arms.index(key)], p.target, lexical
            )
            order[key] = {
                k: replay[k]
                for k in ("maximum", "first_changes", "top25_orders", "top25_sets", "changed_truth_rank")
            }
        chemical, delta = describe(tape, p, base.transfer, main, alternatives)
        for k in alternatives:
            turnover = doc["turnover"].get(main + " - " + k)
            if turnover:
                require(
                    [x[0] for x in chemical[k]["switches"]] == [turnover["rescued"], turnover["lost"]],
                    "changed firsts",
                )
        out[main] = dict(replay=order, chemical=chemical)
        populations.append(p)
        changes.append(delta)
        del tape
    del parent
    masks, scans, support = context(role, history)
    out.update(
        overlap=overlap(populations, changes),
        support=support,
        groups=by_context(populations[0], masks, scans),
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.role)
    print(json.dumps(result, allow_nan=False))
    print(usage.process(), scope.report())
