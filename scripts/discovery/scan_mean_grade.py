"""Factor the effects of peak alignment at fixed network weights and fixed choices."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import event_grade as grade
from scripts.discovery import path_alias_grade as audit
from scripts.discovery import scan_marks_grade as old
from scripts.discovery import scan_mean_issue as trial
from scripts.discovery import yield_reissue
from scripts.discovery.refit_model_data import require, sha

PINS = {
    "receiver": "61dfa6cce89d6fd2308d2368a5c36a15a7156d92d5856cab6199cda1b346b4ae",
    "historical": "6f6b588511b37784a2bd800d28996f6531dcc81b3c85e4ab7a425da8e5f58687",
}
GRID = {
    "alignment": ("mean_scan", "quality_aligned", "assignments_aligned", "complete"),
    "context": ("erased", "quality_scan", "assignments_scan", "mean_scan"),
    "total": ("erased", "quality_only", "assignments_only", "complete"),
}
REPLAY = ("complete", "erased", "reverse", "cross", "repeat", "complete_joint", "cross_joint", "repeat_joint")


def attribution(none, quality, assignments, both):
    """Average the two orders of revealing the responses for each owner.

    Keep the positive and negative terms separate so the original historical
    bootstrap handles the 85/15 mixture and all contrasts on the same draws.
    """
    return {
        "quality": ((both + quality) / 2, (none + assignments) / 2, 1),
        "assignments": ((both + assignments) / 2, (none + quality) / 2, 1),
        "interaction": ((both + none) / 2, (quality + assignments) / 2, 2),
    }


def effects(p, suffix, mixed):
    m = p.metrics
    outcomes = np.stack([m.rank[:, :-1, 0], m.risk[:, :, 0]], axis=2)
    values, pairs, scale = {}, [], []
    for name, grid in GRID.items():
        a, b, c, d = (outcomes[:, m.names.index(k + suffix)] for k in grid)
        for factor, (plus, minus, size) in attribution(a, b, c, d).items():
            label = f"{name}_{factor}"
            values[label] = plus
            values["ref_" + label] = minus
            pairs.append((label, "ref_" + label))
            scale.append(size)
    mult = np.asarray(scale, float)
    diff = np.stack([values[a] - values[b] for a, b in pairs], axis=1) * mult[None, :, None]
    _, interval = grade.old.reader.round_grade.intervals(p.family, diff, draws=p.draws)
    means = diff.mean(0)
    if mixed:
        masks = {k: p.masks[k] for k in ("v13_C1C2", "c3")}
        stats = grade.live.judge.intervals(p.family, masks, {k: v[:, 0] for k, v in values.items()}, pairs)
        for i, (a, b) in enumerate(pairs):
            x = stats["contrasts"][a + " - " + b]["exact"]
            means[i, 0] = mult[i] * x["delta"]
            interval[i, 0] = mult[i] * np.asarray(x["simultaneous95"])
    require(np.allclose(p.weight @ diff[:, :, 0], means[:, 0], rtol=1e-9, atol=1e-12), "wrong rank mixture")
    return {
        a: {name: [means[i, j], *interval[i, j]] for j, name in enumerate(("rr", "nll"))}
        for i, (a, _) in enumerate(pairs)
    }


def replay(old_tape, tape, target, lexical, single):
    """Check nondeterminism against previous scores and equality on single-scan controls."""
    out = {}
    for key in (*REPLAY, "single", "single_joint"):
        if key.startswith("single"):
            suffix = key.removeprefix("single")
            a, b = (tape.logits[tape.arms.index(k + suffix), single] for k in ("mean_scan", "mean_owner"))
            rows = single
        else:
            a, b = (x.logits[x.arms.index(key)] for x in (old_tape, tape))
            rows = slice(None)
        ranking = yield_reissue.positions(a, b, target[rows], None if lexical is None else lexical[rows])
        out[key] = {
            k: ranking[k]
            for k in (
                "changed",
                "maximum",
                "rms",
                "first_changes",
                "top25_orders",
                "top25_sets",
                "changed_truth_rank",
            )
        }
    return out


def matched(p, masks, scans):
    high = masks["omitted_high"]
    low = masks["omitted_low"] | masks["omitted_without_direct"]
    m = p.metrics
    out = {}
    for suffix in ("", "_joint"):
        a, b, c, d = (m.rank[:, m.names.index(k + suffix), 0] for k in GRID["alignment"])
        out["complete" + suffix] = old.matched(scans, high, low, d - a)
        for factor, (plus, minus, size) in attribution(a, b, c, d).items():
            out[factor + suffix] = old.matched(scans, high, low, (plus - minus) * size)
    return out


def run(role):
    ref = grade.context.reference(role)
    prior, parent = audit.reopen(trial.source, role, old.PINS[trial.source][role], ref)
    doc, tape = audit.reopen(trial, role, PINS[role], ref)
    require(prior["fit"] == doc["fit"] and doc["primary"] == "complete - mean_scan", "wrong parent")
    p = grade.population(role, tape, ref)
    require(sha(p.target) == ref["target"] and sha(p.family) == ref["family"], "changed exposed labels")
    h = grade.live.inputs.load(ref["menu"]) if role == "historical" else None
    lexical = h.keys[h.selected()] if h is not None else None
    masks, scans, _ = old.context(role, h)
    issue = replay(parent, tape, p.target, lexical, scans == 1)
    del parent, h, lexical
    base = grade.old.cleavage_base.load(role)
    require(base.menu == ref["menu"] and base.sha256 == ref["offsets"], "changed scores")
    chemical, _ = old.describe(
        tape, p, base.transfer, "complete", ("mean_owner", "mean_scan", "erased", "reverse", "cross")
    )
    out = dict(
        replay=issue, chemical=chemical, single=int((scans == 1).sum()), matched=matched(p, masks, scans)
    )
    for name, suffix in (("transfer", ""), ("joint", "_joint")):
        out[name] = effects(p, suffix, role == "historical")
        change = out[name]["alignment_quality"]["rr"][0] + out[name]["alignment_assignments"]["rr"][0]
        direct = p.weight @ (
            p.metrics.rank[:, tape.arms.index("complete" + suffix), 0]
            - p.metrics.rank[:, tape.arms.index("mean_scan" + suffix), 0]
        )
        require(np.isclose(change, direct, rtol=1e-9, atol=1e-12), "alignment does not telescope")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.role)
    print(json.dumps(result, allow_nan=False))
    print(usage.process(), scope.report())
