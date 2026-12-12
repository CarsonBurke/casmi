"""Attribute conditional loss to answer ordering and score spacing on fixed options."""

from __future__ import annotations

import argparse
import json
from typing import NamedTuple

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import event_grade as grade
from scripts.discovery import path_alias_grade as audit
from scripts.discovery import physical_centers_issue as trial
from scripts.discovery import precision_path_grade as previous
from scripts.discovery import rel_ions, yield_reissue
from scripts.discovery.refit_model_data import require, sha

PINS = {
    "receiver": "303315ff8fbcfbbc4a84ea40b8379359c375b064823516d8b2d296da9feae6c6",
    "historical": "761f1c4c8bbfa7bc3388b148024c4b53231aeb4e661a7de589ef4b2c5242df17",
}
PAIRS = (
    ("physical", "width"),
    ("physical", "calibrated"),
    ("physical", "stationary"),
    ("physical", "unit_width"),
    ("physical", "zeroed"),
    ("unit_width", "zeroed"),
    ("stationary", "zeroed"),
)


class Curve(NamedTuple):
    ordered: np.ndarray
    start: np.ndarray
    ties: np.ndarray


def curve(values, target):
    """Sorted logits and all occupied positions in the correct answer's tie."""
    n, k = values.shape
    require(
        target.shape == (n,) and ((target >= 0) & (target < k)).all(),
        "retained answers required",
    )
    actual = values[np.arange(n), target]
    require(np.isfinite(actual).all(), "answer in padding")
    order = np.sort(values, axis=1)[:, ::-1]
    return Curve(order, (values > actual[:, None]).sum(1), (values == actual[:, None]).sum(1))


def at(curve, rank):
    """Average the logit over all possible ranks under a tie, before reading loss."""
    z, lo, size = curve.ordered, rank.start, rank.ties
    out = z[np.arange(len(z)), lo].astype(float)
    multiple = np.flatnonzero(size > 1)
    if multiple.size:
        length = size[multiple]
        start = length.cumsum() - length
        rows = np.repeat(multiple, length)
        cols = np.repeat(lo[multiple] - start, length) + np.arange(len(rows))
        out[multiple] = np.add.reduceat(z[rows, cols], start, dtype=float) / length
    require(np.isfinite(out).all(), "rank crosses support")
    return out


def decompose(current, previous, delta):
    """NLL = logsumexp(z) - z[rank]. Hold each sorted z fixed in turn.

    Normalizers cancel from the ordering term. The remainder measures
    changes in score spacing at fixed ranks, including top alternatives.
    """
    order = 0.5 * (
        at(previous, previous) - at(previous, current) + at(current, previous) - at(current, current)
    )
    return np.stack((delta, order, delta - order), axis=-1)


def effects(tape, p):
    m = p.metrics
    hit = p.target < tape.logits.shape[-1]
    target = p.target[hit]
    by_name = {}
    for k in dict.fromkeys(name for pair in PAIRS for name in pair):
        i = tape.arms.index(k)
        z = tape.logits[i, hit]
        require(np.array_equal(np.isfinite(z), np.isfinite(p.native[hit])), "wrong geometry")
        loss = m.risk[hit, i, 0] - m.risk[hit, i, 1]
        expected = np.logaddexp.reduce(z, axis=1, dtype=float) - z[np.arange(len(z)), target]
        require(np.allclose(expected, loss, atol=1e-10, rtol=1e-10), "wrong conditional score")
        by_name[k] = curve(z, target), loss
    changes = {}
    for a, b in PAIRS:
        x, lx = by_name[a]
        y, ly = by_name[b]
        changes[a + "-" + b] = decompose(x, y, lx - ly)
    # Center and width effects are averaged over the two states of their
    # counterpart. Their total change in loss telescopes owner by owner.
    changes["center"] = (changes["physical-stationary"] + changes["unit_width-zeroed"]) / 2
    changes["width"] = (changes["physical-unit_width"] + changes["stationary-zeroed"]) / 2
    require(
        np.allclose((changes["center"] + changes["width"])[:, 0], changes["physical-zeroed"][:, 0]),
        "nonadditive attribution",
    )
    return hit, changes


def intervals(changes, family, use, draws):
    values = np.stack([v[use] for v in changes.values()], axis=1)
    _, bands = grade.old.reader.round_grade.intervals(family[use], values, draws=draws)
    means = values.mean(axis=0)
    return {
        name: [[m, *b] for m, b in zip(means[i], bands[i], strict=True)] for i, name in enumerate(changes)
    }


def replay(old, new, target, lexical):
    fields = ("maximum", "rms", "first_changes", "top25_sets", "top25_orders", "changed_truth_rank")
    result = {}
    # The "zeroed" intervention name is shared, but each fit applies it
    # to its own network. Only the frozen parent models must replay.
    for name in ("calibrated", "conditioned", "chemistry", "cross", "repeat"):
        for k in (name, name + "_joint"):
            x, y = (tape.logits[tape.arms.index(k)] for tape in (old, new))
            check = yield_reissue.positions(x, y, target, lexical)
            result[k] = {a: check[a] for a in fields}
    return result


def run(role, pin):
    ref = grade.context.reference(role)
    prior, parent = audit.reopen(trial.parent, role, PINS[role], ref)
    doc, tape = audit.reopen(trial, role, pin, ref)
    require(prior["fit"] == trial.PARENT and doc["primary"] == "physical - width", "wrong controls")
    p = grade.population(role, tape, ref)
    require(sha(p.target) == ref["target"] and sha(p.family) == ref["family"], "different owners")
    lexical = None
    if role == "historical":
        h = grade.live.inputs.load(ref["menu"])
        lexical = h.keys[h.selected()]
    else:
        h = rel_ions.load_receiver()
    threshold, groups, _ = previous.scan_groups(role, h)
    check = replay(parent, tape, p.target, lexical)
    del parent, h, lexical
    hit, terms = effects(tape, p)
    family = p.family[hit]
    out = {}
    for name, group in dict(all=np.ones_like(hit), **groups).items():
        selected = group[hit]
        out[name] = dict(
            reached=int(selected.sum()),
            owners=int(group.sum()),
            changes=intervals(terms, family, selected, p.draws),
        )
    return dict(threshold=threshold, replay=check, panels=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    parser.add_argument("--grade", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = run(args.role, args.grade)
    print(json.dumps(report, allow_nan=False))
    print(usage.process(), scope.report())
