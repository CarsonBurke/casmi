"""Frozen 15-way conditional reranking with all non-selected positions protected."""

import sys

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_contest_issue as issue
from scripts.discovery import atom_local_two_grade as local
from scripts.discovery import atom_menu_grade as grade
from scripts.discovery import observed_context_grade as common
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt


def products(role, menu, positions):
    ref = grade.historical(menu) if role == "w1" else grade.product(menu)
    before = grade.outcomes(ref, menu.groups, ref.scores, menu.valid)["rr"]
    hit = ref.hit.ravel()[positions] & (positions >= 0)
    require((hit.sum(1) <= 1).all(), "multiple positives")
    target = np.where(hit.any(1), hit.argmax(1), -1)
    base = np.where(positions >= 0, ref.scores.ravel()[positions], 0.0)
    return target, before, ref.family, ref.cells, base, ref.expected


def native(role, x):
    y, family, actual = local.labels(role, x)
    truth = y["truth_key"].to_numpy().astype("S14")
    order = local.challenge.ordered(x.owner, x.key, x.tie, x.score)
    require(
        (sha(x.score), sha(x.owner[order]), sha(x.key[order])) == local.prefix.EXPECTED[role], "native order"
    )
    rank = local.challenge.rank_of(x.owner, x.key, truth, order)
    before = local.challenge.credit(rank)
    require(np.array_equal(rank, local.rerank(rank, x.score[x.top])), "different ordering")
    target = np.where((rank > 0) & (rank <= 15), rank - 1, -1)
    return target, before, family, {}, x.score[x.top], actual["raw"]["v13"]["rr"]


def measure(role, tape, pos, target, before, family, cells, anchor, expected):
    keep = target >= 0
    valid = pos >= 0
    label = target[keep, None]
    require(
        tape.shape == (len(issue.NAMES), *pos.shape)
        and np.isfinite(tape).all()
        and not tape[:, ~valid].any(),
        "bad responses",
    )
    require(np.all(np.diff(np.where(valid, anchor, -1e20), axis=1) <= 1e-7), "bad pre-order")
    values = dict(base=before)
    losses = {}

    def add(name, score):
        z = np.where(valid, score, -np.inf)[keep]
        rank = np.argmax(np.argsort(-z, axis=1, kind="stable") == label, axis=1) + 1
        losses[name] = float((logsumexp(z, axis=1) - np.take_along_axis(z, label, axis=1).ravel()).mean())
        if name == "base":
            require(np.array_equal(rank, label.ravel() + 1), "base mismatch")
            return
        out = before.copy()
        # A baseline tie straddling the cutoff retains its exact original credit
        # whenever this deterministic permutation leaves its slot unchanged.
        out[keep] = np.where(rank == label.ravel() + 1, before[keep], 1.0 / rank)
        values[name] = out

    add("base", anchor)
    for arm, update in zip(issue.NAMES, tape.astype(float), strict=True):
        add(arm, anchor + 0.25 * update)
        if arm == "joint":
            add("full", anchor + update)
            add("standalone", update)
    pairs = [(k, "base") for k in values if k != "base"] + [
        ("joint", k) for k in ("independent", "uniform", "blind", "isolated")
    ]
    kind = "history" if role in ("w1", "history") else "prospective"
    points, ci = common.intervals(kind, family, cells, values, pairs)
    require(abs(expected - points["base"]) < 1e-10, "base mismatch")
    changes = {
        k: dict(spoil=int(((before == 1) & (v < 1)).sum()), rescue=int(((before < 1) & (v == 1)).sum()))
        for k, v in values.items()
    }
    groups = {
        key: dict(n=int(m.sum()), delta=float((values["joint"] - before)[m].mean()))
        for key, m in cells.items()
        if m.any()
    }
    return dict(
        owners=len(pos),
        hits=int(keep.sum()),
        points=points,
        ci=ci,
        changes=changes,
        nll=losses,
        groups=groups,
    )


def run(pin):
    spec = read_receipt(issue.ROOT / "issue.json", pin)
    require(
        not spec["allow_evaluation"]
        and not spec["allow_promotion"]
        and issue.binding(spec["binding"]["fit"]) == spec["binding"],
        "untrusted scores",
    )
    arrays = vars(issue.archive.load(issue.ROOT / "prices.npz", spec["sha256"]))
    reports = {}
    axes = dict(issue.model.data.inputs.products(), w1=issue.model.data.inputs.w1())
    for role, tape in arrays.items():
        if role in axes:
            pos, _ = issue.model.data.axes(axes[role])
            result = products(role, axes[role], pos)
        else:
            raw = issue.literal.incumbent(role)
            pos = raw.positions
            result = native(role, raw)
        require(
            spec["panels"][role]
            == dict(addresses=sha(pos), anchor=sha(result[-2]), slots=int((pos >= 0).sum())),
            "axis changed",
        )
        report = measure(role, tape, pos, *result)
        print(role, report["hits"], report["ci"]["joint - base"], report["changes"]["joint"])
        reports[role] = report
    require(set(reports) == {"history", "prospective", "w1", "h1", "np500"}, "incomplete panels")
    return reports


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(sys.argv[1])
    issue.archive.publish(
        issue.ROOT / "grade.json",
        scope,
        pin=sys.argv[1],
        code=digest(__file__),
        reports=result,
        allow_evaluation=False,
        allow_promotion=False,
    )
