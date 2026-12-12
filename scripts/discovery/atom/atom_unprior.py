"""Decompose signed exposed scores without touching either atom reader."""

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_contest_grade as contest
from scripts.discovery import atom_menu_issue as menu_issue
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

issue = contest.issue
grade = contest.grade
local = contest.local
PINS = dict(
    contest="c6daebc19edb073359fef127b60ed71fdb512a1cf5ddb95de5411151621f44fe",
    council="3f60afaa345795a6118538345203cc4e7e5cb2d5b6451617f0a7aa89276a00c0",
    leading="1f7dde19aa54190ee830479fad32b89801c0b926eec22d57acfb4457f594ca84",
    literal="0e6d0e8a6b595315e721db2b7ae57ea1efb661fb66b8205b2b0ee550d535d0aa",
)
ROOT = issue.ROOT.parent / "discovery_atom_unprior_20261212"


def arms(tape):
    # Contest's issue already removed the incumbent from all cumulative scores.
    g, i, j = (x.astype(float) for x in tape)
    require(g.shape == i.shape == j.shape and all(np.isfinite(x).all() for x in (g, i, j)), "scores")
    return dict(G=g, I=i, J=j, IG=i - g, JG=j - g, JI=j - i)


def prefix(price, valid, group, target, before, anchor):
    """Rank truth directly and also permute only within each old group of rank slots."""
    found = target >= 0
    rows = np.flatnonzero(found)
    label = target[rows, None]
    slot = np.arange(valid.shape[1])
    match = valid[rows] & (group[rows] == group[rows, label[:, 0], None])
    rivals = match & (slot != label)
    counts = rivals.sum(1)
    eligible = counts > 0
    slots = np.sort(np.where(match, slot, valid.shape[1]), axis=1)
    rr, wins = {}, {}

    def evaluate(name, score):
        z = score[rows]
        truth = np.take_along_axis(z, label, axis=1)
        above = (z > truth) | ((z == truth) & (slot < label))
        rank = (above & valid[rows]).sum(1)
        matched = slots[np.arange(len(rows)), (above & match).sum(1)]
        if name == "base":
            require(np.array_equal(rank, target[rows]) and np.array_equal(rank, matched), "base ranks")
        for suffix, position in (("", rank), ("_matched", matched)):
            out = before.copy()
            out[rows] = np.where(position == target[rows], before[rows], 1.0 / (1 + position))
            rr[name + suffix] = out
        won = ((truth > z) + 0.5 * (truth == z)) * rivals
        wins[name] = won.sum(1)[eligible] / counts[eligible]

    evaluate("base", anchor)
    for arm, raw in arms(price).items():
        evaluate(arm, raw)
        evaluate("add_" + arm, anchor + 0.25 * raw)
    del rr["base_matched"]
    return rr, wins, rows[eligible], int(counts.sum())


def report(kind, family, cells, scores, pair=False):
    pairs = [(key, "base") for key in scores if key not in ("base", "chance")]
    if pair:
        pairs += [(key, "chance") for key in scores if key != "chance"]
    for name in scores:
        if name.startswith(("JG", "JI", "add_JG", "add_JI")):
            pairs.append((name, name.replace("JG", "J").replace("JI", "J")))
    points, ci = contest.common.intervals(kind, family, cells, scores, pairs)
    return dict(points=points, ci=ci)


def products(menu, full, eligible):
    require(np.array_equal(menu.valid, eligible), "incomplete Council")
    ref = grade.historical(menu) if menu.role == "w1" else grade.product(menu)
    tie = menu.sid if ref.tie is None else ref.tie
    pos = issue.model.data.leading(ref.scores, eligible, tie)
    group = menu.groups if ref.member is None else 2 * menu.groups + ref.member

    def rr(score):
        return grade.outcomes(ref, menu.groups, score, eligible)["rr"]

    before = rr(ref.scores)
    hit = ref.hit.ravel()[pos] & (pos >= 0)
    target = np.where(hit.any(1), hit.argmax(1), -1)
    anchor = np.where(pos >= 0, ref.scores.ravel()[pos], 0.0)
    result = target, before, ref.family, ref.cells, anchor, ref.expected
    tape = [full[k] for k in menu_issue.ARMS]
    if menu.role == "w1":
        leading = issue.archive.load(menu_issue.directory("council") / "leading.npz", PINS["leading"])
        require(np.array_equal(leading.positions, pos), "address drift")
        top = leading.logits[:3]
    else:
        top = [np.where(pos >= 0, z.ravel()[pos], 0.0) for z in tape]
    return pos, group.ravel()[pos], result, top, {k: rr(z) for k, z in arms(tape).items()}


def literals(role):
    x, full, top = local.read(role, "council", PINS["literal"])
    result = contest.native(role, x)
    truth = local.labels(role, x)[0]["truth_key"].to_numpy().astype("S14")

    def rr(score):
        order = local.challenge.ordered(x.owner, x.key, x.tie, score)
        return local.challenge.credit(local.challenge.rank_of(x.owner, x.key, truth, order))

    def tape(scores):
        return [scores[k] for k in ("atom", "global", "intact")]

    require(np.array_equal(rr(x.score), result[1]), "literal grade")
    return x.positions, x.group[x.top], result, tape(top), {k: rr(z) for k, z in arms(tape(full)).items()}


def run():
    spec = read_receipt(issue.ROOT / "issue.json", PINS["contest"])
    require(
        not spec["allow_evaluation"]
        and not spec["allow_promotion"]
        and issue.binding(spec["binding"]["fit"]) == spec["binding"],
        "untrusted contest",
    )
    menus = menu_issue.load("council", PINS["council"])
    arrays = vars(issue.archive.load(issue.ROOT / "prices.npz", spec["sha256"]))
    require(set(arrays) == {"history", "prospective", "w1", "h1", "np500"}, "unexpected panel")
    reports = {}
    for role, raw in arrays.items():
        pos, group, result, top, full = products(*menus.pop(role)) if role in menus else literals(role)
        target, before, family, cells, anchor, expected = result
        valid = pos >= 0
        require(
            spec["panels"][role] == dict(addresses=sha(pos), anchor=sha(anchor), slots=int(valid.sum()))
            and raw.shape == (len(issue.NAMES), *pos.shape)
            and not raw[:, ~valid].any(),
            "wrong contest axes",
        )
        kind = "history" if role in ("w1", "history") else "prospective"
        summary = dict(
            owners=len(pos),
            hits=int((target >= 0).sum()),
            full=report(kind, family, cells, dict(base=before, **full)),
        )
        require(abs(summary["full"]["points"]["base"] - expected) < 1e-10, "baseline mismatch")
        for model, data in (("contest", raw[:3]), ("council", top)):
            rr, wins, idx, count = prefix(data, valid, group, target, before, anchor)
            wins["chance"] = np.full(len(idx), 0.5)
            summary[model] = dict(
                rr=report(kind, family, cells, rr),
                pairs=report("prospective", family[idx], {}, wins, pair=True),
                matched_owners=len(idx),
                rivals=count,
            )
            print(role, model, summary[model]["rr"]["ci"]["add_JG - base"], flush=True)
        reports[role] = summary
    return reports


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        results = run()
    issue.archive.publish(
        ROOT / "grade.json",
        scope,
        code=digest(__file__),
        reports=results,
        pins=PINS,
        allow_evaluation=False,
        allow_promotion=False,
    )
