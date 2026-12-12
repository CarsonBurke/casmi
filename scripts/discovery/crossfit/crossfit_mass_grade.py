"""Grade cross-fitted rival objectives on the fixed supplied-formula development catalogue."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import (
    adaptive_grade,
    adaptive_issue,
    catalogue_replay,
    challenge_grade,
    fit_structure_bank,
    fit_structure_issue,
    join_grade,
    join_issue,
    rel_bank,
    rel_reader_grade,
    rotation_grade,
    rotation_grade_issue,
    verify_pair_decisions,
)
from scripts.discovery import crossfit_mass_issue as issue
from scripts.discovery import round_grade as lab
from scripts.discovery.refit_model_data import require

ARMS = ("structure", "uniform", "leaders", "uncertainty", "stratified")
SLOTS = (challenge_grade.CONTROL, *ARMS[1:])
PAIRS = tuple((arm, other) for i, arm in enumerate(ARMS) for other in ARMS[:i])


def check_issue(fit, now, old):
    """Only the inference axes must agree. The new proposal replaces the old rotation."""
    require(
        fit == now["fit"] != old["fit"] == now["adaptive_fit"] == join_issue.ADAPTIVE_FIT
        and now["adaptive_issue"] == join_issue.ADAPTIVE_ISSUE
        and now["adaptive_contract"] == old["contract"]
        and now["catalogue"] == catalogue_replay.RECEIPT_SHA
        and now["inherited"] == issue.release.OOF
        and now["bank"] == issue.BANK
        and tuple(old["arms"]) == adaptive_grade.NEW
        and old["shape"] == [5, 88_171_434]
        and tuple(now["arms"]) == ARMS[1:]
        and now["shape"] == [len(ARMS) - 1, 88_171_434]
        and now["observations"] == old["projections"]["structure"] == "original"
        and old["latent"]["structure"] == 1024
        and now["projections"] == dict.fromkeys(ARMS[1:], "original")
        and now["latent"] == dict.fromkeys(ARMS[1:], 1024)
        and now["allow_promotion"] is old["allow_promotion"] is False
        and now["allow_evaluation"] is False
        and all(now[k] == old[k] for k in issue.AXES),
        "wrong comparison axes or training source",
    )


def release(pin, fit):
    require(
        lab.data.digest(lab.__file__) == rotation_grade.PARENT_JUDGE
        and lab.data.digest(rotation_grade.__file__) == challenge_grade.GRADER
        and lab.data.digest(challenge_grade.__file__) == adaptive_grade.GRADER
        and lab.data.digest(adaptive_grade.__file__) == join_grade.GRADER
        and lab.data.digest(verify_pair_decisions.__file__) == join_grade.VERIFIER
        and lab.data.digest(join_grade.__file__)
        == "b18862665ded42672c8d7ac5c607506b84997312953ce7f72bde44e7c81deca4"
        and lab.data.digest(rel_reader_grade.__file__)
        == "4cee1ab7a6e2d27c8ffcf45e6e6a42ca77e06629647ce9a2378e522e44398735",
        "changed comparison protocol",
    )
    current, proof = issue.tape(pin, fit)
    previous, old = adaptive_issue.tape(join_issue.ADAPTIVE_ISSUE, join_issue.ADAPTIVE_FIT)
    check_issue(fit, proof, old)
    reference = lab.prior.entry(adaptive_issue.ROOT / "grade/grade.json", join_grade.REFERENCE)
    require(
        reference["fit"] == old["fit"]
        and reference["issued"] == join_issue.ADAPTIVE_ISSUE
        and tuple(reference["arms"]) == adaptive_grade.ARMS
        and reference["catalogue"] == proof["catalogue"]
        and reference["answers"] == catalogue_replay.ANSWER_SHA
        and reference["evaluator"] == join_grade.GRADER
        and reference["verifier"] == join_grade.VERIFIER
        and reference["allow_promotion"] is False,
        "untrusted archived Structure grade",
    )
    rows = rotation_grade_issue.Rows(previous, current, (adaptive_grade.NEW.index("structure"),))
    return rows, proof, reference


def named(cells, previous):
    """Only the frozen helper's internal reference slot is named rot_pair."""
    for cell in cells.values():
        for field in ("scores", "ties"):
            if field in cell:
                require(tuple(cell[field]) == SLOTS, "wrong diagnostic order")
                cell[field] = dict(zip(ARMS, cell[field].values(), strict=True))
        matched = cell["matched"]
        require(tuple(matched) == tuple(f"{k} - {SLOTS[0]}" for k in ARMS[1:]), "wrong contrasts")
        cell["matched"] = {f"{k} - structure": matched[f"{k} - {SLOTS[0]}"] for k in ARMS[1:]}
    rotation_grade.verify_cells(previous, cells, ("structure",))
    rotation_grade.check_matches(tuple((k, "structure") for k in ARMS[1:]), cells)
    return cells


def primary(family, credit, *, draws=lab.judge.DRAWS):
    require(
        credit.shape == (len(family), len(ARMS), 3)
        and np.isfinite(credit).all()
        and np.all((credit >= 0) & (credit <= 1)),
        "invalid credit",
    )
    a, b = zip(*((ARMS.index(a), ARMS.index(b)) for a, b in PAIRS), strict=True)
    delta = credit[:, a] - credit[:, b]
    pointwise, simultaneous = lab.intervals(family, delta, draws=draws)
    mean = delta.mean(0)
    return {
        metric: {
            f"{x} - {y}": dict(
                delta=float(mean[i, j]),
                bootstrap95=pointwise[i, j].tolist(),
                simultaneous95=simultaneous[i, j].tolist(),
            )
            for i, (x, y) in enumerate(PAIRS)
        }
        for j, metric in enumerate(lab.judge.METRICS)
    }


def compact(native, rows):
    """Join physical isomer-store identities to FIT slots, rejecting gaps between groups."""
    j = np.searchsorted(native.rep_start, rows, side="right") - 1
    local = rows - native.rep_start[j]
    keep = (j >= 0) & (local >= 0) & (local < np.diff(native.off)[j])
    slots = np.where(keep, native.off[j] + local, -1)
    require(np.array_equal(rel_bank.sids(native, slots), np.where(keep, rows, -1)), "changed address")
    return slots.astype(np.int32)


def touched(candidate, slot):
    """The sentinel -1 is never an exposure, even when it precedes the first slot."""
    j = np.searchsorted(candidate, slot)
    return (j < len(candidate)) & (candidate[np.minimum(j, len(candidate) - 1)] == slot) & (slot >= 0)


def proposal_contacts(table, slot):
    """Record whether an identity appears as a sampled competitor or in either exact prefix."""
    n = len(table.slots)
    require(
        table.maps.ndim == 2
        and len(table.maps) == 24
        and np.all(table.maps[:, -1] == n)
        and np.all((table.maps[:, :-1] >= 0) & (table.maps[:, :-1] < n))
        and table.prefix.ndim == 2
        and table.prefix.shape[1] == 31
        and np.all((table.prefix >= 0) & (table.prefix <= n))
        and np.all(np.diff(table.slots) > 0),
        "wrong schedule or sentinel",
    )
    local = np.where(touched(table.slots, slot), np.searchsorted(table.slots, slot), n)
    mark = np.zeros(n + 1, np.uint8)
    mark[table.maps[:, :-1]] = 1
    # Exhaustive inventories have no additional projected rivals in any arm.
    prefix = table.prefix[table.population[table.groups] > 32]
    mark[prefix] |= 2
    mark[prefix[:, :8]] |= 4
    mark[-1] = 0
    require(mark[:-1].all(), "undrawn union member")
    return tuple((mark[local] & bit) != 0 for bit in (1, 4, 2))


def contacts(c, pin):
    from scripts.discovery import crossfit_mass_bank

    fit = fit_structure_issue.load_fit()
    rows = rel_bank.sids(c.bank, c.answers)
    slot = compact(fit.bits.bank, rows)
    first, rest = rel_reader_grade.rotation_rows(fit)
    archived = touched(first, rows) | touched(rest, rows)
    require(archived.sum() == 5003, "changed archived exposure")
    del first, rest, fit
    ancestor = np.zeros(len(rows), bool)
    for i in (0, 1):
        ancestor |= touched(fit_structure_bank.read(i, issue.release.SUPPORT).slots, slot)
    uniform, head, prefix = proposal_contacts(crossfit_mass_bank.read(pin), slot)
    union = archived | ancestor | uniform | prefix
    require(not union[c.answers < 0].any() and np.all(~head | prefix), "impossible exposure")
    return dict(
        archived=archived,
        ancestor=ancestor,
        uniform=uniform,
        head=head,
        prefix=prefix,
        head_only=head & ~uniform,
        head_or_tail=head | uniform,
        prefix_or_tail=prefix | uniform,
        untouched=(c.answers >= 0) & ~union,
    )


def margins(c, rows, order):
    """Truth minus highest distinct rival, only on indexed non-singleton compositions."""
    width = np.diff(c.layout.scores)
    active = (c.answers >= 0) & (width > 1)
    start = c.layout.scores[:-1][active]
    base = c.bank.rep_start[c.bank.group[active]]
    target = c.answers[active] - c.layout.starts[active]
    result = np.zeros((len(active), len(ARMS)))
    for j, row in enumerate(rows):
        top = order[j, active, :2] - base[:, None]
        wrong = np.where(top[:, 0] == target, top[:, 1], top[:, 0])
        require(np.all((wrong >= 0) & (wrong < width[active]) & (wrong != target)), "invalid margin rival")
        result[active, j] = row[start + target].astype(float) - row[start + wrong]
    return result, active


def matched(group, touched, delta):
    """Compare like compositions with both exposure states, weighted by exposed count."""
    _, code = np.unique(group, return_inverse=True)
    n = np.bincount(code)
    h = np.bincount(code, weights=touched)
    have = (h > 0) & (n > h)
    common = have[code]
    exposed = common & touched
    if not exposed.any():
        return dict(owners=0, exposed=0, groups=0)
    total = np.zeros((len(n), delta.shape[1]))
    np.add.at(total, code[~touched], delta[~touched])
    effect = (delta[exposed] - total[code[exposed]] / (n - h)[code[exposed], None]).mean(0)
    return dict(
        owners=int(common.sum()),
        exposed=int(exposed.sum()),
        groups=int(have.sum()),
        rr25=float(effect[0]),
        margin=float(effect[1]),
    )


def diagnose(c, rows, order, credit, pin):
    support = contacts(c, pin)
    margin, valid = margins(c, rows, order)
    width = np.diff(c.layout.scores)
    cells = {}
    for name, mask in {
        **support,
        "without_head": (c.answers >= 0) & ~support["head"],
        "wide": width >= 10000,
    }.items():
        if not mask.any():
            cells[name] = dict(owners=0)
            continue
        family = c.family[mask]
        use = mask & valid
        row = dict(
            owners=int(mask.sum()),
            families=len(np.unique(family)),
            rr25=dict(zip(ARMS, credit[mask, :, 0].mean(0).tolist(), strict=True)),
            margin_owners=int(use.sum()),
        )
        if use.any():
            row["margin"] = dict(zip(ARMS, margin[use].mean(0).tolist(), strict=True))
        if row["families"] >= 2:
            row["effects"] = primary(family, credit[mask])["rr25"]
        cells[name] = row
    delta = np.column_stack((credit[:, 2, 0] - credit[:, 1, 0], margin[:, 2] - margin[:, 1]))
    within = {
        k: matched(c.bank.group[mask], support["head"][mask], delta[mask])
        for k, mask in {"all": valid, "outside_uniform": valid & ~support["uniform"]}.items()
    }
    return dict(cells=cells, matched=within)


def run(pin, fit):
    rows, proof, ref = release(pin, fit)
    c = catalogue_replay.prepare(lab.judge.CONTROL)
    require(len(c.answers) == 18038 and (c.answers < 0).sum() == 446, "changed population")
    slots, family, owners, subsets, _ = lab.reciprocal_indices(c)
    order, counts, uniform, nearest, restricted, pairs = lab.reduce_rows(c, ARMS, rows, slots)
    join_grade.verify_control(adaptive_issue.ROOT / "grade", ref, order, counts)
    cells, credit = challenge_grade.owner_grade(c, SLOTS, counts, uniform, nearest, restricted)
    exchange, stages = challenge_grade.pair_grade(SLOTS, pairs, family, owners, subsets, credit)
    report = dict(
        issued=pin,
        fit=fit,
        reference=join_grade.REFERENCE,
        binding=proof,
        arms=ARMS,
        catalogue=c.bank.sha256,
        answers=catalogue_replay.ANSWER_SHA,
        bootstrap=lab.judge.DRAWS,
        effects=primary(c.family, credit),
        cells=named(cells, ref["cells"]),
        contact=diagnose(c, rows, order, credit, proof["bank"]),
        exchange=dict(
            cells=named(exchange, ref["exchange"]["cells"]), stages=named(stages, ref["exchange"]["stages"])
        ),
        transitions=challenge_grade.rank_transitions(ARMS, c.answers, credit),
        agreement={
            f"{a} - {b}": float(np.mean(order[ARMS.index(a), :, 0] == order[ARMS.index(b), :, 0]))
            for a, b in PAIRS
        },
        order=lab.data.sha(order),
        counts=lab.data.sha(counts),
        payload_shapes=dict(order=order.shape, counts=counts.shape),
        evaluator=lab.data.digest(__file__),
        verifier=join_grade.VERIFIER,
        allow_promotion=False,
    )
    report["verification"] = verify_pair_decisions.verify(c, ARMS, rows, report)
    return order, counts, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--fit", required=True)
    args = parser.parse_args()
    root = issue.ROOT / "grade"
    require(not root.exists() and not root.is_symlink(), "grade exists")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        order, counts, report = run(args.issue, args.fit)
        with TemporaryDirectory(dir=root.parent, prefix=".grade-") as tmp:
            stage = Path(tmp)
            for key, value in (("order", order), ("counts", counts)):
                path = stage / f"{key}.i32"
                value.tofile(path)
                require(lab.data.digest(path) == report[key], "changed grade payload")
            report.update(process=usage.process(), scope=scope.report())
            (stage / "grade.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            stage.rename(root)
    print("Grade", lab.data.digest(root / "grade.json"), usage.process(), scope.report())
    print(report["cells"]["all"]["scores"], report["effects"]["rr25"])


if __name__ == "__main__":
    main()
