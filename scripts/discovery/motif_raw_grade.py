"""Report all raw acquisition outcomes after both score tapes and prefixes are frozen."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import chem, usage
from scripts.discovery import motif_grade as grade
from scripts.discovery import motif_raw as raw
from scripts.discovery import motif_raw_order as order
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import prospective_judge
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

BASE = "aff406f97b0dde4fc3bb5de16c51ed3a06800c7847565c2ee7e668adc0543547"


def grade_inputs(pin, fit, ordered):
    bank, layout, tape, menus = rank.open_all(raw.ROLE, *raw.PINS)
    scores = raw.issue.kernel.open_prices(raw.TRIAL.issue, pin, raw.binding(fit, bank, layout))
    proposals = order.load(bank, fit, pin, ordered)
    reference = judge.issue.read_receipt(raw.original.ROOT / raw.ROLE / "grade.json", BASE)
    require(
        reference["issuer"] == data.digest(judge.__file__)
        and reference["allow_promotion"] is False
        and reference["owner_axis"] == data.sha(bank.ids)
        and tuple(proposals) == raw.issue.NAMES,
        "changed comparator or eligibility",
    )
    target = judge.labels(bank, layout, menus)
    require(
        reference["families"] == data.sha(target.family) and reference["truth"] == data.sha(target.truth_key),
        "target assignments changed",
    )
    arms = [judge.compute(layout, tape, menus, target)]
    for j, name in enumerate(raw.issue.NAMES):
        proposal = proposals[name]
        cols = proposal.positions[proposal.valid]
        require(np.array_equal(scores[j, cols], proposal.native[proposal.valid]), "prefix energy mismatch")
        arms.append(judge.compute(layout, scores[j : j + 1], {"evidence": proposal}, target))
    for key in ("evidence", "within"):
        previous = reference["report"]["details"]["all"]["orders"][key]
        reward = arms[0][0][key]
        require(
            abs(float(reward.mean()) - previous["expected_rr"]) < 1e-12
            and (arms[0][1][key] == 1).sum() == previous["first"],
            "changed original grade",
        )
    labels = prospective_judge.attach(bank.ids, prospective_judge.PIN)
    formula = [chem.parse_formula(name) for name in labels["formula"]]
    matrix = np.array([[f.get(k, 0) for k in chem.ELEMENTS] for f in formula], dtype=np.int64)
    target.cells.update(grade.chemistry(matrix))
    require(max(map(len, target.offered)) == 1, "multi-alias targets require explicit arbitration")
    return target, arms


def contrast(target, arms, key):
    scores = np.column_stack([work[0][key] for work in arms])
    rank = np.column_stack([work[1][key] for work in arms])
    require(scores.shape == rank.shape == (1438, 3) and np.isfinite(scores).all(), "incomplete owner grade")
    output = {}
    for name, mask in target.cells.items():
        if not mask.any():
            continue
        family = target.family[mask]
        effects = grade.rotation_grade.contrast(
            grade.ARMS, grade.PAIRS, family, {"rr25": scores[mask]}, bootstrap=len(np.unique(family)) >= 2
        )
        output[name] = dict(
            owners=int(mask.sum()),
            families=len(np.unique(family)),
            rr25=scores[mask].mean(0).tolist(),
            first=(rank[mask] == 1).sum(0).tolist(),
            paid=((rank[mask] > 0) & (rank[mask] <= 25)).sum(0).tolist(),
            retained=((rank[mask] > 0) & (rank[mask] <= 128)).sum(0).tolist(),
            reach={
                str(k): ((rank[mask] > 0) & (rank[mask] <= k)).sum(0).tolist() for k in (1, 5, 25, 64, 128)
            },
            matched=effects,
        )
    return output


def individual(target, arms):
    # Owner order is the existing observation axis. Zero denotes no retained rank.
    raw_rank = np.column_stack([a[1]["evidence"] for a in arms])
    formula_rank = np.column_stack([a[1]["within"] for a in arms])
    raw_rr = np.column_stack([a[0]["evidence"] for a in arms])
    formula_rr = np.column_stack([a[0]["within"] for a in arms])
    rows = dict(
        raw_rank=raw_rank,
        formula_rank=formula_rank,
        raw_rr=raw_rr,
        formula_rr=formula_rr,
        **{k: np.asarray(v, dtype=bool) for k, v in target.cells.items()},
    )
    loss = {}
    for key, mask in target.cells.items():
        if not mask.any():
            continue

        def alive(values, k, mask=mask):
            return (values[mask] > 0) & (values[mask] <= k)

        loss[key] = dict(
            delta=(formula_rr[mask] - raw_rr[mask]).mean(0).tolist(),
            displaced={
                str(k): (alive(formula_rank, k) & ~alive(raw_rank, k)).sum(0).tolist() for k in (1, 25, 128)
            },
            promotions={
                str(k): (alive(raw_rank, k) & ~alive(raw_rank, k)[:, 0, None]).sum(0).tolist()
                for k in (1, 25, 128)
            },
            demotions={
                str(k): (~alive(raw_rank, k) & alive(raw_rank, k)[:, 0, None]).sum(0).tolist()
                for k in (1, 25, 128)
            },
        )
    return rows, loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("issue", "fit", "order"):
        parser.add_argument("--" + name, required=True)
    opts = parser.parse_args()
    path = raw.ROOT / "grade.json"
    require(not path.exists() and not path.is_symlink(), "existing grade")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        target, arms = grade_inputs(opts.issue, opts.fit, opts.order)
        doc = dict(
            schema="casmi.motif.raw-grade.v1",
            arms=grade.ARMS,
            control=BASE,
            issue=opts.issue,
            fit=opts.fit,
            order=opts.order,
            truth=data.sha(target.truth_key),
            families=data.sha(target.family),
            issuer=data.digest(__file__),
            allow_promotion=False,
            results={key: contrast(target, arms, key) for key in ("evidence", "within")},
        )
        outcomes, doc["displacement"] = individual(target, arms)
        detail = raw.ROOT / "outcomes.npz"
        with detail.open("xb") as f:
            np.savez(f, **outcomes)
        doc.update(outcomes=data.digest(detail), usage=usage.process(), scope=scope.report())
        encoded = json.dumps(doc, allow_nan=False, indent=2) + "\n"
        with path.open("x") as f:
            f.write(encoded)
    print("Grade", data.digest(path), usage.process(), scope.report())
    print(doc["results"]["evidence"]["all"])


if __name__ == "__main__":
    main()
