"""Verify two sealed scan policies and grade the original catalogue and exchange tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import isomer_exchange as exchange
from scripts.discovery import isomer_grade_hard as lab
from scripts.discovery import refit_model_data as data
from scripts.discovery import scan_grade_issue as issuer
from scripts.discovery.refit_model_data import require

JUDGE = "e13c1eba8603e002e7c4e25b2fd4c01b46f3d30fc7c82c265261b213c36c7ad3"
REFERENCE = "d2df5e3798642d4b6be823bfaa7a940ef6b832fddf7d7bb71ad09a372196cd14"
HARD = "bb4e02e195f4f60d3f7f1f8aeb808685467ddb78f82d61bd8ae1c05065b40ce2"
ORDER = "e97d8dd20dd4fd9cef40f4d599a4d2d3da78880e0e7a16dd9737e8fd0aa1c1cb"
CONTROL = "562a17e0bb62d6205f2d82cabbc74d66d275b031cde732ae318f74182cf40b9b"
EXCHANGE = "d87c5a6be64f853c1f02f944ab504c011380489bc857f158c32e810c885a8f4d"
EXCHANGE_CODE = "20d3e5a25353bb13efa887a865d8839ad9bb99f1802799a591e968f21b5843d8"
PAIRS = (("paired", "catalogue"), ("diagonal", "catalogue"), ("paired", "diagonal"))
ROOT = issuer.ROOT / "grade"


def reconcile(report, references, eligible):
    """Prove exact population parity and all historical catalogue and contrast means."""
    cells = report["cells"]
    for reference in references:
        for name, old in reference["cells"].items():
            row = cells[name]
            require(
                all(row[k] == old[k] for k in ("owners", "families", "matches")), "changed receiver subsets"
            )
            for arm in lab.original.ARMS:
                require(
                    row["ties"][arm] == old["ties"][arm]
                    and all(abs(row["scores"][arm][k] - v) < 1.0e-12 for k, v in old["scores"][arm].items()),
                    "historical control drift",
                )
    require(
        cells["eligible"]["owners"] == eligible.sum()
        and cells["complement"]["owners"] == (~eligible).sum()
        and len(eligible) == cells["all"]["owners"]
        and cells["eligible"]["matches"] + cells["complement"]["matches"] == cells["all"]["matches"],
        "changed multiscan subsets",
    )
    for arm in (*lab.original.ARMS, *issuer.ARMS):
        for metric in lab.judge.METRICS:
            pooled = sum(
                cells[k]["scores"][arm][metric] * cells[k]["owners"] for k in ("eligible", "complement")
            )
            require(
                abs(pooled / len(eligible) - cells["all"]["scores"][arm][metric]) < 1e-12,
                "unaccounted aggregate",
            )
        for key in ("close", "very_close", "eligible_close", "eligible_very_close"):
            if key in cells:
                score = cells[key]["scores"][arm]
                require(
                    abs(score["near_loss"] + score["far_loss"] + score["rr25"] - 1.0) < 1e-12,
                    "unaccounted near/far credit",
                )


def reciprocal(c, p, use, scores):
    """Extract only the four observed entries for each measured isomer pair."""
    a, b = p.a[use], p.b[use]
    require(len(a) > 0 and (a < b).all() and (c.bank.group[a] == c.bank.group[b]).all(), "exchange endpoints")
    comp = exchange.component_labels(np.column_stack((c.family[a], c.family[b])))
    sizes = np.bincount(comp)
    effective = len(comp) ** 2 / float(sizes @ sizes)
    slots = [exchange.slots(c, left, right) for left, right in ((a, a), (a, b), (b, b), (b, a))]
    assigned, both, same = [], [], []
    for row in scores.values():
        aa, ab, bb, ba = (row[i].astype(np.float64) for i in slots)
        require(np.isfinite([aa, ab, bb, ba]).all(), "nonfinite exchange scores")
        u, v = aa - ab, bb - ba
        assigned.append(exchange.credit(u, v))
        both.append((u > 0) & (v > 0))
        same.append(u * v < 0)
    values = dict(
        assigned=np.stack(assigned, axis=1), both=np.stack(both, axis=1), same=np.stack(same, axis=1)
    )
    cell = lab.judge.summarize(comp, tuple(scores), PAIRS, values, intervals=effective >= 20)
    cell["pairs"] = cell.pop("owners")
    cell["components"] = cell.pop("families")
    cell.update(effective=effective, owners=len(np.unique(np.r_[a, b])))
    return cell


def audit_exchange(c, scores, eligible, offsets):
    # Bind the exact earlier support before extracting any pair scores.
    obs, meta = exchange.measurements(c.bank.owners)
    p, census = exchange.roster(c, obs)
    record = lab.prior.entry(exchange.ROOT / "report.json", EXCHANGE)
    require(
        record["script"] == EXCHANGE_CODE
        and record["grade"] == REFERENCE
        and record["issued"] == ORDER
        and record["metadata"] == meta
        and record["census"] == census
        and np.array_equal(obs.scans >= 2, eligible)
        and data.sha(np.r_[np.int64(0), obs.scans.cumsum(dtype=np.int64)]) == offsets,
        "38122 pair support drift",
    )
    prior = lab.original.tape(ORDER, CONTROL)
    rows = dict(catalogue=prior[0], **dict(zip(issuer.ARMS, scores, strict=True)))
    output = {}
    strata = dict(p.strata())
    for key, n in (("close", 438), ("close_complete", 169)):
        ref = record["cells"][key]
        cell = reciprocal(c, p, strata[key], rows)
        old = ref["models"]["catalogue"]
        require(
            cell["pairs"] == n
            and cell["effective"] >= 20
            and all(cell[k] == ref[k] for k in ("pairs", "components", "owners", "effective"))
            and all(cell["scores"]["catalogue"][k] == old[k] for k in ("assigned", "both"))
            and round(cell["scores"]["catalogue"]["same"] * n) == old["same"],
            "38122 catalogue outcome drift",
        )
        output[key] = cell
    issuer.stream.release_pages(prior)
    return dict(reference=EXCHANGE, script=EXCHANGE_CODE, cells=output)


def run(pin, fit):
    require(
        data.digest(lab.__file__) == JUDGE
        and lab.REFERENCE == REFERENCE
        and data.digest(exchange.__file__) == EXCHANGE_CODE,
        "changed historical grade",
    )
    scores, eligible, binding = issuer.tape(pin, fit)
    require(
        eligible.dtype == bool and len(eligible) == 18038 and binding["shape"] == [2, 88171434],
        "changed activation support",
    )
    issuer.stream.release_pages(scores)
    # No answers or prior outcomes before authentication above.
    c = lab.prior.prepare(lab.judge.CONTROL)
    require(
        data.sha(c.bank.owners) == binding["owners"]
        and data.sha(c.layout.scores) == binding["offsets"]
        and int((c.answers < 0).sum()) == 446,
        "changed catalogue population",
    )
    ref = lab.prior.entry(lab.prior.ROOT / "grade" / "grade.json", REFERENCE)
    hard = lab.prior.entry(lab.prior.ROOT / "hard-grade" / "grade.json", HARD)
    require(
        ref["issued"] == ORDER
        and ref["fit"] == CONTROL
        and hard["baseline"] == REFERENCE
        and hard["grader"] == JUDGE
        and hard["controls"] == ref["controls"] == lab.judge.CONTROL,
        "unverified comparator",
    )
    order, report = lab.evaluate(c, scores, issuer.ARMS, PAIRS, eligible=eligible)
    issuer.stream.release_pages(scores)
    reconcile(report, (ref, hard), eligible)
    require(
        report["order"] == data.sha(order)
        and report["grader"] == JUDGE
        and report["allow_promotion"] is False,
        "grade provenance mismatch",
    )
    detail = audit_exchange(c, scores, eligible, binding["scans"]["offsets"])
    issuer.stream.open_bank(c.bank.sha256)
    report.update(
        issued=pin,
        fit=fit,
        eligibility=binding["scans"],
        evaluator=data.digest(__file__),
        paired_reference=HARD,
        exchange=detail,
        scope_note="Exposed TRAIN fold 0, supplied formula. Eligible means two or more measured scans.",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--fit", required=True)
    opts = parser.parse_args()
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(opts.pin, opts.fit)
    result.update(usage=usage.process(), scope=scope.report())
    with TemporaryDirectory(dir=ROOT.parent, prefix=".grade-") as tmp:
        stage = Path(tmp)
        (stage / "grade.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        stage.rename(ROOT)
    print("Grade", data.digest(ROOT / "grade.json"), result["usage"], result["scope"])


if __name__ == "__main__":
    main()
