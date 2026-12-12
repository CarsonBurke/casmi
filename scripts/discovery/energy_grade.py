"""Post-issue catalogue grade of measured energy association and its sign control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import energy_grade_issue as issuer
from scripts.discovery import isomer_grade_hard as lab
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

JUDGE = "e13c1eba8603e002e7c4e25b2fd4c01b46f3d30fc7c82c265261b213c36c7ad3"
REFERENCE = "d2df5e3798642d4b6be823bfaa7a940ef6b832fddf7d7bb71ad09a372196cd14"
ORDER = "e97d8dd20dd4fd9cef40f4d599a4d2d3da78880e0e7a16dd9737e8fd0aa1c1cb"
CONTROL = "562a17e0bb62d6205f2d82cabbc74d66d275b031cde732ae318f74182cf40b9b"
PAIRS = (("aligned", "catalogue"), ("flipped", "catalogue"), ("aligned", "flipped"))
ROOT = issuer.ROOT / "grade"


def reconcile(report, reference, eligible):
    """Prove every shared control mean and decomposition on an unchanged population."""
    cells = report["cells"]
    for name, old in reference["cells"].items():
        row = cells[name]
        require(all(row[k] == old[k] for k in ("owners", "families", "matches")), "changed receiver subsets")
        for arm in lab.original.ARMS:
            require(
                row["ties"][arm] == old["ties"][arm]
                and all(abs(row["scores"][arm][k] - v) < 1.0e-12 for k, v in old["scores"][arm].items()),
                "38066 reference drift",
            )
    require(
        cells["eligible"]["owners"] == eligible.sum()
        and cells["complement"]["owners"] == (~eligible).sum()
        and len(eligible) == cells["all"]["owners"]
        and cells["eligible"]["matches"] + cells["complement"]["matches"] == cells["all"]["matches"],
        "changed energy subsets",
    )
    for arm in (*lab.original.ARMS, *issuer.ARMS):
        for metric in lab.judge.METRICS:
            pooled = sum(
                cells[k]["scores"][arm][metric] * cells[k]["owners"] for k in ("eligible", "complement")
            )
            require(
                abs(pooled / len(eligible) - cells["all"]["scores"][arm][metric]) < 1.0e-12,
                "unaccounted aggregate",
            )
        for key in ("close", "very_close", "eligible_close", "eligible_very_close"):
            if key in cells:
                score = cells[key]["scores"][arm]
                require(
                    abs(score["near_loss"] + score["far_loss"] + score["rr25"] - 1.0) < 1e-12,
                    "unaccounted near/far credit",
                )


def run(pin, fit):
    require(data.digest(lab.__file__) == JUDGE and lab.REFERENCE == REFERENCE, "changed paired grade")
    # No opening the answer ledger or prior grades before checking the issued predictions.
    scores, eligible, binding = issuer.tape(pin, fit)
    require(
        eligible.dtype == bool and len(eligible) == 18038 and binding["shape"] == [2, 88171434],
        "unexpected price support",
    )
    issuer.stream.release_pages(scores)
    c = lab.prior.prepare(lab.judge.CONTROL)
    require(
        data.sha(c.bank.owners) == binding["owners"]
        and data.sha(c.layout.scores) == binding["offsets"]
        and int((c.answers < 0).sum()) == 446,
        "different catalogue population",
    )
    reference = lab.prior.entry(lab.prior.ROOT / "grade" / "grade.json", REFERENCE)
    require(reference["issued"] == ORDER and reference["fit"] == CONTROL, "different control issue")
    order, report = lab.evaluate(c, scores, issuer.ARMS, PAIRS, eligible=eligible)
    issuer.stream.release_pages(scores)
    reconcile(report, reference, eligible)
    require(
        report["order"] == data.sha(order) and report["grader"] == JUDGE and not report["allow_promotion"],
        "grade provenance mismatch",
    )
    issuer.stream.open_bank(c.bank.sha256)
    report.update(
        issued=pin,
        fit=fit,
        eligibility=binding["energy"],
        evaluator=data.digest(__file__),
        scope_note="Exposed TRAIN fold 0, supplied composition, unrestricted depth within signed catalogue.",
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
