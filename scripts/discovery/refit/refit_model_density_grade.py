"""Verify native reproduction before grading either term removal on TRAIN."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from casmi import usage
from scripts.discovery import isomer_grade as judge
from scripts.discovery import isomer_grade_control as prior
from scripts.discovery import refit_model_catalogue as stream
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_density as trial
from scripts.discovery import refit_model_history_grade as previous

PIN = "7533b8bf22f9b785f41c20265468ceda9e1e4552faaa83c8a07a1b3cc25e16d3"
PAIRS = (
    ("center_wide", "v4_wide"),
    ("center_m2", "v4_m2"),
    ("cos_wide", "v4_wide"),
    ("cos_m2", "v4_m2"),
    ("center_wide", "center_m2"),
    ("cos_wide", "cos_m2"),
)


def native_agreement(scores, original):
    """All score bits must agree before any label is accessed."""
    match = {}
    for arm, row in (("v4_m2", 0), ("v4_wide", 2)):
        pin = data.sha(scores[trial.ARMS.index(arm)])
        data.require(pin == data.sha(original[row]), "different native scores")
        match[arm] = pin
    return match


def main():
    out = trial.ROOT / "grade"
    data.require(not out.exists() and not out.is_symlink(), "already graded")
    with usage.Scope() as scope:
        proof = prior.entry(trial.ROOT / "scores.json", PIN)
        bank, layout = stream.open_bank(trial.issuer.CATALOGUE)
        data.require(proof["binding"] == trial.binding(bank, layout), "different experiment")
        scores = previous.checked(
            trial.ROOT / "scores.f32", (len(trial.ARMS), stream.COMPARISONS), proof["scores"]
        )
        native = native_agreement(scores, previous.tape())
        control = prior.prepare(judge.CONTROL)
        order, result = judge.evaluate(control, scores, trial.ARMS, pairs=PAIRS)
        stream.open_bank(bank.sha256)
    result.update(
        issue=PIN,
        reference=previous.ISSUE_SHA,
        native=native,
        arms=trial.ARMS,
        script=data.digest(__file__),
        scope=scope.report(),
        usage=usage.process(),
    )
    with TemporaryDirectory(dir=trial.ROOT, prefix=".grade-") as tmp:
        stage = Path(tmp)
        order.tofile(stage / "order.i32")
        (stage / "grade.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        stage.rename(out)
    print("Density", data.digest(out / "grade.json"), result["cells"]["all"]["scores"], result["usage"])


if __name__ == "__main__":
    main()
