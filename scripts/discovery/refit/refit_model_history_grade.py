"""One fixed paired read against 38008 using the independent signed 38041 controls."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import isomer_grade as judge
from scripts.discovery import isomer_grade_control as prior
from scripts.discovery import refit_model_catalogue as stream
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_history as history
from scripts.discovery import refit_model_history_fit as fit
from scripts.discovery import refit_model_history_issue as issuer

FIT_SHA = "8b75967f0838d714cee7841d60e71b18e7c955fe174c855d6b5b255bb7a0c56c"
ISSUE_SHA = "67abcf69eca4153ddbb5255a56084e3b8895c8b4ea7ada7995b4a9f49f05f5d2"
JUDGE_SHA = "8e454133ac73bb990154e8cb61f8693e5a98cfc6e1f2c5d7c0284282d4a83523"
CONTROL_SHA = "3eec849ef251fe102a2e201943ee770a3a808dd52b69caa1e814cf1e518d526c"
PAIRS = (
    ("joint", "v4_wide"),
    ("joint_m2", "v4_m2"),
    ("joint", "joint_m2"),
    ("v4_wide", "v4_m2"),
    ("joint", "v4_m2"),
)


def checked(path, shape, digest):
    data.require(
        path.is_file() and not path.is_symlink() and path.stat().st_size == 4 * np.prod(shape),
        "malformed scores",
    )
    scores = np.memmap(path, dtype="<f4", mode="r", shape=shape)
    data.require(
        data.sha(scores) == digest and all(np.isfinite(row).all() for row in scores), "invalid scores"
    )
    return scores


def tape():
    data.require(
        data.digest(prior.__file__) == CONTROL_SHA and data.digest(judge.__file__) == JUDGE_SHA,
        "changed evaluator",
    )
    proof = prior.entry(issuer.ISSUE / "scores.json", ISSUE_SHA)
    bank, layout = stream.open_bank(issuer.CATALOGUE)
    data.require(proof["binding"] == issuer.binding(FIT_SHA, bank, layout), "mismatched score axis")
    return checked(issuer.ISSUE / "scores.f32", (len(history.ARMS), stream.COMPARISONS), proof["scores"])


def main():
    out = fit.ROOT / "grade"
    data.require(not out.exists() and not out.is_symlink(), "already graded")
    with usage.Scope() as scope:
        scores = tape()
        control = prior.prepare(judge.CONTROL)
        order, report = judge.evaluate(control, scores, history.ARMS, pairs=PAIRS)
        stream.open_bank(issuer.CATALOGUE)
    report.update(
        issue=ISSUE_SHA,
        fit=FIT_SHA,
        arms=list(history.ARMS),
        script=data.digest(__file__),
        scope=scope.report(),
        process=usage.process(),
    )
    with TemporaryDirectory(dir=fit.ROOT, prefix=".grade-") as tmp:
        stage = Path(tmp)
        order.tofile(stage / "order.i32")
        (stage / "grade.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.rename(out)
    print("History", data.digest(out / "grade.json"), report["cells"]["all"]["scores"], report["process"])


if __name__ == "__main__":
    main()
