"""Grade independently signed optimizer treatments against the actual archived control.

The supplied CUDA issuer does not require deterministic reductions. Re-running
the control changed scores, so its reissue is a replay diagnostic only. Read
all original comparator bytes, including null prices, from the 40093 release.
Neither release is rewritten, and the comparison has a distinct content hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import cleavage_dynamics_issue as trial
from scripts.discovery import cleavage_issue
from scripts.discovery import event_grade as grade
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

FIT = "0a966c75fad708fe7ea8967d1859ea97a54dc125fd56675716f01f8d6d738d82"
ISSUE = {
    "receiver": "27f1c1ca2ed678a05f2965864e8bb35cf0bd1fb528ed7fb774bc72062617f549",
    "historical": "fd428effa9d0b29288a905f74b66e9241260c53dd12e070116cbcb240dbb4def",
}
ARCHIVE = {
    "receiver": "0a77e7ed589664488a76c2c0204b6bbe69124370838b0601c18704b007f8dab0",
    "historical": "52dae2242b445f5da36720ed398c31dce002be1fef8dc51750862b487b46a43f",
}
CONTROL = ("factor", "factor_joint")


def discrepancy(before, after, valid):
    differences = before[valid].astype(float) - after[valid]
    changed = (before != after).any(1)

    def order(array):
        return np.argsort(-array[changed], axis=1, kind="stable")

    moved = order(before) != order(after)
    return dict(
        count=int(np.count_nonzero(differences)),
        maximum=float(np.abs(differences).max(initial=0)),
        rms=float(np.sqrt(np.mean(differences**2))),
        rows=int(changed.sum()),
        moved=int(moved.sum()),
        reordered=int(moved.any(1).sum()),
    )


def comparison(current, previous, valid):
    """Select one entire independently issued model for each requested arm."""
    require(current.menu == previous.menu and current.arms == trial.ARMS, "changed physical issue")
    plan = {name: previous if name in CONTROL else current for name in trial.ARMS}
    diagnostics = {}
    for name in CONTROL:
        old, new = previous.arms.index(name), current.arms.index(name)
        diagnostics[name] = discrepancy(previous.logits[old], current.logits[new], valid)
        diagnostics[name]["null_changed"] = int((previous.miss[old] != current.miss[new]).sum())

    def read(attr):
        return np.stack([getattr(source, attr)[source.arms.index(k)] for k, source in plan.items()])

    logits, miss = read("logits"), read("miss")
    lineage = dict(
        menu=current.menu,
        arms={k: v.sha256 for k, v in plan.items()},
        logits=data.sha(logits),
        miss=data.sha(miss),
    )
    pin = hashlib.sha256(json.dumps(lineage, sort_keys=True).encode()).hexdigest()
    tape = cleavage_issue.Tape(current.menu, pin, trial.ARMS, logits, miss)
    for i, (name, source) in enumerate(plan.items()):
        j = source.arms.index(name)
        require(
            np.array_equal(tape.logits[i].view(np.uint32), source.logits[j].view(np.uint32))
            and np.array_equal(tape.miss[i].view(np.uint32), source.miss[j].view(np.uint32)),
            "altered independent prices",
        )
    return tape, lineage, diagnostics


def assess(role):
    pairs, primary = grade.declaration(trial)
    current = trial.load(ISSUE[role], FIT, role)
    previous = trial.parent.load(trial.CONTROL[role], trial.PARENT, role)
    ref = grade.context.reference(role)
    base = grade.old.cleavage_base.load(role)
    bridge, sites = grade.alias.physical(role)
    require(
        bridge.role == role and bridge.menu == ref["menu"] and bridge.sha256 == ref["physical"]["bridge"],
        "changed physical bridge",
    )
    valid = bridge.index != 0
    grade.stats.verify_tape(current, ISSUE[role], ref["menu"], valid)
    grade.stats.verify_tape(previous, trial.CONTROL[role], ref["menu"], valid)
    tape, lineage, differences = comparison(current, previous, valid)
    del current, previous
    original = cleavage_issue.load(ref["issue"], ref["fit"], role)
    scores, checks = grade.verify(trial, tape, tape.sha256, original, ref, base, valid)
    grade.stats.verify_tape(tape, tape.sha256, ref["menu"], valid)
    rows = grade.population(role, scores, ref)
    result = grade.summarize(role, scores, ref, rows, bridge, sites, pairs)
    archive = (grade.ROOT / "conditional_cleavage" / role / "grade.json").read_bytes()
    require(hashlib.sha256(archive).hexdigest() == ARCHIVE[role], "changed archived grade")
    old = json.loads(archive)
    require(
        old["issue"] == trial.CONTROL[role]
        and old["fit"] == trial.PARENT
        and all(old[k] == result[k] for k in ("target", "family", "positions", "labels")),
        "different labels or reference",
    )
    for name in CONTROL:
        require(
            result["cells"]["all"]["scores"][name] == old["cells"]["all"]["scores"][name],
            "different comparator grade",
        )
        if role == "historical":
            require(
                result["full"]["scores"]["exact"][name] == old["full"]["scores"]["exact"][name],
                "different historical score",
            )
    dependencies = (
        trial,
        trial.TRAIN,
        trial.parent,
        grade,
        grade.event_issue,
        grade.alias,
        grade.context,
        grade.old,
        grade.old.cleavage_base,
        grade.stats,
        cleavage_issue,
        grade.live,
        grade.live.judge,
    )
    result.update(
        schema="casmi.discovery.cleavage-dynamics.archived-comparison.v1",
        role=role,
        fit=FIT,
        treatments=ISSUE[role],
        reference=ARCHIVE[role],
        control_fit=trial.PARENT,
        comparison=tape.sha256,
        lineage=lineage,
        replay_differences=differences,
        checks=checks,
        bridge=bridge.sha256,
        offsets=base.sha256,
        primary=" - ".join(primary),
        grader=data.digest(__file__),
        sources={k.__name__: data.digest(k.__file__) for k in dependencies},
        allow_promotion=False,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=tuple(ISSUE))
    role = parser.parse_args().role
    path = trial.TRAIN.ROOT / "archived_comparison" / role
    require(not path.exists() and not path.is_symlink(), "already graded")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = assess(role)
    doc.update(usage=usage.process(), scope=scope.report())
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "published"
        stage.mkdir()
        (stage / "grade.json").write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        stage.rename(path)
    print(data.digest(path / "grade.json"), doc["usage"], doc["scope"])
    if role == "historical":
        print(doc["full"]["scores"]["exact"])
    else:
        print({k: v["rr25"] for k, v in doc["cells"]["all"]["scores"].items()})


if __name__ == "__main__":
    main()
