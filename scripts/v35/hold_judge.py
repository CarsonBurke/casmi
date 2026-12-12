"""Grade one sealed V35 run against the same held acquisition cells and copy closure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33.physical_correction_fit import digest
from scripts.v33.response_tree import publish
from scripts.v34 import nomination_hold_judge as comparison
from scripts.v35 import hold, hold_controls

REFERENCE = "90ede04295479541e0dd98efa8b9aa619472d9ee31a00f8d2e86031d78ec75ee"


def transition(start, truth, partner, winners):
    """Each top choice belongs to one of four states. Exact ties stay separate."""
    mask = np.add.reduceat(winners.astype(np.int64), start[:-1])
    return np.select((mask > 1, winners[truth], winners[partner]), (3, 0, 1), default=2)


def summarize(start, components, truth, partner, scores, groups):
    scored = {key: comparison.measure(start, truth, partner, v) for key, v in scores.items()}
    state = {key: transition(start, truth, partner, row[1]) for key, row in scored.items()}
    # The earlier contrast implementation fixes a key for the treatment. No earlier
    # selection scores are present here. Every displayed comparison is full minus control.
    controls = {k: v for k, v in scored.items() if k != "full"}
    require("selection" not in controls, "reserved internal label")
    selected = dict(selection=scored["full"], **controls)
    cells = {}
    for name, mask in groups.items():
        r = comparison.contrast(start, components, mask, selected)
        r["scores"]["full"] = r["scores"].pop("selection")
        r["full_minus"] = r.pop("selection_minus")
        for key in controls:
            a, b = state[key][mask], state["full"][mask]
            joint = np.bincount(4 * a + b, minlength=16).reshape(4, 4)
            r["full_minus"][key]["transitions"] = joint.tolist()
        cells[name] = r
    return cells


def masks(start, p):
    component = np.repeat(p["component"].to_numpy(), 2)
    audit = json.loads(checked(comparison.COPY, comparison.AUDIT).read_bytes())
    bad = np.unpackbits(np.frombuffer(bytes.fromhex(audit["held_bad_component_hex"]), np.uint8)).astype(bool)
    n = np.diff(start)
    near = np.repeat(p["similarity"].to_numpy() >= 0.5, 2)
    multi = n >= 4
    require(
        len(component) == len(n) == len(bad) == 6408
        and multi.sum() == 2998
        and (multi & ~bad).sum() == 2978
        and (near & multi).sum() == 226
        and set(component[bad]).isdisjoint(component[~bad]),
        "wrong population or contamination mask",
    )
    return component, dict(
        multi=multi,
        clean_multi=multi & ~bad,
        near_multi=near & multi,
        other_multi=~near & multi,
        binary=n == 2,
        width4=n == 4,
        width6_8=(n >= 6) & (n <= 8),
        width10_plus=n >= 10,
        all=n >= 2,
    )


def load(root, sha):
    metadata = json.loads(checked(root / "receipt.json", sha).read_bytes())
    require(
        metadata["schema"] == "casmi.v35.held.v1"
        and metadata["role"] == "local_component_zero"
        and not metadata["allow_promotion"]
        and metadata["verification"] == hold.anonymous.VERIFY_SHA
        and tuple(metadata["arms"]) == hold.ARMS
        and metadata["order"] == "canonical candidate slots"
        and metadata["reader"] == digest(Path(hold.__file__))
        and metadata["permutation"] == digest(Path(hold.anonymous.__file__)),
        "invalid score provenance",
    )
    hold.check_fit(metadata["fit"], metadata["uniform"])
    hold._resolve(metadata["uniform"], metadata["grid"])
    with np.load(checked(root / "scores.npz", metadata["tape"]), allow_pickle=False) as tape:
        require(tuple(tape.files) == hold.ARMS, "unexpected score arms")
        scores = {k: tape[k] for k in hold.ARMS}
    for v in scores.values():
        hold._validate(v)
    return scores, metadata


def drift(start, truth, partner, baseline, uniform):
    a, first = comparison.measure(start, truth, partner, baseline)
    b, second = comparison.measure(start, truth, partner, uniform)
    return dict(
        max_delta=float(np.max(abs(uniform - baseline))),
        winner_changed=int(np.logical_or.reduceat(first != second, start[:-1]).sum()),
        rr_changed=int((a["rr"] != b["rr"]).sum()),
        delta_rr=float((b["rr"] - a["rr"]).mean()),
    )


def grade(root, sha, controls_sha):
    neural, meta = load(root, sha)
    report = json.loads(checked(comparison.REPORT, REFERENCE).read_bytes())
    require(
        report["judge"] == digest(Path(comparison.__file__))
        and report["sealed"] == comparison.SEALED
        and report["audit"] == comparison.AUDIT,
        "changed V34 judge",
    )
    p, d, existing = comparison.load()
    component, groups = masks(d["start"], p)
    scores = dict(neural, nom_complete=existing["complete"], fold_a=existing["raw"])
    truth = np.flatnonzero(d["owner"] == d["candidate"])
    partner = np.flatnonzero((d["owner"] ^ 1) == d["candidate"])
    sensitivity = {}
    require(bool(controls_sha) == meta["uniform"], "mismatched numerical controls")
    if meta["uniform"]:
        uniform = hold_controls.load(controls_sha, meta["grid"])
        for k, v in uniform.items():
            scores[k + "_uniform"] = v
            sensitivity[k] = drift(d["start"], truth, partner, existing[k], v)
    cells = summarize(d["start"], component, truth, partner, scores, groups)
    checks = 0
    for k, old in report["cells"].items():
        for a, previous in (("nom_complete", "complete"), ("fold_a", "raw")):
            require(cells[k]["scores"][a] == old["scores"][previous], "reference score drift")
            checks += len(old["scores"][previous])
    return dict(
        scores=sha,
        uniform=meta["uniform"],
        controls=controls_sha,
        drift=sensitivity,
        fit=meta["fit"],
        grid=meta["grid"],
        reference=REFERENCE,
        checks=checks,
        judge=digest(Path(__file__)),
        states=["correct", "original_partner", "another", "tie"],
        transition_order="control row, full column",
        cells=cells,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sha")
    parser.add_argument("--controls")
    args = parser.parse_args()
    root = hold.ROOT
    output = root / "grade.json"
    require(not output.exists(), "already graded")
    with Scope() as scope:
        report = grade(root, args.sha, args.controls)
    report.update(usage=process(), scope=scope.report())
    print(
        json.dumps(
            dict(
                sha=publish(output, report),
                checks=report["checks"],
                usage=report["usage"],
                scope=report["scope"],
            )
        )
    )
