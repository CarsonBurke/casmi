"""Frozen one-spectrum evidence on exact development challenges. Aggregate diagnostics only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.discovery import ion_transfer_ancestry as ancestry
from scripts.discovery import ion_transfer_policy as policy
from scripts.v33.blind_split import _sha

ROOT = Path("data/tmp/ion_transfer_20261211")
AUDIT = ROOT / "support.json"
RESULT = ROOT / "scores.json"


def gates(ancestry_data, duels, valid):
    """Eligibility by acquisition, identity and family, separate from the score."""
    d = ancestry_data
    idx = duels[:, 0]
    flags = d["query"]

    def block(fields):
        return np.logical_or.reduce([sub[k] for sub in flags.values() for k in fields])

    exposed = block(("owner", "key", "alias", "identity", "unresolved", "row", "spec_id", "copy"))
    skeleton = exposed | block(("skeleton", "oof_skeleton"))
    chemistry = skeleton | block(("formula",))
    family = ancestry.closed_family(d["family"], chemistry)
    candidate = np.logical_or.reduce([v for group in d["candidate"].values() for v in group.values()])
    return {
        "untied": valid,
        "owner_identity_scan": ~exposed[idx],
        "skeleton": ~skeleton[idx],
        "formula": ~chemistry[idx],
        "family": ~family[idx],
        "historical": ~d["historical"][idx],
        "condition": d["sizes"][idx] > 0,
        "candidate": ~candidate,
        "cache": d["graphs"],
    }


def project():
    panel, rows, issued, menu, score, duels, truth, weight, details = policy.direct()
    debit, oracle, pair_gain = policy.oracle(menu, truth, rows, score, duels, details)
    valid = policy.supported_pairs(score, duels)
    print(
        "duels", len(duels), "competition", weight @ debit, "oracle", weight @ oracle, process(), flush=True
    )
    d = ancestry.measure(panel, rows, issued, duels)
    idx = duels[:, 0]
    selected = np.ones(len(duels), bool)
    p = truth[duels[:, 1]]
    q = truth[duels[:, 2]]
    table = {}

    def step(mask):
        touched = np.isin(np.arange(len(panel)), idx[mask])
        can_gain = np.isin(np.arange(len(panel)), idx[mask & (pair_gain > 0)])
        return dict(
            duels=int(mask.sum()),
            queries=int(touched.sum()),
            scans=int(d["sizes"][idx[mask]].sum()),
            top_truth=int((p & mask).sum()),
            second_truth=int((q & mask).sum()),
            debit_on_queries=float((weight * debit)[touched].sum()),
            debit_when_recoverable=float((weight * debit)[can_gain].sum()),
            oracle=float((weight[idx] * pair_gain)[mask].sum()),
        )

    table["all"] = step(selected)
    for key, v in gates(d, duels, valid).items():
        selected &= v
        table[key] = step(selected)
    flags = {}
    for origin in ("query", "candidate"):
        flags[origin] = {}
        for role, group in d[origin].items():
            flags[origin][role] = {k: int(v.sum()) for k, v in group.items()}
            if origin == "query":
                flags[origin][role]["any"] = int(np.logical_or.reduce(list(group.values())).sum())
    audit = dict(
        atlas=policy.ATLAS,
        baseline=float(weight @ details["rr"]),
        debit=float(weight @ debit),
        optimum=float(weight @ oracle),
        n_supported_scans=int(d["valid"].sum()),
        measured=d["train"],
        overlap=flags,
        steps=table,
        eligible_by_channel={},
        bound=hashlib.sha256(np.c_[duels[selected], d["rows"][selected]].astype("<i8").tobytes()).hexdigest(),
    )
    generated = rows["generated"].to_numpy()[duels[:, 1]]
    masked = panel["masked_c3"].to_numpy()
    for name, m in {
        "member": ~masked[idx],
        "masked": masked[idx],
        "catalogue": ~generated,
        "generated": generated,
    }.items():
        audit["eligible_by_channel"][name] = step(selected & m)
    return audit, (d, selected, duels, weight, menu, score, truth, details["rr"], generated, masked)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    output = RESULT if args.score else AUDIT
    require(not output.exists(), "receipt already issued")
    with Scope() as scope:
        audit, state = project()
        if args.score:
            from scripts.discovery.ion_transfer_score import evaluate

            result = evaluate(audit, state)
        else:
            result = audit
    receipt = dict(
        report=result,
        scope=scope.report(),
        process=process(),
        allow_promotion=False,
        sources={f.name: _sha(f) for f in map(Path, [__file__, policy.__file__, ancestry.__file__])},
    )
    payload = json.dumps(receipt, indent=2, allow_nan=False)
    with output.open("x") as f:
        f.write(payload + "\n")
    print(_sha(output), result, receipt["process"], receipt["scope"])


if __name__ == "__main__":
    main()
