"""Paired 48 versus 63 site historical decision. Grade only two authenticated score tapes."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import common_e
from scripts.discovery import rel_live_grade as grade
from scripts.discovery import rel_sites_wide as wide
from scripts.discovery import rel_sites_wide_issue as issue
from scripts.discovery.refit_model_data import require


def diagnostics(history, scores, misses):
    affected = np.bincount(history.owner[wide._merged(history.sites)], minlength=len(history.values)) > 0
    same = ~affected[history.owner]
    old, new = scores["joint"], scores["wide"]
    require(
        np.array_equal(old[same], new[same])
        and np.array_equal(misses["joint"][~affected], misses["wide"][~affected]),
        "unmodified menus changed after padding",
    )
    start = np.flatnonzero(np.r_[True, np.diff(history.owner) != 0])
    a, b = (grade.judge.order(start, history.keys, scores[x]) for x in ("joint", "wide"))
    require(np.array_equal(a[~affected], b[~affected]), "different unmodified output order")
    common = (a[:, :, None] == b[:, None, :]).any(-1)
    return dict(
        touched=int(affected.sum()),
        changed_first=int((a[:, 0] != b[:, 0]).sum()),
        changed_order=int((a != b).any(1).sum()),
        changed_membership=int((~common).any(1).sum()),
        displaced=int((~common).sum()),
        controls=int((~affected).sum()),
        affected_slot_mae=float(np.abs(old[~same] - new[~same]).mean()),
    )


def run(pin, inputs, release, fit):
    target = wide.ROOT / "grade.json"
    require(not target.exists(), "already graded")
    with usage.Scope() as scope:
        baseline, miss = grade.release(release, fit, wide.ORIGINAL)
        proof = json.loads(checked(issue.ROOT / "receipt.json", pin).read_bytes())
        require(proof["binding"] == issue.binding(inputs, release, fit), "different issue")
        with np.load(checked(issue.ROOT / "tape.npz", proof["tape"]), allow_pickle=False) as z:
            scores = dict(joint=baseline["joint"], wide=z["logits"])
            misses = dict(joint=miss["joint"], wide=z["miss"])
        original, _ = wide.load(inputs, release, fit)
        stats = diagnostics(original, scores, misses)
        doc = grade.evaluate(original, scores, misses)
    doc.update(
        binding=proof["binding"],
        wide_tape=pin,
        controls=stats,
        usage=usage.process(),
        scope=scope.report(),
        consumer=common_e.sha(__file__),
        sources={
            m.__name__: common_e.sha(m.__file__)
            for m in (
                grade,
                grade.partition,
                grade.structure_blockers,
                grade.domains,
                grade.previous,
                grade.previous.origin,
                grade.judge,
            )
        },
    )
    with target.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(common_e.sha(target), doc["usage"], doc["scope"])
    print(doc["full"]["scores"]["exact"], doc["controls"])
    print({k: v["exact"] for k, v in doc["full"]["contrasts"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--issue", required=True)
    args = parser.parse_args()
    run(args.issue, args.inputs, args.release, args.fit)
