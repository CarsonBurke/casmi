"""Grade sealed nomination votes after the instrument correction."""

from __future__ import annotations

from pathlib import Path

from casmi.eval.replay import require
from casmi.usage import process
from scripts.v33 import response_transfer as judge
from scripts.v33.response_tree import publish
from scripts.v34 import (
    nomination,
    nomination_domains,
    nomination_model,
    nomination_transfer,
    slate_physics,
)

ISSUED = "78fd919e92b732b4d3e483eda08ea0ed9f9f357bc196f91a7ec6f38e932258a5"


def run():
    root = nomination.OUT / "transfer_domains"
    out = root / "report.json"
    require(not out.exists(), "already graded")
    meta = slate_physics.receipt(root, ISSUED)
    require(
        meta["physics"] == nomination_domains.PAIRS
        and meta["corrected"] == nomination_domains.GRID
        and meta["parent"] == nomination_transfer.ISSUED,
        "wrong revised transfer",
    )
    fixed, eligible, margins = nomination_transfer.load_transfer(root, meta)
    results = {}
    for kind, mask in eligible.items():
        for channel in ("cross", "within"):
            use = mask & fixed[channel]
            results[kind + "_" + channel] = nomination_transfer.grade(fixed, use, margins)
    result = dict(
        receipt=ISSUED,
        selection_eligible=False,
        closure=judge.CLOSURE,
        results=results,
        draws=4096,
        code=nomination_model.sha(Path(__file__)),
        policy=nomination_model.sha(nomination_transfer.__file__),
        usage=process(),
    )
    print("report", publish(out, result), result["usage"])
    for name, table in results.items():
        for arm in ("selection", "complete", "pair", "selection_even"):
            row = table["details"][arm]
            print(
                name,
                arm,
                row["duels"],
                row["correct_flips"],
                row["wrong_flips"],
                row["net"],
                row["ci95"],
                row["conditional"]["nll"],
            )


if __name__ == "__main__":
    run()
