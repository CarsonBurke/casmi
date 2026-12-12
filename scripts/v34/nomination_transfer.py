"""Judge the frozen nominee tape with fixed 9:1 odds and a neutral control."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from casmi.eval.replay import paired, require
from casmi.usage import process
from casmi.v34.receipt import authenticated
from scripts.v33 import response_transfer as judge
from scripts.v33.response_confidence_grade import diagnostics
from scripts.v33.response_tree import publish
from scripts.v34 import nomination, nomination_issue, nomination_model, slate_physics

ISSUED = "387c9f2171ac51609209c7796ddc1b3a73ea4db1ddf4e5822a473e69cd5fd60f"


def grade(fixed, eligible, margins):
    pairs = fixed["pairs"][eligible]
    _, a, b = pairs.T
    first, second = fixed["truth"][a], fixed["truth"][b]
    masked = fixed["masked"]
    outcomes = {"direct": fixed["prior_rr"]}
    details = {}
    for key, v in margins.items():
        selected = v[eligible]
        for suffix, prior in (("", np.log(9.0)), ("_even", 0)):
            label = key + suffix
            values = selected + prior
            outcomes[label], rec = judge.legacy.readout(
                fixed["start"],
                fixed["score"],
                fixed["truth"],
                fixed["prior_rr"],
                pairs,
                values,
                fixed["weight"],
                {},
            )
            details[label] = dict(**rec["all"], conditional=diagnostics(values, first, second))
    contrasts = [(k, "direct") for k in details] + [("selection", k) for k in details if k != "selection"]
    stats = paired(
        fixed["family"],
        {"v13_C1C2": ~masked, "c3": masked, "v13_C3": masked},
        outcomes,
        contrasts,
        draws=4096,
    )
    for label, row in details.items():
        pair = stats["contrasts"][label + " - direct"]
        require(abs(row["net"] - pair["exact"]["delta"]) < 1e-11, "mismatched swap utility")
        row.update(ci95=pair["exact"]["ci95"], members=pair["v13_C1C2"]["delta"], masked=pair["c3"]["delta"])
    return dict(details=details, contrasts={k: v["exact"] for k, v in stats["contrasts"].items()})


def load_transfer(root, meta):
    """Read the same signed scan and judge axes for both registered physics sources."""
    require(
        meta["model"] == nomination_issue.FIT
        and meta["projection"] == judge.RECEIPT
        and meta["schema"] == nomination_issue.PAIR_TRANSFER
        and meta["reversed_exact"] is True
        and meta["allow_promotion"] is False
        and meta["direction"] == "column0_minus_column1"
        and meta["forward"] == slate_physics.FORWARD,
        "different nominee roster or score scale",
    )

    def load(path, digest):
        return np.load(io.BytesIO(authenticated(path, digest)), allow_pickle=False)

    with load(root / "scores.npz", meta["predictions"]) as tape:
        require(tape.files == meta["arms"] == list(nomination_model.ARMS), "partial tape")
        values = dict(tape)
    d = slate_physics.receipt(judge.ROOT, judge.RECEIPT)
    with load(judge.ROOT / "judge.npz", d["judge"]) as archive:
        fixed = dict(archive)
    off, duels = (load(judge.ROOT / k, d["files"][k]) for k in ("off.npy", "duel_off.npy"))
    require(
        len(off) - 1 == 9212
        and len(duels) - 1 == 3499
        and len(fixed["family"]) == 845
        and all(v.shape == (len(off) - 1,) for v in values.values()),
        "missing observations",
    )
    eligible = judge.eligibility(fixed, physics=True)
    margins = {k: judge.aggregate(v, off, duels, fixed["sign"], global_scan=True) for k, v in values.items()}
    return fixed, eligible, margins


def run():
    root = nomination.OUT / "transfer"
    out = root / "report.json"
    require(not out.exists(), "already graded")
    meta = slate_physics.receipt(root, ISSUED)
    require(meta["physics"] == slate_physics.ARCHIVE, "different nominee physics")
    nomination_model.load(nomination.OUT / "fit.json", meta["model"])
    fixed, eligible, margins = load_transfer(root, meta)
    results = {}
    for channel in ("cross", "within"):
        selected = fixed[channel] & eligible["strict"]
        require(selected.sum() == (190 if channel == "cross" else 461), "changed challenge support")
        results[channel] = grade(fixed, selected, margins)
    result = dict(
        receipt=ISSUED,
        selection_eligible=False,
        closure=judge.CLOSURE,
        results=results,
        draws=4096,
        code=nomination_model.sha(Path(__file__)),
        usage=process(),
    )
    print("report", publish(out, result), result["usage"])
    for name, table in results.items():
        print(name)
        for arm, row in table["details"].items():
            print(
                arm,
                row["correct_flips"],
                row["wrong_flips"],
                row["net"],
                row["ci95"],
                row["rank_auc"],
                row["conditional"]["nll"],
            )


if __name__ == "__main__":
    run()
