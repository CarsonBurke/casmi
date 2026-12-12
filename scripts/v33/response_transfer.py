"""External judge of locked V34 single-scan margins on the original Direct ranking.

Use --tape FILE --sha256 HASH for a .npy vector or a named .npz archive.
Positive always favors column 0 of rows.npy. Pass --physics whenever any
arm consumes Forward evidence. All controls are evaluated on the same pairs.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from casmi.eval.replay import paired, require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.discovery import ion_transfer_score as legacy
from scripts.v33 import response_transfer_inputs as source
from scripts.v33.blind_split import _sha
from scripts.v33.response_transfer_closure import AUDIT
from scripts.v33.response_transfer_forward import FORWARD, RECEIPT

ROOT = source.ROOT
CLOSURE = "bca481eda0acbd4529cde20f48d0c1b62f16841e661265649d8fe3a1bc254a39"
OLD = "09389a76d576e96dfd787bf9b442c36aeb42c30766f2b04cf7c53da64a335411"
FINALS = "0f1782e0631a262374667433ce2331d80b83a2d16066646bf371b4a00780eccf"
SIGNED = "dbe1d2cbaf031357a78a0a3e23875f1c910c38cb6fcd4186625c06889386130c"


def means(x, off):
    """Arithmetic means with exact ties for empty scans, including trailing ones."""
    length = np.diff(off)
    require(off[0] == 0 and off[-1] == len(x) and (length >= 0).all(), "offset mismatch")
    sums = np.bincount(np.repeat(np.arange(len(length)), length), weights=x, minlength=len(length))
    return sums / np.maximum(1, length)


def aggregate(raw, off, duel_off, sign, *, global_scan=False):
    require(raw.ndim == 1 and raw.dtype.kind == "f" and np.isfinite(raw).all(), "bad transfer vector")
    require((np.diff(duel_off) > 0).all() and np.all(np.abs(sign) == 1), "bad vote layout")
    require(len(sign) + 1 == len(duel_off) and duel_off[-1] == len(off) - 1, "vote count mismatch")
    if len(raw) == off[-1]:
        votes = means(raw, off)
    else:
        require(len(raw) == len(off) - 1, "unexpected row count")
        votes = raw
        if not global_scan:
            require((votes[np.diff(off) == 0] == 0).all(), "nonzero margin without observations")
    return means(votes, duel_off) * sign


def eligibility(fixed, physics):
    if not physics:
        return {k: fixed[k] for k in ("strict", "skeleton")}
    forward = json.loads(checked(ROOT / "forward.json", AUDIT).read_bytes())
    closed = json.loads(checked(ROOT / "closure.json", CLOSURE).read_bytes())
    require(
        forward["source"] == RECEIPT
        and forward["forward"] == FORWARD
        and closed["audit"] == AUDIT
        and closed["projection"] == RECEIPT
        and closed["missing"] == closed["resolved"],
        "unbound physical eligibility",
    )
    index = np.arange(len(fixed["pairs"]))
    valid = np.isin(index, closed["valid"])
    return {
        "strict": fixed["strict"] & valid,
        "skeleton": fixed["skeleton"] & valid,
        "unseen_formula": fixed["strict"] & np.isin(index, closed["unseen_formula"]),
    }


def read_predictions(tape, digest):
    if tape is None:
        require(digest is None, "an input digest requires a file")
        return {}
    require(digest is not None, "supply the authenticated prediction digest")
    if digest == SIGNED:
        receipt = json.loads(checked(ROOT.parent / "v34_finals_20261211/receipt.json", FINALS).read_bytes())
        require(receipt["predictions"] == SIGNED and receipt["transfer"] == RECEIPT, "wrong transfer source")
        model = json.loads(
            checked(ROOT.parent / "v34_model_20261211/receipt.json", receipt["model"]).read_bytes()
        )
        require(model["input_sha256"] == source.TRAINING, "wrong training projection")
        for key, field in (("edit", "parent"), ("physics", "transfer")):
            extra = ROOT.parent / f"v34_{key}_transfer_20261211/receipt.json"
            require(
                json.loads(checked(extra, receipt[key]).read_bytes())[field] == RECEIPT,
                "transfer adapter drift",
            )
    blob = np.load(checked(tape, digest), allow_pickle=False)
    if isinstance(blob, np.ndarray):
        return {"model": blob}
    with blob as archive:
        keys = archive.files
        require(keys and len(keys) == len(set(keys)) and len(keys) <= 16, "bad model archive")
        for key in keys:
            require(
                re.fullmatch("[a-z][a-z0-9_]*", key) and key not in ("direct", "catalogue", "generated"),
                "unknown or reserved model name",
            )
        return {k: archive[k] for k in keys}


def judge(fixed, margins, selected):
    """Hold eligible comparisons and owner weights constant across all arms."""
    family, masked = fixed["family"], fixed["masked"]
    outcomes = {"direct": fixed["prior_rr"]}
    comparisons, report = [], {}
    for name in source.POLICIES:
        take = selected & fixed[name]
        pairs = fixed["pairs"][take]
        idx, x, y = pairs.T
        owner_mask = masked[idx]
        first, second = fixed["generated"][x], fixed["generated"][y]
        groups = dict(
            masked=owner_mask,
            member=~owner_mask,
            catalogue_first=~first,
            generated_first=first,
        )
        arms = {k: v[take] for k, v in margins.items()}
        if name in ("cross", "leaders"):
            require((first != second).all(), "same-channel comparison")
            arms.update(catalogue=np.where(first, -1, 1), generated=np.where(first, 1, -1))
        report[name] = {}
        for label, values in arms.items():
            alternate, breakdown = legacy.readout(
                fixed["start"],
                fixed["score"],
                fixed["truth"],
                fixed["prior_rr"],
                pairs,
                values,
                fixed["weight"],
                groups,
            )
            key = name + "_" + label
            outcomes[key] = alternate
            report[name][label] = breakdown
            comparisons.append((key, "direct"))
            if label in ("catalogue", "generated"):
                continue
            if label != "local_query":
                comparisons.append((key, name + "_local_query"))
            _, reverse = legacy.readout(
                fixed["start"],
                fixed["score"],
                fixed["truth"],
                fixed["prior_rr"],
                pairs,
                -values,
                fixed["weight"],
                {},
            )
            breakdown["reversed"] = reverse["all"]
    cells = dict(v13_C1C2=~masked, c3=masked, v13_C3=masked)
    results = paired(family, cells, outcomes, comparisons, draws=4096)
    for obj in (results["scores"], results["counts"], *results["contrasts"].values()):
        obj.pop("v13cond", None)
        obj.pop("v13_C3")
    return dict(summary=report, paired=results)


def run(tape=None, digest=None, physics=False, global_scans=(), verify=None):
    require(digest != SIGNED or physics, "the V34 final tape requires matching Forward exclusions")
    meta = json.loads(checked(ROOT / "receipt.json", RECEIPT).read_bytes())
    with np.load(checked(ROOT / "judge.npz", meta["judge"]), allow_pickle=False) as archive:
        fixed = dict(archive)

    def load(k):
        name = f"{k}.npy"
        return np.load(checked(ROOT / name, meta["files"][name]), allow_pickle=False)

    off, duel_off, prior = load("off"), load("duel_off"), load("prior")
    inputs = read_predictions(tape, digest)
    require(
        not global_scans
        or (
            physics
            and digest
            and digest != SIGNED
            and set(global_scans) <= inputs.keys()
            and "local_query" not in global_scans
        ),
        "global scan terms require named, signed physical inputs",
    )
    global_scans = set(global_scans) | ({"forward", "observed"} & inputs.keys() if physics else set())
    name = "controls" if tape is None else "score_" + digest
    out = ROOT / (name + ("_physics" if physics else "") + ".json")
    if verify:
        archive = json.loads(checked(out, verify).read_bytes())
        require(
            archive["tape"] == digest
            and archive["transfer"] == RECEIPT
            and archive["forward"] == (CLOSURE if physics else None),
            "different prediction source",
        )
    else:
        require(not out.exists(), "already graded")
    votes = dict(local_query=aggregate(prior, off, duel_off, fixed["sign"]))
    for key, raw in inputs.items():
        # Global Forward terms use every raw peak, including precursor-region
        # evidence when the response model's fragment selector returns nothing.
        margin = aggregate(raw, off, duel_off, fixed["sign"], global_scan=key in global_scans)
        if key == "local_query":
            require(np.allclose(margin, votes[key], atol=1e-6, rtol=0), "checkpoint control drift")
        else:
            votes[key] = margin
    gates = eligibility(fixed, physics)
    reports = {scope: judge(fixed, votes, valid) for scope, valid in gates.items()}
    if not physics:
        old = json.loads(checked(source.transfer.RESULT, OLD).read_bytes())["report"]
        observed = reports["strict"]["summary"]["within"]["local_query"]["all"]
        for key, value in old["breakdown"]["all"].items():
            np.testing.assert_allclose(observed[key], value, atol=1e-10, rtol=0, err_msg=key)
    result = dict(
        **reports,
        transfer=RECEIPT,
        tape=digest,
        global_scans=sorted(global_scans),
        source=_sha(Path(__file__)),
        forward=CLOSURE if physics else None,
        primary="strict/cross",
        allow_promotion=False,
        usage=process(),
    )
    if verify:
        require(all(archive[k] == v for k, v in reports.items()), "different grades")
        print("verified", out, verify, result["usage"])
        return
    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(out, _sha(out), result["usage"])
    for label in votes:
        cell = reports["strict"]["summary"]["cross"][label]["all"]
        read = reports["strict"]["paired"]["contrasts"][f"cross_{label} - direct"]["exact"]
        print(label, cell, read)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tape", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--physics", action="store_true")
    parser.add_argument("--verify", help="Regrade and verify a pinned report SHA without writing")
    parser.add_argument(
        "--global-scan",
        action="append",
        default=[],
        help="Named Forward term scored even with no response peaks",
    )
    args = parser.parse_args()
    run(args.tape, args.sha256, args.physics, args.global_scan, args.verify)
