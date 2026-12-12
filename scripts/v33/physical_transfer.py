"""Verify signed deployment outputs before the unchanged Direct physics judge."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import paired, require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import physical_correction as pc
from scripts.v33 import physical_correction_fit as fit
from scripts.v33 import physical_correction_judge as local

PHYSICS = Path("data/tmp/v34_physics_transfer_20261211")
VOTES = Path("data/tmp/v34_transfer_20261211")
ISSUE = Path("data/tmp/v34_issue_physical_20261211")
PHYSICAL_SHA = "8e8652b29982bac24e0511f31ff5a4c8c1a9753d97771979dc1d526901708672"
VOTES_SHA = "0165946e1283a3770082a9624e8d8c6cd6e5d8d7f836ed72787242e05850a6ff"
CLOSURE_SHA = "bca481eda0acbd4529cde20f48d0c1b62f16841e661265649d8fe3a1bc254a39"
ISSUE_SHA = "b35f36adcdb1962c768e3950420b917f24d5271dadffca4391751ed4beaee8b7"
MATCH_SHA = "c7f16221d38e0befe33e4f696548715d2170c7ef0a847b2bc6df3ab3cdf38b55"
ARMS = {"raw": "raw", "conditional": "conditional", "shared": "drop_unique"}


def load(root, manifest, name):
    return np.load(checked(root / name, manifest["files"][name]), mmap_mode="r", allow_pickle=False)


def compare(issued, reference, sign):
    """Require exact decisions including ties even if the value discrepancy is tiny."""
    require(set(issued) == set(ARMS) and sign in (-1, 1), "unknown arms or orientation")
    errors = {}
    for key, arm in ARMS.items():
        votes = issued[key]
        y = sign * reference[arm]
        require(
            votes.shape == y.shape
            and votes.ndim == 1
            and votes.dtype.kind == "f"
            and np.isfinite(votes).all()
            and np.isfinite(y).all(),
            f"bad shape or values: {key}",
        )
        require(np.array_equal(np.sign(y), np.sign(votes)), f"sign or tie mismatch: {key}")
        error = float(abs(votes - y).max())
        require(error <= (0.0 if key == "raw" else 1e-8), f"margin mismatch: {key}")
        errors[key] = error
    return errors


def verify_receipt(info, digest):
    require(
        info["schema"] == "casmi.v34.issue-physical.v1"
        and info["predictions"] == digest
        and info["transfer"] == VOTES_SHA
        and info["physics"] == PHYSICAL_SHA
        and info["model"] == local.MODEL_SHA
        and info["convention"] == "column0-minus-column1"
        and info["arms"] == list(ARMS)
        and info["signs_changed"] == 0
        and info["allow_promotion"] is False,
        "unbound issuer",
    )
    checked(Path(__file__).with_name("issue_physical.py"), info["code"])
    checked(Path(__file__).with_name("issue_physical_verify.py"), info["issuer"])
    checked(ISSUE / "conditional.json", info["package"])


def verify(digest, receipt_digest):
    # Do not open a label file or import the external judge until the issued
    # margin tape passes the physics, order, sign and deployment checks.
    require(receipt_digest == ISSUE_SHA, "wrong frozen issuance")
    info = json.loads(checked(ISSUE / "receipt.json", receipt_digest).read_bytes())
    verify_receipt(info, digest)
    model = json.loads(checked(fit.MODEL, local.MODEL_SHA).read_bytes())
    require(model["bindings"] == fit.bindings(), "changed fit source or roster")
    physics = json.loads(checked(PHYSICS / "receipt.json", PHYSICAL_SHA).read_bytes())
    votes = json.loads(checked(VOTES / "receipt.json", VOTES_SHA).read_bytes())
    require(
        physics["training"] == fit.RECEIPT
        and physics["transfer"] == VOTES_SHA
        and physics["candidate_order"] == "Ordered candidate columns of transfer rows.npy"
        and tuple(physics["obs_channels"]) == pc.OBS
        and tuple(physics["global_channels"]) == pc.GLOBAL,
        "incompatible physical projection",
    )
    obs = load(PHYSICS, physics, "obs.npy")
    g = load(PHYSICS, physics, "global.npy")
    off = load(VOTES, votes, "off.npy")
    duel = load(VOTES, votes, "duel_off.npy")
    rows = load(VOTES, votes, "rows.npy")
    require(
        obs.shape == (355434, 2, 16)
        and g.shape == (9212, 2, 4)
        and off.shape == (9213,)
        and rows.shape == (9212, 2)
        and duel.shape == (3500,)
        and duel[0] == 0
        and duel[-1] == 9212
        and (np.diff(duel) > 0).all()
        and np.array_equal(rows, np.repeat(rows[duel[:-1]], np.diff(duel), axis=0)),
        "changed vote or graph order",
    )
    empty = np.diff(off) == 0
    require(int(empty.sum()) == 99, "unexpected empty response count")
    with np.load(checked(ISSUE / "signed.npz", digest), allow_pickle=False) as issued:
        require(len(issued.files) == len(set(issued.files)), "repeated arm")
        tape = dict(issued)
    proof = {"global_nonzero": {k: int((v[empty] != 0).sum()) for k, v in tape.items()}}
    for name, sign in (("original", 1), ("swapped", -1)):
        names, x, _, _ = fit.extract(obs[:, ::sign], g[:, ::sign], off, np.arange(len(g)), block=1701)
        proof[name] = compare(tape, local.scores_and_removals(model, names, x), sign)
    return proof, tape, off, duel, votes


def transitions(truth, pairs, baseline, new):
    """A tied margin keeps Direct order. A negative margin exchanges endpoints."""
    _, a, b = pairs.T
    first, second = truth[a], truth[b]
    require(not (first & second).any(), "two truths in a duel")
    flip, before = new < 0, baseline < 0
    return {
        name: dict(
            added=int((flip & ~before & cell).sum()),
            removed=int((~flip & before & cell).sum()),
        )
        for name, cell in (("defend", first), ("recover", second), ("neither", ~(first | second)))
    }


def matched_replay(fixed, signed, masks, result):
    checked(Path(__file__).with_name("response_transfer_auc.py"), MATCH_SHA)
    from scripts.v33 import response_transfer_auc as auc

    # The shared AUC helper names its two contrasting arms full and forward.
    aliases = dict(full="conditional", forward="raw", shared="shared")
    margins = {key: signed[arm] for key, arm in aliases.items()}
    labels, groups = np.unique(fixed["family"], return_inverse=True)
    draws = (
        np.random.default_rng(20261211)
        .multinomial(len(labels), np.full(len(labels), 1 / len(labels)), size=4096)
        .astype(float)
    )
    for scope in ("strict", "unseen_formula"):
        for policy in ("cross", "within"):
            selected = masks[scope] & fixed[policy]
            summary = result[scope]["summary"][policy]
            previous = {key: summary[arm] for key, arm in aliases.items()}
            matched = auc.measure(fixed, margins, selected, previous, groups, draws)
            changes = {
                arm: transitions(
                    fixed["truth"], fixed["pairs"][selected], signed[arm][selected], margins["full"][selected]
                )
                for arm in ("raw", "shared")
            }
            print(
                scope,
                policy,
                json.dumps(dict(aliases=aliases, comparisons=matched, changes=changes)),
                flush=True,
            )


def grade(digest, receipt_digest, out, replay_digest):
    proof, tape, off, duel, votes = verify(digest, receipt_digest)
    print("verified", proof, flush=True)
    archive = json.loads(checked(out, replay_digest).read_bytes()) if replay_digest else None
    if replay_digest:
        require(
            archive and archive["signed"] == digest and archive["issue"] == receipt_digest,
            "wrong saved grade",
        )
    from scripts.v33 import response_transfer as judge

    require(judge.RECEIPT == VOTES_SHA and judge.CLOSURE == CLOSURE_SHA, "wrong chemistry exclusion closure")
    # All three margins score the full acquisition when fragment selection is empty.
    judge.run(
        ISSUE / "signed.npz",
        digest,
        physics=True,
        global_scans=tuple(ARMS),
        verify=archive["judge"] if archive else None,
    )
    output = VOTES / ("score_" + digest + "_physics.json")
    result = json.loads(output.read_bytes())
    require(
        result["tape"] == digest
        and result["transfer"] == VOTES_SHA
        and result["forward"] == CLOSURE_SHA
        and result["global_scans"] == sorted(ARMS)
        and result["primary"] == "strict/cross"
        and not result["allow_promotion"],
        "invalid external grading contract",
    )
    # Add paired conditional-vs-raw uncertainty on exactly the same selected
    # challenges, validating all three raw-vs-Direct changes against the judge.
    with np.load(checked(VOTES / "judge.npz", votes["judge"]), allow_pickle=False) as labels:
        fixed = dict(labels)
    signed = {k: judge.aggregate(v, off, duel, fixed["sign"], global_scan=True) for k, v in tape.items()}
    masks = judge.eligibility(fixed, True)
    cells = dict(v13_C1C2=~fixed["masked"], c3=fixed["masked"], v13_C3=fixed["masked"])
    contrast = {}
    for scope in ("strict", "unseen_formula"):
        contrast[scope] = {}
        for policy in ("cross", "within"):
            take = masks[scope] & fixed[policy]
            rr = {"direct": fixed["prior_rr"]}
            for k, v in signed.items():
                rr[k], _ = judge.legacy.readout(
                    fixed["start"],
                    fixed["score"],
                    fixed["truth"],
                    rr["direct"],
                    fixed["pairs"][take],
                    v[take],
                    fixed["weight"],
                    {},
                )
            comparison = paired(
                fixed["family"],
                cells,
                rr,
                [("conditional", "raw"), ("shared", "raw"), ("conditional", "shared")]
                + [(k, "direct") for k in ARMS],
                draws=4096,
            )
            for k in ARMS:
                observed = comparison["contrasts"][k + " - direct"]["exact"]
                reference = result[scope]["paired"]["contrasts"][policy + "_" + k + " - direct"]["exact"]
                require(
                    abs(observed["delta"] - reference["delta"]) < 1e-12
                    and np.allclose(observed["ci95"], reference["ci95"], atol=1e-12, rtol=0),
                    "Direct parity drift",
                )
            contrast[scope][policy] = {
                k: v["exact"] for k, v in comparison["contrasts"].items() if "direct" not in k
            }
    readout = dict(
        verified=proof,
        model=local.MODEL_SHA,
        physical=PHYSICAL_SHA,
        issue=receipt_digest,
        signed=digest,
        judge=fit.digest(output),
        closure=CLOSURE_SHA,
        comparison=contrast,
        allow_promotion=False,
    )
    if archive:
        require(all(archive[k] == v for k, v in readout.items()), "supplemental grades differ")
        matched_replay(fixed, signed, masks, result)
    return readout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument(
        "--verify", help="Recheck the bound report and run the matched AUC diagnostic, read only"
    )
    args = parser.parse_args()
    out = fit.ROOT / ("transfer_" + args.sha256 + ".json")
    require(args.verify or not out.exists(), "already graded")
    with Scope() as scope:
        result = grade(args.sha256, args.receipt, out, args.verify)
    result.update(usage=process(), scope=scope.report())
    if args.verify:
        print("verified", out, args.verify, result["usage"], result["scope"])
        return
    with out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(out, fit.digest(out), result["usage"])


if __name__ == "__main__":
    main()
