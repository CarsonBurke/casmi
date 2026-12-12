"""Externally grade corrected instrument margins on frozen Direct decisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.usage import Scope, process
from scripts.v34 import domain_transfer_issue as issue
from scripts.v34.domain_transfer_issue import ARMS, OUT, VOTES, checked, digest, receipt, require

CLOSURE = "bca481eda0acbd4529cde20f48d0c1b62f16841e661265649d8fe3a1bc254a39"
REFERENCES = {
    "physical": (
        "3f4eb094154d87923ecff2b6d7e161eb4685552d1a9d20f718aa8d953134dddc",
        "a63a154f6dc13dbde9395524d57d0b6a61292605f140ee490b15702ac0b0c60a",
    ),
    "neural": (
        "dbe1d2cbaf031357a78a0a3e23875f1c910c38cb6fcd4186625c06889386130c",
        "5136a97046ba293923c41608f7f3fa72cad19d7a38e4eb3464c9c6d8f35eb5e7",
    ),
}
SIZES = {"strict": {"cross": 190, "within": 461}, "unseen_formula": {"cross": 80, "within": 219}}


def verify(stamp):
    meta = receipt(OUT, stamp)
    require(all(meta[k] == v for k, v in issue.BINDINGS.items()), "wrong signed source")
    checked(Path(issue.__file__), meta["code"])
    baseline = issue.old_votes()
    with np.load(checked(OUT / "signed.npz", meta["predictions"]), allow_pickle=False) as f:
        require(tuple(f.files) == ARMS, "unknown arm")
        fresh = dict(f)
    domain = np.load(checked(OUT / "domain.npy", meta["domain"]), allow_pickle=False)
    transfer = receipt(VOTES, issue.nn.TRANSFER)

    def array(key):
        name = key + ".npy"
        return np.load(checked(VOTES / name, transfer["files"][name]), allow_pickle=False)

    off, duel = array("off"), array("duel_off")
    source = np.array(receipt(issue.GRID, issue.GRID_SHA)["domain_id"])
    require(
        domain.dtype == np.int64 and np.array_equal(source[array("scan_ids")], domain), "changed acquisition"
    )
    for k, x in fresh.items():
        before = baseline[k]
        require(
            x.shape == before.shape == (9212,)
            and np.isfinite(x).all()
            and x.dtype == before.dtype
            and before[domain == 0].tobytes() == x[domain == 0].tobytes(),
            "corrupted unchanged votes",
        )
        require(meta["changes"][k]["signs"] == int((np.sign(before) != np.sign(x)).sum()), "changed signs")
    return baseline, fresh, domain, off, duel, transfer


def classify(domain, duel):
    """Partition duels by source instrument without using a target or a result."""
    require(
        duel[0] == 0
        and duel[-1] == len(domain)
        and np.all(np.diff(duel) > 0)
        and np.isin(domain, [0, 1, 2]).all(),
        "invalid domain or offsets",
    )
    lo, hi = (f.reduceat(domain, duel[:-1]) for f in (np.minimum, np.maximum))
    require(np.array_equal(lo == 0, hi == 0), "partially changed comparison")
    return {"timstof": hi == 0, "qtof": (lo == 1) & (hi == 1), "orbitrap": lo == 2, "mixed": lo != hi}


def changes(truth, pairs, old, fresh, movement):
    """Count decisions changed by the correction including abstentions and no-truth pairs."""
    owner, a, b = pairs.T
    first, second = truth[a], truth[b]
    require(not (first & second).any(), "multiple truths")
    before, after = old < 0, fresh < 0
    add = after & ~before
    remove = before & ~after
    helpful = (add & second) | (remove & first)
    harmful = (add & first) | (remove & second)
    gain = float(movement[owner[helpful]].sum())
    loss = float(-movement[owner[harmful]].sum())
    require(
        gain >= -1e-12 and loss >= -1e-12 and abs(gain - loss - movement.sum()) < 1e-12,
        "inconsistent RR attribution",
    )
    return dict(
        changed=int((before != after).sum()),
        saved_defense=int((first & remove).sum()),
        new_recovery=int((second & add).sum()),
        lost_recovery=int((second & remove).sum()),
        new_harm=int((first & add).sum()),
        no_truth=int(((before != after) & ~first & ~second).sum()),
        gained=gain,
        lost=loss,
        net=gain - loss,
    )


def compare(fixed, scopes, margins, domains, reference):
    from scripts.v33 import response_transfer as judge

    cells = dict(v13_C1C2=~fixed["masked"], c3=fixed["masked"], v13_C3=fixed["masked"])
    out = {}
    for scope, policies in SIZES.items():
        out[scope] = {}
        for policy, expected in policies.items():
            take = scopes[scope] & fixed[policy]
            pairs = fixed["pairs"][take]
            require(len(pairs) == expected, "different eligible cohort")
            rr = {"direct": fixed["prior_rr"]}
            groups = {k: values[take] for k, values in domains.items()}
            groups.update(masked=fixed["masked"][pairs[:, 0]], member=~fixed["masked"][pairs[:, 0]])
            summary = {}
            for key, values in margins.items():
                rr[key], summary[key] = judge.legacy.readout(
                    fixed["start"],
                    fixed["score"],
                    fixed["truth"],
                    rr["direct"],
                    pairs,
                    values[take],
                    fixed["weight"],
                    groups,
                )
            contrasts = [(k, "direct") for k in margins] + [(k, "old_" + k) for k in ARMS]
            comparison = judge.paired(fixed["family"], cells, rr, contrasts, draws=4096)
            delta = {}
            for k in ARMS:
                old = "old_" + k
                original = reference["neural" if k == "full" else "physical"][scope]
                require(
                    summary[old]["all"] == original["summary"][policy][k]["all"], "incumbent controls changed"
                )
                direct = original["paired"]["contrasts"][policy + "_" + k + " - direct"]["exact"]
                replay = comparison["contrasts"][old + " - direct"]["exact"]
                require(
                    abs(direct["delta"] - replay["delta"]) < 1e-12
                    and np.allclose(direct["ci95"], replay["ci95"], rtol=0, atol=1e-12),
                    "previous RR drift",
                )
                delta[k] = changes(
                    fixed["truth"],
                    pairs,
                    margins[old][take],
                    margins[k][take],
                    fixed["weight"] * (rr[k] - rr[old]),
                )
                require(
                    abs(delta[k]["net"] - comparison["contrasts"][k + " - " + old]["exact"]["delta"]) < 1e-12,
                    "attribution drift",
                )
            out[scope][policy] = dict(summary=summary, paired=comparison, changes=delta)
    return out


def run(stamp):
    old, new, domain, off, duel, meta = verify(stamp)
    from scripts.v33 import response_transfer as judge

    require(judge.CLOSURE == CLOSURE and judge.RECEIPT == issue.nn.TRANSFER, "unbound transfer")
    references = {}
    for kind, (tape, sha) in REFERENCES.items():
        report = json.loads(checked(VOTES / f"score_{tape}_physics.json", sha).read_bytes())
        require(
            report["tape"] == tape and report["forward"] == CLOSURE and report["transfer"] == judge.RECEIPT,
            "wrong previous control",
        )
        references[kind] = report
    domains = classify(domain, duel)
    with np.load(checked(VOTES / "judge.npz", meta["judge"]), allow_pickle=False) as f:
        fixed = dict(f)
    require(len(fixed["family"]) == 845, "different development panel")
    masks = judge.eligibility(fixed, True)
    signed = {}
    for prefix, scores in (("old_", old), ("", new)):
        for key, v in scores.items():
            signed[prefix + key] = judge.aggregate(v, off, duel, fixed["sign"], global_scan=key != "full")
    return compare(fixed, masks, signed, domains, references)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--verify")
    args = parser.parse_args()
    path = OUT / "report.json"
    require(args.verify or not path.exists(), "previously graded")
    with Scope() as scope:
        report = run(args.receipt)
    result = dict(
        report=report,
        stamp=args.receipt,
        code=digest(Path(__file__)),
        closure=CLOSURE,
        primary="strict/cross",
        allow_promotion=False,
    )
    if args.verify:
        prior = json.loads(checked(path, args.verify).read_bytes())
        require(all(prior[k] == v for k, v in result.items()), "different grade")
    else:
        with path.open("x") as f:
            json.dump(dict(**result, usage=process(), scope=scope.report()), f, indent=2, allow_nan=False)
    print(path, digest(path), process())
    read = report["strict"]["cross"]
    for key in ARMS:
        print(key, read["summary"][key]["all"], read["changes"][key])
        for control in ("direct", "old_" + key):
            print(key, control, read["paired"]["contrasts"][key + " - " + control]["exact"])


if __name__ == "__main__":
    main()
