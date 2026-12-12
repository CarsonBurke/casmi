"""Read-only checks on the signed 37818 traversal and same-composition diagnostic.

No encoder, new nominations, fitting, gate or release. Only the frozen
canonical N within-formula metric is evaluated, with two grouping conventions.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import metric, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import canonical, density_collisions, system_grade, system_reach
from scripts.v34 import slate_prior

SCORES = "ca167e72a6cd71b6d768377784df023a71e19a33be02e142debab4f47b22949a"
SUMMARY = "65767b5454664d21f0e9242ee1b06a4b123c4ebec91d83ed0401db34f85cd739"
SPELLING = "44ee1236fed54db675e4eae754cc4a018eb9b7e3309b271d47539bbf0aa07e43"
ARM = "spelling/canonical/native"


def verify_drawings(inputs, scored, changed):
    """Derive the equivalence indicators and support from the three token tables."""
    lengths = np.column_stack([n for _, n in inputs])
    live = (lengths > 0).all(axis=1)
    require(
        np.array_equal(
            np.column_stack([r["length"] for r in scored]), np.where(live[:, None], lengths - 1, 0)
        ),
        "changed token support",
    )
    original, uniform, target = (t for t, _ in inputs)
    edits = np.column_stack([(s != target).any(1) for s in (original, uniform)])
    require(np.array_equal(edits & live[:, None], changed), "changed traversal equality")
    return live


def projection():
    """Bind the exact key axis, signed 37736 counts and proposal routes before answers."""
    from scripts.v33.masked_policy import opaque

    meta = json.loads(
        system_grade.verified_bytes(canonical.ROOT / "receipt.json", SCORES),
        object_pairs_hook=system_grade.unique,
    )
    require(meta["spelling"] == SPELLING and meta["traversal"] == canonical.DFS, "wrong projection")
    scored = canonical.load(SCORES)
    changed = canonical.changed(SCORES)
    opaque_owner, tokens, n, f = density_collisions.prepared()

    def read(name, pin):
        root = Path("data/tmp") / f"discovery_{name}_spelling_20261211"
        doc = json.loads(
            system_grade.verified_bytes(root / "receipt.json", pin), object_pairs_hook=system_grade.unique
        )
        return tuple(
            np.load(checked(root / k, doc["files"][k]), allow_pickle=False)
            for k in ("tokens.npy", "length.npy")
        )

    tables = [(tokens, n), read("uniform", canonical.DFS), read("canonical", SPELLING)]
    live = verify_drawings(tables, scored, changed)
    prior = slate_prior.load(system_grade.PRIOR)
    slots = pl.read_parquet(
        checked(system_reach.DATA / "wide_rank_20261211/full_held.parquet", system_reach.UNION),
        columns=["uid", "mk", "retain"],
    ).filter("retain")
    uid, owner = np.unique(slots["uid"].to_numpy(), return_inverse=True)
    owner = owner.ravel()
    keys = slots["mk"].to_numpy().astype(str)
    require(
        system_reach.slot_digest(slots) == system_grade.SLOTS
        and live.sum() == 34452
        and np.array_equal(owner, prior["owner"])
        and np.array_equal(np.asarray([opaque(u) for u in uid]).argsort().argsort()[owner], opaque_owner)
        and np.array_equal(f.any(1), n > 0),
        "changed slot bindings",
    )
    arrays = dict(
        slot_owner=opaque_owner, tokens=tokens, length=n, formula=f, keys=keys, channel=prior["channel"]
    )
    for k, a in arrays.items():
        require(
            system_grade.sha(np.ascontiguousarray(a)) == density_collisions.PINS[k], f"projection drift {k}"
        )
    return uid, keys, prior, f, scored[2]["native"], changed[:, 0]


def census(start, truth, prior, formula, score):
    """Compare rival membership within each owner. Zero-credit owners retain their denominator."""
    n = len(start)
    m = len(score)
    valid = np.isfinite(score)
    require(
        formula.shape == (m, 16)
        and formula.dtype == np.int16
        and (formula >= 0).all()
        and truth.shape == prior.shape == score.shape == (m,)
        and truth.dtype == bool
        and np.isnan(score[~valid]).all()
        and formula[valid].any(1).all()
        and start[0] == 0
        and (np.diff(np.r_[start, m]) > 0).all()
        and (np.add.reduceat(truth.astype(int), start) <= 1).all(),
        "unsupported or ambiguous slots",
    )
    # Count changed pair memberships over the full common proposal support as
    # well as changed rivals of a supported answer. Distinct slots only.
    totals = np.zeros((n, 4), np.int64)
    rank = np.zeros((n, 2, 2), np.int64)
    answered = np.zeros(n, bool)
    for i, (a, b) in enumerate(zip(start, np.r_[start[1:], m], strict=True)):
        ids = np.flatnonzero(valid[a:b]) + a
        old = prior[ids, None] == prior[ids]
        new = (formula[ids, None] == formula[ids]).all(2)
        totals[i, 0] = (new & ~old).sum() // 2
        totals[i, 1] = (old & ~new).sum() // 2
        hits = np.flatnonzero(truth[ids])
        if not len(hits):
            continue
        answered[i] = True
        j = int(hits[0])
        totals[i, 2] = (new[j] & ~old[j]).sum()
        totals[i, 3] = (old[j] & ~new[j]).sum()
        above, tied = metric.place(score[ids], score[ids[j]])
        for k, mask in enumerate((old[j], new[j])):
            rank[i, k] = (np.count_nonzero(mask & above), np.count_nonzero(mask & tied) - 1)
    rr = metric.expected_rr(rank[:, :, 0], rank[:, :, 1]) * answered[:, None]
    return totals, rr


def compare(totals, rr, mask):
    counts = totals[mask]
    old, new = rr[mask].T
    return dict(
        owners=len(old),
        pair_owners=int(counts[:, :2].any(1).sum()),
        answer_owners=int(counts[:, 2:].any(1).sum()),
        changed_pair_counts=counts.sum(0).tolist(),
        old=float(old.mean()),
        corrected=float(new.mean()),
        delta=float((new - old).mean()),
        gains=int((new > old).sum()),
        losses=int((new < old).sum()),
    )


def provenance(truth, score, selected, generated, changed):
    """Numerator is raw = canonical over supported literal slots. Each slot enters once."""
    valid = selected & np.isfinite(score)
    out = {}
    for label, rows in (("answer", truth), ("rival", ~truth)):
        for name, origin in (("all", True), ("catalogue", ~generated), ("generated", generated)):
            use = valid & rows & origin
            out[label + "_" + name] = [int((use & ~changed).sum()), int(use.sum())]
    return out


def audit():
    from scripts.discovery import arbitrate_sensitivity, free_grade

    reference = json.loads(
        system_grade.verified_bytes(canonical.ROOT / f"grade_{SCORES}.json", SUMMARY),
        object_pairs_hook=system_grade.unique,
    )
    b = reference["bindings"]
    require(
        b["receipt"] == SCORES
        and b["contacts"] == arbitrate_sensitivity.MASK
        and b["prior"] == system_grade.PRIOR
        and b["spelling"] == SPELLING
        and reference["allow_promotion"] is False,
        "unexpected diagnostic",
    )
    uid, keys, prior, formula, score, changed = projection()
    target, _, family, cells = free_grade.ledger(uid)
    drop = arbitrate_sensitivity.exclusion(uid, family)
    require(drop.sum() == 6 and np.unique(family[drop]).size == 3, "exclusion drift")
    truth = keys == target[prior["owner"]]
    totals, rr = census(prior["start"], truth, prior["formula_id"], formula, score)
    output = {}
    for name, keep in (("full", np.ones(len(drop), bool)), ("refit", ~drop)):
        summary = reference["reports"][name]
        output[name] = {"all": compare(totals, rr, keep)}
        for label in ("v13_C1C2", "c3"):
            use = keep & cells[label]
            read = compare(totals, rr, use)
            expected = summary["summary"][label][ARM]["same"]
            require(abs(read["old"] - expected) < 1e-12, "registered composition RR mismatch")
            tag = provenance(truth, score, use[prior["owner"]], prior["generated"], changed)
            match = summary["roles"][label]["availability"]["original"]
            require(
                tag["answer_all"] == [match["unchanged_answers"], match["jointly_supported"]]
                and sum(tag[k][1] for k in ("answer_all", "rival_all")) == match["matched_slots"],
                "changed equality or role denominator",
            )
            output[name][label] = {**read, "raw_equals_canonical": tag}
    return output


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = audit()
    print(json.dumps(result, allow_nan=False, indent=1))
    print(usage.process(), scope.report())
