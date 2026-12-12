"""Grade signed deployment scores on the two previously exposed owner axes only."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_scalar_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import rel_completion_raw_shift_grade as labels
from scripts.discovery import writer_balanced as io
from scripts.discovery import writer_balanced_prices as issue
from scripts.discovery.refit_model_data import digest, require, sha

BASELINE = {
    "history": "4aa81ec8f1b7548a85b3e9386474ce832c04a271a436c545d0b73030b84f1876",
    "prospective": "57cdf9aac0b535fb7f45335d35797ca870535a026c086848c7143892b3222d19",
}


def identify(index, active, sk, truth, keys, resolve):
    """Screen within owner only. Unknown skeletons always require exact metric resolution."""
    owner, slot = np.nonzero(active & ((sk == 0) | (sk == truth[:, None])))
    ids, inverse = np.unique(index[owner, slot], return_inverse=True)
    exact = resolve(ids) if len(ids) else np.empty(0, "S14")
    require(len(exact) == len(ids) and exact.dtype == keys.dtype, "wrong resolved key format")
    match = np.zeros_like(active)
    match[owner, slot] = exact[inverse] == keys[owner]
    return match, dict(
        lookups=len(ids), positions=len(owner), matches=int(match.sum()), empty=int((exact == b"").sum())
    )


def target(db, x, truth, keys):
    def resolve(ids):
        return chem.metric_keys(
            [x.raw[x.off[i] : x.off[i + 1]].tobytes().decode("ascii") for i in ids], workers=grant()
        )

    old, base = identify(db.sid, db.sid >= 0, db.shared, truth, keys, rank.witnesses)
    fresh, new = identify(x.index, x.index > 0, x.sk[x.index], truth, keys, resolve)
    require((old.sum(1) <= 1).all(), "duplicate DB truth")
    return np.column_stack((old, fresh)), dict(db=base, generated=new)


def composition(known, formula):
    """Map known catalogue compositions onto the joint elemental axis for loss attribution."""
    out = np.full(len(known), -1, np.int32)
    ix = np.flatnonzero(known >= 0)
    if len(formula) and len(ix):
        table = np.ascontiguousarray(formula, np.int32).view("V64").ravel()
        require((np.argsort(table) == np.arange(len(table))).all(), "unordered formula axis")
        v = rank.catalogue._read("group_formula")[known[ix]].astype(np.int32)
        wanted = np.ascontiguousarray(v).view("V64").ravel()
        pos = np.minimum(np.searchsorted(table, wanted), len(table) - 1)
        match = table[pos] == wanted
        out[ix[match]] = pos[match]
    return out


def movements(credits, top, masks, source):
    a = issue.ARMS.index("external")
    old = credits[0]
    new = credits[a]
    delta = new[:, 0] - old[:, 0]
    detail = {}
    for cell, mask in masks.items():
        if not mask.any():
            continue
        detail[cell] = dict(
            n=int(mask.sum()),
            better=int((mask & (delta > 0)).sum()),
            worse=int((mask & (delta < 0)).sum()),
            acquired=float(delta[mask & (delta > 0)].sum()),
            displaced=float(-delta[mask & (delta < 0)].sum()),
            new_paid=int((mask & (new[:, 2] > 0) & (old[:, 2] == 0)).sum()),
            lost_paid=int((mask & (new[:, 2] == 0) & (old[:, 2] > 0)).sum()),
            firsts=[int((mask & (top[a] // 128 == j)).sum()) for j in range(3)],
            paid_by_source=[
                int((mask & (new[:, 2] > 0) & (old[:, 2] == 0) & (source == j)).sum()) for j in range(3)
            ],
            new_first_by_source=[
                int((mask & (new[:, 1] > 0) & (old[:, 1] == 0) & (source == j)).sum()) for j in range(3)
            ],
        )
    return detail


def grade(role, pin):
    db, x, prices = issue.sealed(role, pin)
    root = io.ROOT.parent / "discovery_regate_innovation_20261212" / role
    baseline = json.loads(checked(root / "report.json", BASELINE[role]).read_bytes())
    y, _ = judge.prev.openings(role, db)
    family, keys, known, _, sk = labels.receivers(role)
    require(
        sha(family) == baseline["family"]
        and sha(keys) == baseline["truth"]
        and baseline["scope_owners"] == sha(db.owners)
        and baseline["issue"] == io.CONTROL
        and np.array_equal(family, y["family"])
        and np.array_equal(known, y["known"]),
        "changed benchmark",
    )
    hits, match = target(db, x, sk, keys)
    # Never inherit strata determined by the original writer's proposals.
    keep = {
        "all",
        "v13_C1C2",
        "v13_C1",
        "v13_C2",
        "v13_C2_np",
        "c3",
        "enveda",
        "np",
        "outside",
        "np_clear",
        "e180_clear",
        "tims",
        "train_and_v13_clear",
        "unindexed",
        "unindexed_known",
        "unindexed_unknown",
        "unindexed_clear",
        "natural_enveda",
        "enveda-180",
        "no_formula",
        "multi",
        "single",
    }
    masks = {k: v for k, v in judge.prev.judge.split(y, "mask_").items() if k in keep}
    masks.update(db_retained=hits[:, :128].any(1), db_miss=~hits[:, :128].any(1))
    y = dict(
        family=family, known=composition(known, prices.formula), **{"mask_" + k: v for k, v in masks.items()}
    )
    outputs = ((k, getattr(prices, k)) for k in issue.ARMS)
    summary, arrays = judge.summarize(role, y, prices.group, hits, outputs, issue.PAIRS)
    require(
        abs(summary["points"]["db"] - baseline["prices"]["balanced.D.scalar"]) < 1e-12, "wrong 40569/70 score"
    )
    active = hits & np.isfinite(prices.external)
    source = np.where(active.any(1), active.argmax(1) // 128, -1)
    result = movements(arrays["credits"], arrays["top"], masks, source)
    print(role, summary["points"], summary["confidence"]["external - db"], result["all"], flush=True)
    return dict(
        role=role,
        pin=pin,
        control=BASELINE[role],
        reference=judge.prev.GRADE,
        program=digest(__file__),
        judge=digest(judge.__file__),
        draws=8192,
        owners=sha(db.owners),
        family=sha(family),
        truth=sha(keys),
        summary=summary,
        movements=result,
        match=match,
        payload=io.save(io.ROOT / role / "grades.npz", **arrays),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=io.ROLES)
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        io.publish(io.ROOT / args.role / "grade.json", scope, **grade(args.role, args.pin))
