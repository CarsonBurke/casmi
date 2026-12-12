"""Grade the frozen acquisition-choice outputs with exact ties and paired component intervals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33.physical_correction_judge import intervals
from scripts.v34 import nomination_hold as held
from scripts.v34 import nomination_hold_grid as grid
from scripts.v34 import nomination_hold_issue as issuer

SEALED = "14ff310621269abce64ce18c4d01a998c399991289defb1091e5e0c2c0a94a2f"
AUDIT = "b67a3ab1b2f53910a8f167a628fa0fcc44099d6f88f2f5ba1e729b01ebb7ee98"
COPY = Path("data/tmp/v34_nomination_audit_20261211/census.json")
REPORT = held.ROOT / "grade.json"
METRICS = ("rr", "top1", "nll")


def measure(start, truth, partner, values):
    """Truth and its original paired alternative are flat indices, one of each per query."""
    lo = start[:-1]
    n = np.diff(start)
    require(
        start[0] == 0
        and (n >= 2).all()
        and truth.shape == partner.shape == n.shape
        and (
            (lo <= truth) & (truth < start[1:]) & (lo <= partner) & (partner < start[1:]) & (truth != partner)
        ).all(),
        "invalid choice roles",
    )
    require(values.shape == (start[-1],) and np.isfinite(values).all(), "invalid scores")
    query = np.repeat(np.arange(len(n)), n)
    relative = values - values[truth][query]
    ahead = np.add.reduceat((relative > 0).astype(np.int64), lo)
    tied = np.add.reduceat((relative == 0).astype(np.int64), lo)
    reciprocal = np.r_[0.0, np.cumsum(1.0 / np.arange(1, n.max() + 1))]
    rr = (reciprocal[ahead + tied] - reciprocal[ahead]) / tied
    maximum = np.maximum.reduceat(relative, lo)
    # Subtracting the truth can round distinct rival logits into a tie.
    winners = values == np.maximum.reduceat(values, lo)[query]
    count = np.add.reduceat(winners.astype(np.int64), lo)
    nll = maximum + np.log(np.add.reduceat(np.exp(relative - maximum[query]), lo))
    top = winners[truth] / count
    paired = winners[partner] / count
    return dict(
        rr=rr,
        top1=top,
        nll=nll,
        top_tie=(count > 1).astype(float),
        partner_wins=paired,
        other_wins=1.0 - top - paired,
    ), winners


def contrast(start, components, mask, scored):
    scores = {a: {k: v[mask] for k, v in metrics.items()} for a, (metrics, _) in scored.items()}
    reference = scores["selection"]
    delta = {}
    columns = []
    for name, base in scores.items():
        if name == "selection":
            continue
        changes = {k: reference[k] - base[k] for k in METRICS}
        changed = np.logical_or.reduceat(scored["selection"][1] != scored[name][1], start[:-1])[mask]
        delta[name] = dict(
            winner_set_changed=int(changed.sum()),
            winner_other=int((changed & (base["top1"] == 0) & (reference["top1"] == 0)).sum()),
            rescue=float(changes["top1"].clip(min=0).sum()),
            damage=float(-changes["top1"].clip(max=0).sum()),
            rr_improvement=float(changes["rr"].clip(min=0).sum()),
            rr_damage=float(-changes["rr"].clip(max=0).sum()),
        )
        columns.extend(changes[k] for k in METRICS)
    d = np.column_stack(columns)
    values = iter(np.column_stack([d.mean(0), intervals(d, components[mask])]).tolist())
    for item in delta.values():
        item.update({k: next(values) for k in METRICS})
    stats = {a: {k: float(v.mean()) for k, v in metrics.items()} for a, metrics in scores.items()}
    return dict(
        queries=int(mask.sum()),
        components=len(np.unique(components[mask])),
        slots=int(np.diff(start)[mask].sum()),
        scores=stats,
        selection_minus=delta,
    )


def load():
    receipt = json.loads(checked(issuer.RECEIPT, SEALED).read_bytes())
    require(
        receipt["issuer"] == held.digest(Path(issuer.__file__))
        and receipt["grid"] == issuer.GRID_SHA
        and not receipt["allow_promotion"]
        and tuple(receipt["arms"]) == issuer.ARMS,
        "changed sealed input contract",
    )
    p, d = grid.plan()
    q, position, start = issuer.arrangement(d["start"])
    require(
        grid.digest(q) == receipt["checks"]["queries"]
        and grid.digest(position) == receipt["checks"]["positions"],
        "permutation drift",
    )
    with np.load(checked(issuer.TAPE, receipt["tape"]), allow_pickle=False) as tape:
        require(
            set(tape.files) == {"start", *issuer.ARMS} and np.array_equal(tape["start"], start),
            "wrong signed predictions",
        )
        inverse = np.argsort(position)
        scores = {k: tape[k][inverse] for k in issuer.ARMS}
    return p, d, scores


def grade():
    require(not REPORT.exists(), "grade already issued")
    p, d, scores = load()
    owner, candidate, start = d["owner"], d["candidate"], d["start"]
    truth = np.flatnonzero(owner == candidate)
    partner = np.flatnonzero((owner ^ 1) == candidate)
    scored = {a: measure(start, truth, partner, v) for a, v in scores.items()}
    components = np.repeat(p["component"].to_numpy(), 2)
    widths = np.diff(start)
    multi = widths >= 4
    near = np.repeat(p["similarity"].to_numpy() >= 0.5, 2)
    audit = json.loads(checked(COPY, AUDIT).read_bytes())
    bad = np.unpackbits(np.frombuffer(bytes.fromhex(audit["held_bad_component_hex"]), np.uint8)).astype(bool)
    require(
        audit["cohort"] == held.PAIR_SHA
        and bad.shape == multi.shape
        and (multi & ~bad).sum() == 2978
        and set(components[bad]).isdisjoint(components[~bad]),
        "wrong acquisition closure",
    )
    groups = dict(
        multi=multi,
        clean_multi=multi & ~bad,
        near_multi=multi & near,
        binary=widths == 2,
        width4=widths == 4,
        width6_8=(widths >= 6) & (widths <= 8),
        width10_plus=widths >= 10,
        all=widths >= 2,
    )
    cells = {k: contrast(start, components, mask, scored) for k, mask in groups.items()}
    return dict(sealed=SEALED, audit=AUDIT, judge=held.digest(Path(__file__)), draws=4096, cells=cells)


if __name__ == "__main__":
    with Scope() as scope:
        report = grade()
    report.update(usage=process(), scope=scope.report())
    print(json.dumps(dict(sha=held.publish(REPORT, report), usage=report["usage"], scope=report["scope"])))
