"""Account for individual reversals in the published V34 whole-slate pool."""

from __future__ import annotations

import json
from math import comb
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.v34 import prior_limits_decompose as credit
from scripts.v34 import prior_limits_upstream as upstream
from scripts.v34 import slate_prior
from scripts.v35 import pooled_terms_read as archive

OUTPUT = Path("data/tmp/v35_pooled_terms_20261211/report.json")
GROUPS = dict(writer=slice(2, 6), inverse=slice(6, 10), metadata=slice(10, 13), interactions=slice(13, 16))


def pivot(before, shifts):
    """Exact order-average of binary pair changes. The incumbent wins equal scores."""
    n = shifts.shape[1]
    require(
        before.shape == (len(shifts),) and 0 < n <= 13 and np.isfinite(shifts).all(),
        "invalid pair changes",
    )
    masks = np.arange(1 << n, dtype=np.int64)
    membership = (masks[:, None] >> np.arange(n)) & 1
    margins = before + membership @ shifts.T
    require((margins[0] < 0).all() and (margins[-1] > 0).all(), "not a strict pair reversal")
    # Reject ambiguous near ties from cancellation. Exact ties preserve incumbent order.
    require(not ((margins != 0) & (np.abs(margins) < 1e-11)).any(), "unstable marginal tie")
    good = (margins > 0).astype(float)
    weights = np.array([1 / (n * comb(n - 1, k)) for k in range(n)])
    sizes = membership.sum(1)
    out = np.empty_like(shifts, dtype=float)
    for j in range(n):
        prev = masks[membership[:, j] == 0]
        out[:, j] = weights[sizes[prev]] @ (good[prev + (1 << j)] - good[prev])
    np.testing.assert_allclose(out.sum(1), 1, rtol=0, atol=1e-12)
    return out


def corner_margins(search, parts, active, incumbent, challenger):
    """Recompute the entire primary search competition only for owners in the event set."""
    panel = upstream.PACKETS.index("panel")
    all_terms = []
    for mask in range(16):
        cat, gen, hybrid, ll = [parts[k] if mask & (1 << j) else 0.0 for j, k in enumerate(credit.TERMS)]
        raw = ll + parts["c1"] + (cat + gen) + hybrid
        _, offsets, scores = search.issue(active, raw=raw)
        idx = offsets - search.start[active]
        all_terms.append(scores[0, panel, challenger + idx] - scores[0, panel, incumbent + idx])
    return np.stack(all_terms)


def split_search(corners, rest):
    """Allocations cover rank, gap and fallback once. Other Direct terms stay fixed."""
    labels, matrix = credit.contrast_matrix()
    require(tuple(labels[:4]) == tuple("CGHL") and corners.shape == (16, len(rest)), "unknown search basis")
    parts = dict(zip(labels[:4], matrix[:4] @ corners, strict=True))
    parts["empty_search"] = corners[0] - rest
    np.testing.assert_allclose(sum(parts.values()) + rest, corners[-1], atol=1e-11, rtol=0)
    return parts


def explain(direct, fallback, corners, physical, normalization, old, new):
    require(direct.shape == (len(old), 16), "wrong Direct terms")
    np.testing.assert_allclose(direct.sum(1) + fallback, old, atol=1e-11, rtol=0)
    np.testing.assert_allclose(corners[-1], old, atol=1e-11, rtol=0)
    outside = {name: direct[:, region].sum(1) for name, region in GROUPS.items()}
    original = {**split_search(corners, sum(outside.values())), **outside}
    np.testing.assert_allclose(sum(original.values()), old, atol=1e-11, rtol=0)
    shifts = {k: -0.5 * x for k, x in original.items()}
    shifts.update(
        raw=physical["raw"] / 2,
        shared_correction=(physical["shared"] - physical["raw"]) / 2,
        unique_correction=(physical["conditional"] - physical["shared"]) / 2,
        formula_normalization=normalization,
    )
    np.testing.assert_allclose(old + sum(shifts.values()), new, atol=1e-11, rtol=0)
    influence = pivot(old, np.column_stack(list(shifts.values())))
    return original, shifts, dict(zip(shifts, influence.T, strict=True))


def transition(old, new):
    return "rescue" if new == 1 and old < 1 else "loss" if old == 1 and new < 1 else "neither"


def alternatives(i, old, new, outcomes, winners):
    """Follow all competitors under published alternatives, including switches to a third key."""
    result = {}
    for name, observed in outcomes.items():
        base = archive.slate_judge.MATCHED.get(name, "direct")
        if name in ("direct", *archive.slate_contract.DIRECT):
            base = name
        winner = winners[name][i]
        result[name] = dict(
            winner="old" if winner == old else "new" if winner == new else "third",
            rr=float(observed[i]),
            transition=transition(outcomes[base][i], observed[i]),
        )
    return result


def events(c, prior, gates, cells, masks, model, combined, outcomes, winners):
    before, after = outcomes["direct"], outcomes["pool"]
    active = np.flatnonzero((before == 1) != (after == 1))
    old, new = winners["direct"][active], winners["pool"][active]
    rescued = after[active] == 1
    require(
        (rescued.sum(), (~rescued).sum()) == (7, 19)
        and np.array_equal(c.truth[new], rescued)
        and np.array_equal(c.truth[old], ~rescued)
        and gates["strict"][np.r_[old, new]].all()
        and (c.owner[old] == active).all()
        and (c.owner[new] == active).all(),
        "changed top-one events or ambiguous winner",
    )

    def gap(x):
        return x[new] - x[old]

    search, _, parts = upstream.raw_inputs(prior)
    corners = corner_margins(search, parts, active, old, new)
    np.testing.assert_allclose(corners[8], gap(prior["direct_clear"]), atol=1e-11, rtol=0)
    terms = gap(prior["terms"])
    raw = dict(zip(slate_prior.DIRECT, terms.T, strict=True), fallback=gap(prior["fallback"]))
    physical = {name: gap(values) for name, values in model.items()}
    scores = gap(c.score)
    pooled = gap(combined["pool"])
    constant = combined["pool"] - 0.5 * (c.score + model["conditional"])
    norm = gap(constant)
    same = prior["formula_id"][old] == prior["formula_id"][new]
    np.testing.assert_allclose(norm[same], 0, rtol=0, atol=1e-11)
    norm[same] = 0
    original, shift, influence = explain(terms, raw["fallback"], corners, physical, norm, scores, pooled)
    clean = archive.clean_masks(c, masks, gates)
    complete = {name: np.logical_and.reduceat(mask, c.start) for name, mask in clean.items()}

    def identity(slot):
        return dict(
            origin="generated" if c.generated[slot] else "catalogue",
            proposer=slate_prior.SOURCES[prior["channel"][slot]],
            eligible={name: bool(mask[slot]) for name, mask in clean.items()},
        )

    records = []
    for j, i in enumerate(active):

        def extract(values, index=j):
            return {name: float(vec[index]) for name, vec in values.items()}

        records.append(
            dict(
                kind="rescue" if rescued[j] else "loss",
                old=identity(old[j]),
                new=identity(new[j]),
                assignment="masked" if c.cells["c3"][i] else "member",
                same_formula=bool(same[j]),
                complete={name: bool(mask[i]) for name, mask in complete.items()},
                acquisition=bool(cells["old_any"][i]),
                timstof=bool(cells["instrument/timstof"][i]),
                library=next(
                    k.split("/")[1] for k, v in c.cells.items() if k.startswith("library/") and v[i]
                ),
                direct=float(scores[j]),
                pool=float(pooled[j]),
                terms=extract(raw),
                grouped_direct=extract(original),
                physical=extract(physical),
                changes=extract(shift),
                pivotal=extract(influence),
                observed=alternatives(i, old[j], new[j], outcomes, winners),
            )
        )
    records.sort(key=lambda r: (r["kind"], r["direct"] - r["pool"]))
    digest = slate_prior.sha(np.column_stack([active, old, new]).astype("<i8").tobytes())
    return dict(
        coverage=archive.coverage(c, prior["channel"], clean),
        ordered_pairs_sha256=digest,
        families=len(np.unique(c.family[active])),
        events=records,
    )


def run():
    require(not OUTPUT.exists(), "attribution already exists")
    with Scope() as scope:
        *data, parents, checks = archive.read()
        result = events(*data)
    result.update(
        usage=process(),
        resources=scope.report(),
        domains=archive.DOMAINS,
        **parents,
        checks=checks,
        orientation="Pool winner minus Direct winner. Logit changes are before slot reassignment.",
        code={
            str(path): slate_prior.sha(path.read_bytes())
            for path in [
                Path("scripts/v35/pooled_terms.py"),
                Path("scripts/v35/pooled_terms_read.py"),
                Path("scripts/v34/prior_limits_decompose.py"),
                Path("scripts/v34/prior_limits_upstream.py"),
                Path("scripts/v34/slate_judge.py"),
                Path("scripts/v34/slate_judge_tapes.py"),
                Path("scripts/v34/slate_judge_reference.py"),
                Path("scripts/v34/slate_contract.py"),
            ]
        },
    )
    raw = json.dumps(result, indent=2, allow_nan=False).encode() + b"\n"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("xb") as f:
        f.write(raw)
    print(OUTPUT, len(raw), slate_prior.sha(raw), result["usage"], checks)


if __name__ == "__main__":
    run()
