"""Fixed-slate C2 transfer diagnostic for newly registered development pairs.

The new pair's change never uses public outcomes. A separate retrospective
stress uses a known v13 score and a DB-only intervention. The v13 decision
layer trained on the replay owners, including supervised nulls. Neither
diagnostic is a leaderboard interval. Inputs cannot change queries or weights.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from casmi.eval import cumulative, deltas, transfer
from casmi.eval import forecast as fc
from casmi.eval.replay import require
from casmi.usage import process


def _c2_deltas(design, c2, full, cleared, q):
    """One paired family draw for both interventions, conditional on fixed q."""
    require(
        c2.shape == full.shape == cleared.shape == design.member.shape
        and c2.dtype == bool
        and c2.any()
        and design.member[c2].all()
        and 0 <= q <= 1
        and np.all(abs(full) <= 1)
        and np.all(abs(cleared) <= 1),
        "incomplete or invalid C2 comparison",
    )
    family = design.families
    n = int(family.max() + 1)
    stats = np.zeros((n, 3))
    np.add.at(stats, family[c2], np.column_stack([full[c2], cleared[c2], np.ones(c2.sum())]))
    means = np.empty((design.draws, 2))
    rng = np.random.default_rng(cumulative.SEED)
    stream = hashlib.sha256()
    for start in range(0, design.draws, 256):
        block = means[start : start + 256]
        sample = rng.integers(n, size=(len(block), n))
        stream.update(sample.tobytes())
        sums = stats[sample].sum(axis=1)
        require((sums[:, 2] > 0).all(), "bootstrap lost every C2 owner")
        block[:] = sums[:, :2] / sums[:, 2:]
    if design.draw_sha is not None:
        require(stream.hexdigest() == design.draw_sha, "changed family resampling")
    a, b = float(full[c2].mean()), float(cleared[c2].mean())
    mix = (1 - q) * a + q * b
    lo, hi = np.quantile(0.25 * (means @ np.array([1 - q, q])), [0.025, 0.975])
    return dict(
        n_c2=int(c2.sum()),
        n_c2_families=int(np.unique(family[c2]).size),
        full=a,
        cleared=b,
        q_at_tie=deltas._q_at_tie(a, b),
        direction_survives_both_endpoints=bool(a * b > 0),
        q=q,
        quarter_movement=0.25 * mix,
        quarter_movement_range_over_q=[0.25 * min(a, b), 0.25 * max(a, b)],
        paired_family_sensitivity95=[float(lo), float(hi)],
        uncertainty="Conditional on fixed q, this pair and this C2 roster. No search or public-transfer adjustment.",
    )


def _registered(data, exact, masks, rr, keep, bindings):
    design, _, _ = cumulative.load_design(data / cumulative.ROOT / cumulative.PREFIX)
    require(
        design.roster == cumulative.digest(cumulative.encode(exact["uid"].to_list()))
        and np.array_equal(design.member, masks["v13_C1C2"]),
        "different registered roster",
    )
    receipt = bindings["trial"]["cumulative"]
    key = cumulative.digest(
        cumulative.encode(["panel", bindings["control"]["receipt"], bindings["trial"]["receipt"]])
    )
    require(
        receipt["comparison"] == key and receipt["allow_promotion"] is False, "invalid cumulative binding"
    )
    full_and_clear = []
    for field, suffix in (("ll_total", ""), ("cleared_ll_total", "_clear")):
        values = np.column_stack([rr[arm + suffix][keep] for arm in ("trial", "control")]).astype(float)
        require(np.all((values >= 0) & (values <= 1)), "missing or invalid RR")
        change = values[:, 0] - values[:, 1]
        member = design.member
        score = 0.85 * change[member].mean() + 0.15 * change[~member].mean()
        require(abs(score - receipt["scores"][field]["delta"]) < 1e-12, "unregistered comparison")
        full_and_clear.append(values)
    return design, full_and_clear


def _historical(data, c2, member, full, cleared, q, exposure):
    require(
        exposure
        and exposure["selection_eligible"] is False
        and exposure["decision_exposed"] == exposure["owners"] == len(member)
        and exposure["unexposed_owners_after_family_exclusion"] == 0,
        "missing or changed v13 exposure binding",
    )
    rows = json.loads(transfer.checked(data / transfer.TABLE, transfer.TABLE_HASH).read_text())[
        "system_metrics"
    ]
    ref = transfer.FAMILIES["writer"]["v13_shipped"]
    baseline = (1 - q) * rows["v13_shipped"]["v13_C2"] + q * rows["v13_pure_phys_db"]["v13_C2"]
    price = fc.SLOPE * 0.85 * c2.sum() / member.sum()
    level = ref + price * ((1 - q) * full[c2].mean(0) + q * cleared[c2].mean(0) - baseline)
    return dict(
        strict_independent_comparison=False,
        v13_exposure=exposure,
        v13_public=ref,
        price=price,
        trial=float(level[0]),
        control=float(level[1]),
        table_sha256=transfer.TABLE_HASH,
        scope=f"Production comparator only. The v13 decision layer used all {exposure['owners']} replay "
        f"owners in fitting, including {exposure['slot_nulls']} supervised nulls. "
        "No independent matched comparison survives. This diagnostic uses the v13 public result "
        "and a DB-only physical control. "
        "Only four historical releases support this intervention. No validated estimate on this architecture.",
    )


def compare(data, control, trial):
    from casmi.eval.screen import read_pair

    # The shared reader validates both source tapes and appends the grade to
    # the cumulative ledger before releasing any scores. No fallback path.
    panel, cells, rr, bindings = read_pair(data, control, trial)
    exact, masks, keep = deltas.exact_roster(panel, cells)
    design, (full, cleared) = _registered(data, exact, masks, rr, keep, bindings)
    c2 = masks["v13_C2"]
    q = 1 - float(fc.mechanisms(data, exact)[c2, 1].mean())
    require(abs(q - 0.6415155909408072) < 1e-12, "changed frozen C2 probe")
    paired = _c2_deltas(design, c2, full[:, 0] - full[:, 1], cleared[:, 0] - cleared[:, 1], q)
    return dict(
        allow_promotion=False,
        bindings=bindings,
        scope="Trial minus control on fixed development slates. The C2 contrast uses no public labels. "
        "Its design used previously visible public results. The cumulative intervals in bindings "
        "cover the original exact mixture only. C2 movement omits generated answers and serving risk.",
        prior_probe_sha256=deltas.SOURCES[fc.W1],
        development_c2=paired,
        historical_anchor_only=_historical(
            data, c2, design.member, full, cleared, q, bindings["trial"].get("v13_exposure")
        ),
        usage=process(),
    )
