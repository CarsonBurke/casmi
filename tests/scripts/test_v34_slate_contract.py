import hashlib
import json

import numpy as np
import pytest

from scripts.v34 import slate_contract as checks
from scripts.v34 import slate_contract_audit as audit
from scripts.v34 import slate_contract_exposure as exposure
from scripts.v34.slate_response import combine


def inputs():
    # A linked singleton, an unsupported slot, two origins and formula IDs reused across owners.
    base = np.array([-5.0, 13.0, 0.8, 6.0, 4.0, -3.0, 2.0, 3.0])
    prior = {
        "owner": np.array([0, 0, 0, 0, 0, 1, 1, 1]),
        "formula_id": np.array([0, 0, 0, 1, 1, 0, 0, 0]),
        "generated": np.array([0, 1, 1, 0, 1, 0, 1, 1], bool),
        "direct": base,
        "direct_clear": base / 3,
        "direct_library": base * 2,
    }
    p = np.array([8.0, -5.0, 26.0, -8.0, np.nan, 6.0, 5.0, -1.0])
    physical = dict(raw=-p, conditional=p, shared=p / 2)
    valid = np.isfinite(p)
    return dict(prior, slot_off=np.r_[0, valid.cumsum()]), physical, valid


def test_reference_matches_and_missing_rows_cannot_move_normalization():
    prior, physical, valid = inputs()
    answer = combine(prior, physical, valid)
    checks.check_combined(prior, prior, physical, answer)
    for x in ("direct", "direct_clear", "direct_library"):
        prior[x][~valid] = 1e100
    prior["formula_id"][~valid] = 0
    prior["answer"] = ~valid
    physical["owner_mask"] = ~valid
    for k, x in combine(prior, physical, valid).items():
        np.testing.assert_array_equal(x, answer[k])
    for k in checks.MODEL:
        physical[k][~valid] = 1e100
    with pytest.raises(ValueError, match="coverage"):
        combine(prior, physical, valid)
    # The reference independently selects supported slots before reading logits.
    checks.check_combined(prior, prior, physical, answer)
    for k in checks.MODEL:
        physical[k][:] = np.nan
    prior["slot_off"][:] = 0
    empty = combine(prior, physical, np.zeros_like(valid))
    checks.check_combined(prior, prior, physical, empty)


@pytest.mark.parametrize(
    ("field", "affected"),
    [
        ("direct_clear", {"clear_pool", "direct_clear"}),
        ("direct_library", {"library_pool", "direct_library"}),
        ("generated", {"by_origin"}),
        ("shared", {"residual"}),
        ("raw", set()),
        ("conditional", set(checks.MIXES)),
    ],
)
def test_source_isolation(field, affected):
    prior, physical, valid = inputs()
    before = combine(prior, physical, valid)
    arr = (prior if field in prior else physical)[field]
    if field == "generated":
        arr[1] = False
    else:
        arr[1] += 2.3
    after = combine(prior, physical, valid)
    checks.check_combined(prior, prior, physical, after)
    changed = {k for k, x in after.items() if not np.array_equal(x, before[k], equal_nan=True)}
    assert changed == affected
    for k in after:
        np.testing.assert_array_equal(after[k][3:], before[k][3:])


def test_candidate_permutation_and_gauge_at_large_magnitude():
    prior, physical, valid = inputs()
    original = combine(prior, physical, valid)
    order = np.array([4, 2, 5, 0, 1, 6, 7, 3])
    p = {k: v[order] for k, v in prior.items() if k != "slot_off"}
    p["slot_off"] = np.r_[0, valid[order].cumsum()]
    v = {k: (a + 1000 * prior["owner"] - 525 * prior["formula_id"])[order] for k, a in physical.items()}
    scores = combine(p, v, valid[order])
    checks.check_combined(p, p, v, scores)
    for k, x in scores.items():
        np.testing.assert_allclose(x, original[k][order], atol=1e-11, rtol=0, equal_nan=True)


@pytest.mark.parametrize(
    "mistake", ["support", "sign", "permutation", "menu", "precision", "direct", "singleton"]
)
def test_incorrect_combination_rejected(mistake):
    prior, physical, valid = inputs()
    bad = combine(prior, physical, valid)
    if mistake == "support":
        bad["clear_pool"][4] = 0
    elif mistake == "sign":
        bad["conditional_only"] *= -1
    elif mistake == "permutation":
        bad["residual"][[0, 2]] = bad["residual"][[2, 0]]
    elif mistake == "menu":
        del bad["pool"]
    elif mistake == "precision":
        bad["pool"] = bad["pool"].astype(np.float32)
    elif mistake == "direct":
        bad["direct_library"][0] += 1e-13
    else:
        bad["pool"][3] += 1e-13
    with pytest.raises(ValueError):
        checks.check_combined(prior, prior, physical, bad)


def grid():
    # Three graph rows in two scans, one duplicate slot, both present global-only.
    return dict(
        owner=np.zeros(4, int),
        start=np.array([0]),
        formula_id=np.zeros(4, int),
        generated=np.zeros(4, bool),
        scan_owner=np.array([0, 0]),
        mol_rows=np.array([1, 2, 3, 1]),
        scan_ids=np.repeat([0, 1], 3),
        rows=np.tile([1, 2, 3], 2),
        slot_off=np.arange(0, 10, 2),
        slot_instance=np.array([0, 3, 1, 4, 2, 5, 0, 3]),
        off=np.zeros(7, int),
    )


@pytest.mark.parametrize(
    "axis,index,value",
    [
        ("slot_instance", 1, 0),
        ("slot_instance", 1, 4),
        ("slot_off", 2, 3),
        ("rows", 5, 2),
        ("off", 4, 1),
        ("scan_owner", 0, 1),
    ],
)
def test_missing_or_duplicated_acquisition_rejected(axis, index, value):
    data = grid()
    checks.check_geometry(data)
    data[axis][index] = value
    with pytest.raises(ValueError):
        checks.check_geometry(data)


def test_reproject_orientation_and_global_only_scan_weight():
    data = grid()
    likelihood = np.array([3.0, 2.0, -5.0, 10.0, -1.0, -9.0])
    edges = np.array([1.0, 8.0, 7.0, 11.0, 19.0, 8.0])
    scores = {k: np.array([6.5, 0.5, -7.0, 6.5]) for k in checks.MODEL}
    arrays = dict(edges=edges, forward=likelihood, basis=np.zeros((6, 100)))
    params = dict(beta=np.zeros(100), columns=["zero"] * 100)
    checks.check_physical(data, arrays, scores, likelihood, params)
    for bad in (-edges, edges[::-1], edges[:-1]):
        with pytest.raises(ValueError):
            checks.check_physical(data, dict(arrays, edges=bad), scores, likelihood, params)
    scores["shared"][0] = 3
    with pytest.raises(ValueError, match="shared"):
        checks.check_physical(data, arrays, scores, likelihood, params)


def test_deleting_masked_rivals_can_reverse_retained_rank():
    data = grid()
    prior = {k: np.zeros(4) for k in ("direct", *checks.DIRECT)}
    # A beats B directly, C beats A. C changes the A versus B ordering.
    edges = np.tile([1.0, -10.0, 0.0], 2)
    model = dict(conditional=np.array([-3.0, -1 / 3, 10 / 3, -3.0]), shared=np.zeros(4), raw=np.zeros(4))
    arrays = dict(forward=np.zeros(6), edges=edges)
    pool = checks.expected(data, prior, model, np.ones(4, bool))["pool"]
    allowed = np.ones(1, bool)
    retained = np.array([True, True, False, True])
    result = exposure.report(data, prior, model, arrays, pool, allowed, retained)["partial"]["comparisons"]
    assert result["raw"]["spread_owners"] == 0
    assert result["pool_normalization_only"]["pair_reversals"] == 0
    assert result["conditional"]["pair_reversals"] == 2
    assert result["pool_both"]["disjoint_top"] == 1
    retained[3] = False
    with pytest.raises(ValueError, match="alias conflict"):
        exposure.report(data, prior, model, arrays, pool, allowed, retained)


def test_changed_manifest_or_wrong_parent_not_a_signed_release(tmp_path):
    source = tmp_path / "receipt.json"
    meta = dict(
        schema="casmi.v34.slate-scores.v1",
        direction="higher",
        projection=audit.PROJECTION,
        slots=audit.SLOTS,
        allow_promotion=False,
        model=audit.MODEL,
    )
    source.write_text(json.dumps(meta))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="changed response"):
        audit._score_source(tmp_path, audit.COMBINED, checks.MIXES, dict(model=audit.MODEL))
    with pytest.raises(ValueError, match="producer"):
        audit._score_source(tmp_path, digest, checks.MIXES, dict(model="another"))
    source.write_text(json.dumps(dict(meta, direction="lower")))
    with pytest.raises(ValueError, match="changed response"):
        audit._score_source(tmp_path, digest, checks.MIXES, dict(model=audit.MODEL))


def test_release_isolation_and_bitwise_repair_scope():
    with pytest.raises(ValueError, match="unregistered release"):
        audit.audit(audit.Release("", audit.PHYSICS, audit.MODEL, audit.CORRECTED.combined))
    mask = np.array([False, True, False, False, True, False])
    old = np.zeros((len(mask), 4))
    new = old.copy()
    new[mask, :] = -5.0
    audit._same_except(old, new, mask, "evidence")
    for i in np.flatnonzero(~mask):
        altered = new.copy()
        altered[i, 2] = -0.0
        with pytest.raises(ValueError, match="changed clean evidence"):
            audit._same_except(old, altered, mask, "evidence")


@pytest.mark.parametrize("formula", [None, np.array([0, 0, 1, 1, 1, 0, 0])])
def test_owner_bound_agrees_with_brute_force_hypothetical_answers(formula):
    from casmi.metric import grouped_rr
    from scripts.v34.slate_contract_bound import worst_case

    base = np.array([8.0, 5.0, 5.0 + 1e-6, -1.0, -3.0, 7.0, 6.0])
    eligible = np.array([True, True, True, False, True, True, True])
    original = np.array([6.0, 5.0, 5.0, np.nan, 10.0, 9.0, 8.0])
    changed = np.array([1.0, 5.0, 4.0, np.nan, 10.0, 9.0, 8.0])

    def brute(proposed):
        # A fixed slot can alter the rank even though its own score never moves.
        answer = base.copy()
        labels = np.zeros_like(base) if formula is None else formula
        for key in set(labels):
            rows = [i for i in range(len(base)) if eligible[i] and labels[i] == key]
            dest = sorted(rows, key=lambda i: (-proposed[i], -base[i], i))
            answer[dest] = sorted(base[rows], reverse=True)
        return np.array(
            [grouped_rr(np.array([0]), truth, answer)[0] for truth in np.eye(len(base), dtype=bool)]
        )

    expected = np.max(np.abs(brute(original) - brute(changed)))
    assert worst_case(base, eligible, original, changed, formula) == pytest.approx(expected, abs=1e-13)


def test_owner_bound_covers_cutoff_and_unresolved_tie():
    from scripts.v34.slate_contract_bound import worst_case

    base = -np.arange(27, dtype=float)
    valid = np.arange(27) >= 24
    changed = base.copy()
    changed[25] = base[24] + 0.5
    assert worst_case(base, valid, base, changed) == pytest.approx(1 / 25)
    # Sorting on (proposal, incumbent) leaves the two 1.0 keys unresolved.
    base = np.array([1.0, 1.0, 0.0])
    valid = np.ones(3, bool)
    before = np.array([2.0, 2.0, 3.0])
    after = np.array([4.0, 2.0, 3.0])
    assert worst_case(base, valid, before, after) == pytest.approx(0.75 - 1 / 3)
