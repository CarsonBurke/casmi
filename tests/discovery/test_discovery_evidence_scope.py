"""Entirely synthetic. Do not import an issuer or open any real report."""

import hashlib

import pytest

from scripts.discovery import evidence_scope as scope


def test_read_pins_exact_bytes(tmp_path):
    path = tmp_path / "fixture.json"
    raw = b'{"allow_promotion":false}'
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    assert scope.read_report(path, digest) == {"allow_promotion": False}
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="changed historical"):
        scope.read_report(path, digest)


@pytest.mark.parametrize(
    "raw",
    [
        b'{"allow_promotion":true}',
        b'{"allow_promotion":0}',
        b'{"a":1,"a":2}',
        b'{"x":NaN}',
        b'{"nested":[1e309]}',
    ],
)
def test_even_authenticated_receipts_must_be_unambiguous(tmp_path, raw):
    path = tmp_path / "fixture.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        scope.read_report(path, hashlib.sha256(raw).hexdigest())


@pytest.fixture
def linked():
    pins = {k: pin for k, (_, pin) in scope.REPORTS.items()}
    r = {k: {"allow_promotion": False} for k in pins}
    for k in ("policy", "fit", "graph", "scores", "release"):
        r[k].update(query="q", masks="m", order_sha256="order")
    for k in ("graph", "scores", "release"):
        r[k].update(fit=pins["fit"])
    for k in ("release", "scores"):
        r[k].update(
            graph=pins["graph"], owners=845, roles=["A"], role_weights=[1], coefficient=0.5, denominator=7
        )
    r["release"].update(scores=pins["scores"], outputs={"top25.parquet": {"sha256": "out"}})
    r["policy"].update(
        assembly=pins["release"],
        slots="s",
        prior="p",
        arms=["a"],
        assembly_file="top25",
        predictions="pred",
        primary=["mixture", "direct"],
        binding={"sha256": "out"},
    )
    r["grade"].update(
        receipt=pins["policy"],
        policy="pred",
        arms=["a"],
        primary="mixture - direct",
        companion="mixture_library - direct_library",
        assembly=dict(receipt=pins["release"], file="out", coverage={"a": {}}),
        roster=dict(slots="s", prior="p", anchors="roster", choice="choice"),
    )
    r["atlas"].update(inputs=dict(archive="roster", choice="choice"), views={"exact": {"n": 845}})
    r["forecast"].update(n_owners=845, source_sha256={"tmp/" + scope.REPORTS["table"][0]: pins["table"]})
    return r


@pytest.mark.parametrize(
    "receipt,field",
    [
        ("grade", "policy"),
        ("grade", "receipt"),
        ("fit", "masks"),
        ("policy", "assembly"),
        ("scores", "order_sha256"),
        ("scores", "graph"),
        ("graph", "fit"),
        ("release", "scores"),
        ("release", "roles"),
        ("policy", "prior"),
        ("atlas", "allow_promotion"),
        ("forecast", "n_owners"),
    ],
)
def test_reject_mixed_receipts(linked, receipt, field):
    scope.bindings(linked)
    linked[receipt][field] = "other"
    with pytest.raises(ValueError, match="mixed historical"):
        scope.bindings(linked)


def test_cross_archive_axes(linked):
    linked["atlas"]["inputs"]["archive"] = "wrong"
    with pytest.raises(ValueError):
        scope.bindings(linked)


def test_mask_assignments_and_replayed_fits_differ():
    fit = dict(historical=[0, -1, 3], queries=[2, 7, 3], eligible=[19, 20, 3], verified=4, unseen={"1": {}})
    claims = scope.mask_scope(fit, 12)
    assert (claims["new_masks"], claims["owners_on_new_masks"], claims["owners_on_reused_masks"]) == (1, 7, 5)
    with pytest.raises(ValueError):
        scope.mask_scope(fit | {"unseen": {"0": {}}}, 12)


@pytest.fixture
def transitions():
    return dict(
        n=10,
        hits=6,
        misses=4,
        baseline_misses=4,
        wins=1,
        losses=2,
        both_hit=5,
        both_miss=3,
        new_hits=1,
        lost_hits=1,
        new_from_retained=0,
        new_pruned=1,
        new_unproposed=0,
        outside_retained=3,
        outside_union=2,
        baseline=0.5,
        score=0.4,
        delta=-0.1,
        gain=0.05,
        cost=0.15,
        new_credit=0.05,
        lost_credit=0.1,
        order_credit=-0.05,
        outside_union_credit=0,
        outside_retained_credit=0.05,
    )


def test_rank_credit_is_distinct_from_support(transitions):
    result = scope.contrast(transitions, 10, 7, 8)
    assert result["control_misses"] == dict(retained=1, pruned=1, unproposed=2)
    assert (result["new_outside_retained"], result["lost_hits"]) == (1, 1)
    assert (result["rank_wins"], result["rank_losses"]) == (0, 1)


@pytest.mark.parametrize(
    "field,value",
    [
        ("new_hits", True),
        ("new_pruned", 0),
        ("order_credit", -0.03),
        ("cost", 0),
        ("wins", 0),
        ("outside_retained_credit", 0),
        ("outside_union", 3),
        ("both_miss", 2),
    ],
)
def test_accounting_rejects_contradictions(transitions, field, value):
    with pytest.raises(ValueError):
        scope.contrast(transitions | {field: value}, 10, 7, 8)


def test_graph_key_and_slot_denominators():
    coverage = dict(
        direct=dict(positions=50, outside_retained=0),
        assembly=dict(positions=17, outside_retained=14),
        mixture=dict(positions=50, outside_retained=10, owners_with_new_keys=1, changed_head=0),
    )
    r = dict(
        grade=dict(assembly=dict(coverage=coverage, nulls=32, duplicates=1, changed_rr=0)),
        release=dict(rows=50, owners=2, slots=18),
        scores=dict(candidates=40, offered=1),
        graph=dict(requests=60, reused=7, missing=53, unresolved=0),
        policy=dict(reserve=0.05),
    )
    item = dict(hits=1, new_outside_retained=0)
    out = scope.offers(r, item)
    assert out["slot_share_exceeds_mass"] and out["slot_to_mass_ratio"] == 4
    assert out["graph_novelty_vs_direct"] is None
    assert (out["scored_owner_graphs"], out["drawing_slots"], out["owner_keys"], out["shared"]) == (
        40,
        18,
        17,
        3,
    )
    assert (out["outside_hits"], out["shared_hits"]) == (0, 1)
    with pytest.raises(ValueError):
        scope.offers(r, item | {"hits": 4})


def test_dominance_can_cross_conditions_but_local_signs_cannot():
    rows = [
        dict(name="A", family="x", condition="base", public=0.4, local=0.81, cells=[0.9, 0.8, 0.7]),
        dict(name="B", family="x", condition="alt", public=0.6, local=0.62, cells=[0.7, 0.6, 0.5]),
        dict(name="C", family="x", condition="base", public=0.3, local=0.71, cells=[0.8, 0.6, 0.4]),
    ]
    result = scope.release_pairs(rows)
    assert result == scope.release_pairs(rows[::-1])
    assert (result["matched_pairs"], result["signs_agree"]) == (1, 1)
    assert result["monotone_worst_error_floor"] == pytest.approx(0.1)
    assert result["local_dominates_public_loses"] == ["A", "B"]
