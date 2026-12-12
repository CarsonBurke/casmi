import io

import numpy as np
import polars as pl
import pytest

from casmi.eval.replay import paired
from scripts.discovery import system_grade as grade

A, B, C = (chr(65 + i) * 14 for i in range(3))


def bundle():
    uid = np.array(["q0", "q1"])
    keys = np.full((2, 25), "", dtype="U14")
    keys[:, :2] = [[A, B], [B, C]]
    blob = io.BytesIO()
    np.savez(blob, uid=uid, **dict.fromkeys(grade.ARMS, keys))
    raw = blob.getvalue()
    doc = dict(
        schema=grade.SCHEMA,
        allow_promotion=False,
        slots=grade.SLOTS,
        arms=list(grade.ARMS),
        assembly_file="top25",
        assembly="e" * 64,
        predictions=grade.sha(raw),
    )
    return doc, raw, uid, keys


def test_digest_binding_slot_owners_and_arm_order():
    doc, tape, uid, keys = bundle()
    owners = grade.sha("\n".join(uid).encode())
    actual, arms = grade.unpack(doc, tape, 2, owners)
    np.testing.assert_array_equal(actual, uid)
    np.testing.assert_array_equal(arms["direct"], keys)
    for field, value in (
        ("allow_promotion", True),
        ("predictions", "different"),
        ("slots", "swapped"),
        ("assembly_file", "all"),
        ("arms", list(reversed(doc["arms"]))),
        ("arms", doc["arms"] + ["assembly"]),
        ("arms", ["direct", "assembly"]),
        ("arms", doc["arms"] + [grade.V13]),
    ):
        with pytest.raises(ValueError):
            grade.unpack({**doc, field: value}, tape, 2, owners)
    with pytest.raises(ValueError, match="axis"):
        grade.unpack(doc, tape, 2, "other")
    with pytest.raises(ValueError, match="receipt"):
        grade.unique([("arms", ["x"]), ("arms", ["y"])])


def test_malformed_slots_are_rejected_without_any_compaction():
    *_, keys = bundle()
    for bad in (keys[:, :24], keys.astype("S14"), keys[::-1].T):
        with pytest.raises(ValueError):
            grade.validate_rankings(bad, 2)
    for i, value in ((0, ""), (1, A), (2, "WRONG"), (2, "a" * 14), (3, C)):
        broken = keys.copy()
        broken[0, i] = value
        with pytest.raises(ValueError):
            grade.validate_rankings(broken, 2)


def test_primary_and_assembly_sources_bind_both_signed_documents():
    binding = {"bytes": 123, "sha256": "e" * 64}
    record = dict(**grade.ASSEMBLY_SOURCES, allow_promotion=False, outputs={"top25.parquet": binding})
    meta = dict(
        **grade.ASSEMBLY_SOURCES,
        primary=["mixture", "direct"],
        reserve=0.05,
        prior=grade.PRIOR,
        binding=binding,
    )
    grade.check_sources(meta, record)
    for k in grade.ASSEMBLY_SOURCES:
        with pytest.raises(ValueError):
            grade.check_sources({**meta, k: "changed"}, {**record, k: "changed"})
    for delta in (dict(primary=["tail", "direct"]), dict(reserve=0.8), dict(binding={}), dict(prior="")):
        with pytest.raises(ValueError):
            grade.check_sources({**meta, **delta}, record)
    with pytest.raises(ValueError):
        grade.check_sources(meta, {**record, "allow_promotion": True})


def test_authentication_returns_the_exact_bytes_instead_of_a_path(tmp_path):
    path = tmp_path / "entry"
    path.write_bytes(b"original")
    digest = grade.sha(b"original")
    snapshot = grade.verified_bytes(path, digest)
    path.write_bytes(b"substitute")
    assert snapshot == b"original"
    with pytest.raises(ValueError, match="changed source"):
        grade.verified_bytes(path, digest)


def test_literal_order_ties_empty_owner_and_rank_25():
    ranks = grade.order(np.array([0, 3]), np.array([B, A, C, B]), np.array([3.0, 3.0, 0.0, 2.0]))
    assert ranks[0, :3].tolist() == [A, B, C] and ranks[1, 0] == B
    np.testing.assert_array_equal(grade.paid(ranks, np.array([B, C])), [0.5, 0])
    keys = np.full((2, 25), "", dtype="U14")
    keys[0, :] = [chr(65 + i) * 14 for i in range(25)]
    grade.validate_rankings(keys, 2)
    np.testing.assert_array_equal(grade.paid(keys, np.array(["Y" * 14, A])), [0.04, 0])
    with pytest.raises(ValueError):
        grade.order(np.array([0]), np.array([A, A]), np.ones(2))
    with pytest.raises(ValueError):
        grade.order(np.array([0, 2**63 - 1, -2, 1]), np.array([A, B]), np.ones(2))


def test_assembly_reorders_opaque_ids_before_certifying_each_owners_keys():
    df = pl.DataFrame(
        dict(
            molecule_id=["aa"] * 25 + ["zz"] * 25,
            rank=list(range(1, 26)) * 2,
            mk=[B, None, B, C] + [None] * 21 + [A] * 25,
        )
    )
    assembly, charged = grade.assembly_positions(["zz", "aa"], df)
    assert assembly[0, :3].tolist() == [A, "", ""] and assembly[1, :3].tolist() == [B, C, ""]
    np.testing.assert_array_equal(grade.paid(assembly, np.array([A, C])), [1, 0.5])
    np.testing.assert_array_equal(grade.paid(charged, np.array([A, C])), [1, 0.25])
    with pytest.raises(ValueError, match="rank order"):
        grade.assembly_ranking(["zz", "aa"], df.reverse())
    with pytest.raises(ValueError, match="rank order"):
        grade.assembly_ranking(["zz", "aa"], df.with_columns(pl.col("rank").cast(float)))
    with pytest.raises(ValueError, match="roster"):
        grade.assembly_ranking(["aa", "aa"], df)
    original = np.full((2, 25), "", dtype="U14")
    original[:, 0] = [A, B]
    rankings = dict(direct=original, assembly=assembly, mixture=assembly.copy())

    def witness():
        return grade.support_counts(np.array([0, 1]), np.array([A, B]), rankings, assembly)

    assert witness()["mixture"]["outside_retained"] == 1
    rankings["mixture"][0, 0] = C
    with pytest.raises(ValueError, match="unsupported key"):
        witness()
    rankings["assembly"] = original
    with pytest.raises(ValueError, match="changed assembly order"):
        witness()


def test_no_double_credit_for_gross_changes_and_joint_misses():
    score = np.array([0.5, 1.0, 0.25, 0.0, 0.5, 0.0])
    old = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 0.0])
    v13 = np.array([0.2, 0.0, 0.0, 1.0, 0.5, 0.0])
    retained = np.array([True, False, False, True, True, False])
    available = np.array([True, True, False, True, True, False])
    weight = np.array([0.2, 0.1, 0.3, 0.2, 0.1, 0.1])
    x = grade.reach(score, old, weight, retained, available, v13)
    assert (x["new_from_retained"], x["new_pruned"], x["new_unproposed"]) == (1, 1, 1)
    assert (x["new_hits"], x["lost_hits"], x["both_miss"], x["head_spoiled"]) == (3, 1, 1, 2)
    assert x["new_also_missed_by_v13"] == 2 and x["missed_by_both_and_v13"] == 1
    assert x["outside_retained_credit"] == pytest.approx(0.175)
    assert x["outside_union_credit"] == pytest.approx(0.075)
    assert x["order_credit"] == pytest.approx(-0.05)
    assert x["gain"] - x["cost"] == pytest.approx(x["delta"])
    assert x["delta"] == pytest.approx(weight @ (score - old))
    with pytest.raises(ValueError, match="nesting"):
        grade.reach(score, old, weight, ~retained, available, v13)


def test_same_group_draws_as_historical_replay_and_simultaneous_limits():
    rng = np.random.default_rng(120)
    group = np.tile(np.arange(31), 2)
    member = np.arange(len(group)) < 31
    cells = dict(v13_C1C2=member, c3=~member)
    scores = {k: rng.choice([0.0, 1.0, 0.25], size=len(group)) for k in ("direct", "a", "b")}
    scores["same"] = scores["direct"].copy()
    contrasts = [("a", "direct"), ("b", "direct"), ("same", "direct")]
    got = grade.intervals(group, dict(**cells, tiny=group == 1), scores, contrasts, draws=512)
    old = paired(group, dict(**cells, v13_C3=~member), scores, contrasts, draws=512)
    assert got["n_families"] == 31 and got["counts"]["tiny"]["families"] == 1
    assert "ci95" not in got["contrasts"]["a - direct"]["tiny"]
    for key, record in got["contrasts"].items():
        np.testing.assert_allclose(
            record["exact"]["ci95"], old["contrasts"][key]["exact"]["ci95"], atol=1e-12
        )
        assert record["exact"]["delta"] == pytest.approx(old["contrasts"][key]["exact"]["delta"])
    assert got["contrasts"]["same - direct"]["exact"]["simultaneous95"] == [0.0, 0.0]


def test_full_aggregate_pipeline_uses_all_owners_and_checks_captured_controls(monkeypatch):
    """Synthetic roster, no archives read. Exercise the exact API and JSON serialization."""
    import json

    from scripts.discovery import loss_atlas

    n = grade.N
    uid = np.array([f"q{i:03d}" for i in range(n)])
    owners = np.arange(n)
    member = owners < 607
    direct = np.full((n, grade.DEPTH), "", dtype="U14")
    direct[:, 0] = ["A" * 11 + "".join(chr(65 + i // k % 26) for k in (676, 26, 1)) for i in range(n)]
    answers = direct[:, 0].copy()
    answers[-1] = B
    truth = answers == direct[:, 0]
    trial = direct.copy()
    trial[-1, 0] = B
    issued = dict.fromkeys(grade.ARMS, direct)
    issued["assembly"] = trial
    issued["mixture"] = trial
    pop = pl.DataFrame(dict(uid=uid, truth_key=answers))
    data = dict(start=owners, owner=owners, generated=~member, direct=np.ones(n), direct_library=np.ones(n))
    monkeypatch.setattr(grade, "check_controls", lambda u, targets: (data, direct[:, 0]))
    monkeypatch.setattr(grade, "verify_assembly", lambda *args: ({}, trial))

    def census(*, capture):
        grades = {grade.V13: truth.astype(float)}
        for k in ("direct", "transfer_direct"):
            capture[k] = (owners, truth, ~member, np.ones(n))
            grades[k] = truth.astype(float)
        return (
            pop,
            dict(v13_C1C2=member, c3=~member),
            owners % 581,
            {"direct": {"support": truth}},
            grades,
            None,
            truth,
            None,
        )

    monkeypatch.setattr(loss_atlas, "load", census)
    intervals = grade.intervals
    monkeypatch.setattr(grade, "intervals", lambda *args: intervals(*args, draws=64))
    meta = dict(predictions="test", arms=list(grade.ARMS))
    result = grade.analyze(meta, uid, issued)
    json.dumps(result, allow_nan=False)
    assert result["allow_promotion"] is False
    row = result["changes"]["mixture - direct"]["exact"]
    assert row["new_unproposed"] == 1 and row["new_hits"] == 1 and row["lost_hits"] == 0
    assert row["delta"] == pytest.approx(0.15 / 238)
    assert result["changes"]["mixture - direct"]["c3"]["n"] == 238
    assert result["changes"]["mixture - direct"]["v13_C1C2"]["n"] == 607
    issued["direct_library"] = trial
    with pytest.raises(ValueError, match="reconstruction"):
        grade.analyze(meta, uid, issued)
