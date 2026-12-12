import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.discovery import direct_issue as base
from scripts.discovery import leader_channel as reference
from scripts.discovery import leader_issue as issuer

A, B, C, D = (s * 14 for s in "ABCD")


def package(n=5):
    weights = np.tile([1.0, 0.5, -0.8, 0.6, 0.7, 0.25], (n, 1))
    weights[:, 2] -= np.arange(n) * 0.5
    direct = np.column_stack((weights, np.ones((n, 10)) * 0.03))
    table = np.tile(np.linspace(-0.1, 0.4, len(issuer.COLUMNS) + 2), (n, 1))
    table[:, 1] = np.linspace(0, 2, n)
    return issuer.pack(base.pack_weights(direct, weights), table.tolist(), (table * 1.1).tolist())


def requests():
    # A has the highest score via a generated alias and catalogue evidence
    # via a different drawing. B occurs in both search and V5.
    search = [
        issuer.SearchHit(A, 1.0, False),
        issuer.SearchHit(B, 2.0, True),
        issuer.SearchHit(A, 2.0, True),
        issuer.SearchHit(B, 1.5, True),
    ]
    writer = [C, A, C, B, B]
    inverse = {k: issuer.Retrieval(v) for k, v in ((A, 0.3), (B, 0.1), (C, 0.1))}
    direct = {
        k: issuer.Evidence(
            row.retrieval, 0.2, -4.0, 0.6, *((None, None, None) if k == C else (-0.2, -0.5, -3.0))
        )
        for k, row in inverse.items()
    }
    return search, writer, {"direct": direct, "global": inverse}


@pytest.mark.parametrize("variant", ["global", "direct"])
def test_matches_independent_policy_on_shared_provenance_and_ties(variant):
    raw = package()
    search, writer, both = requests()
    model = issuer.LeaderIssuer(raw, variant=variant, fold=1)
    scores = model.issue(search, writer, both[variant])
    assert issuer.retained_keys(search, writer) == (A, B, C)
    assert model.issue(search[::-1], [C, A, B], both[variant]) == scores
    assert model.issue(search, writer, both[variant], limit=1) == scores[:1]
    data = json.loads(raw)
    base_model = base.DirectIssuer(json.dumps(data["receiver"]).encode(), variant=variant, fold=1)
    slate = base.shortlist([(A, 2.0), (B, 2.0)], [C, A, B])
    unpriced = base_model.score(slate, both["direct"] if variant == "direct" else {})
    mask = np.array([False, True, True])
    x = reference.before(
        np.array([A, B, C]),
        mask,
        np.array([2.0, 2.0, np.nan]),
        np.array([1.5, 1.5, np.inf]),
        np.array([2.0, 3.0, 1.0]),
        np.array([0.3, 0.1, 0.1], dtype=np.float32),
    )
    expected = reference.Allocator(issuer.COLUMNS, tuple(data[variant][1])).apply(unpriced, mask, x.design())
    actual = dict(scores)
    assert actual[A] == unpriced[0]
    np.testing.assert_allclose([actual[A], actual[B], actual[C]], expected, atol=1e-14, rtol=0)


@pytest.mark.parametrize("variant", ["direct", "global"])
@pytest.mark.parametrize("generated", [False, True])
def test_single_channel_abstains_and_preserves_receiver_even_with_both_sources(variant, generated):
    raw = package()
    model = issuer.LeaderIssuer(raw, variant=variant, fold=0)
    search = [issuer.SearchHit(A, 3.0, generated), issuer.SearchHit(B, 1.0, generated)]
    assert model.issue(search, [], {}) == [(A, 3.0), (B, 1.0)]
    assert model.issue([], [B, A, B], {}) == [(B, 1.0), (A, 0.5)]
    assert model.issue([], [], {}) == []
    evidence = (
        {k: issuer.Evidence(0.2, 0.1, 1.0, 0.1, -1.0, -1.0, -2.0) for k in (A, B)}
        if variant == "direct"
        else {}
    )
    receiver = base.DirectIssuer(json.dumps(json.loads(raw)["receiver"]).encode(), variant=variant, fold=0)
    x = base.shortlist([(A, 3.0), (B, 1.0)], [B])
    expected = receiver.score(x, evidence)
    actual = dict(model.issue(search, [B], evidence))
    assert [actual[A], actual[B]] == expected.tolist()


def test_mean_combines_adjusted_fold_scores_and_preserves_top25_including_cutoff_ties():
    raw = package(8)
    search, writer, data = requests()
    scores = []
    for i in range(8):
        model = issuer.LeaderIssuer(raw, variant="direct", fold=i)
        scores.append(dict(model.issue(search, writer, data["direct"])))
    unseen = issuer.LeaderIssuer(raw, variant="direct")
    merged = dict(unseen.issue(search, writer, data["direct"]))
    for key in (A, B, C):
        assert merged[key] == pytest.approx(np.mean([s[key] for s in scores]))
    many = [issuer.SearchHit(chr(65 + i) * 14, 1.0, False) for i in range(26)]
    assert len(issuer.retained_keys(many, [])) == 26
    assert [r.key for r in unseen.issue(many[::-1], [], {})] == [x.key for x in many[:25]]


def test_mixed_search_needs_all_inverse_observations_when_writer_abstains():
    model = issuer.LeaderIssuer(package(), variant="direct", fold=0)
    search = [issuer.SearchHit(A, 3.0, False), issuer.SearchHit(B, 3.0, True)]
    with pytest.raises(ValueError, match="evidence"):
        model.issue(search, [], {})
    score = dict(model.issue(search, [], {A: issuer.Retrieval(0.3), B: issuer.Retrieval(0.4)}))
    assert score[A] == 3 and score[B] != 3


def test_reject_labels_owner_ids_metadata_duplicates_and_nonfinite_evidence():
    model = issuer.LeaderIssuer(package(), variant="global", fold=0)
    search, writer, data = requests()
    inverse = data["global"]
    for rows in (
        [{"key": A, "uid": "x", "truth": 1}],
        [(A, 1.0, False)],
        [issuer.SearchHit(A, 1.0, 1)],
        [issuer.SearchHit("owner:42", 1.0, True)],
    ):
        with pytest.raises(ValueError):
            model.issue(rows, writer, inverse)
    with pytest.raises(TypeError):
        model.issue(search, writer, inverse, owner_id=3)
    for bad in (
        {},
        inverse | {"label": True},
        inverse | {D: issuer.Retrieval(0.0)},
        inverse | {C: {"retrieval": 0.1, "owner": 0}},
        inverse | {A: issuer.Retrieval(float("nan"))},
        inverse | {A: issuer.Retrieval(True)},
    ):
        with pytest.raises(ValueError):
            model.issue(search, writer, bad)
    direct = issuer.LeaderIssuer(package(), variant="direct")
    with pytest.raises(ValueError):
        direct.issue(search, writer, inverse)
    with pytest.raises(ValueError):
        direct.issue(search, writer, data["direct"] | {C: issuer.Evidence(0.2, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0)})


def test_packet_rejects_unknown_fields_tampering_and_shape_mismatch():
    data = json.loads(package())
    for field in ["owner", "is_true", "fold", "weights"]:
        bad = json.dumps(data | {field: 1}).encode()
        with pytest.raises(ValueError):
            issuer.LeaderIssuer(bad, variant="global")
    receiver = json.dumps(data["receiver"]).encode()
    data["global"][1][0] += 1.0
    with pytest.raises(ValueError, match="changed"):
        issuer.LeaderIssuer(json.dumps(data).encode(), variant="global")
    for rows in (data["global"][:4], data["global"] + [data["global"][0]] * 3, [[1.0] for _ in range(5)]):
        with pytest.raises(ValueError):
            issuer.LeaderIssuer(issuer.pack(receiver, rows, rows), variant="global")
    with pytest.raises(ValueError):
        issuer.LeaderIssuer(package(), variant="global", fold=True)
    with pytest.raises(ValueError, match="duplicate"):
        issuer.LeaderIssuer(b'{"schema":"a","schema":"b"}', variant="direct")


def test_two_files_import_in_isolation_without_the_training_stack():
    root = Path(issuer.__file__).resolve().parent
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys\nsys.path.insert(0,sys.argv[1])\nimport leader_issue\n"
            "assert not {'polars','torch','scipy','casmi'}.intersection(sys.modules)",
            str(root),
        ],
        check=True,
    )


def test_one_shot_iterators_create_reusable_shortlist_with_alias_precedence():
    search, writer, data = requests()
    menu = issuer.Menu(iter(search), iter(writer))
    assert menu.slate.keys == (A, B, C)
    assert menu.generated.tolist() == [False, True, True]
    assert not menu.generated.flags.writeable
    assert menu.mixed and menu.both_sources
    # Reuse the full physical projection even when only retrieval is needed.
    for variant in ("global", "direct"):
        model = issuer.LeaderIssuer(package(), variant=variant)
        expected = model.issue(search, writer, data[variant])
        assert model.rank(menu, data["direct"]) == expected
        assert model.rank(menu, data["direct"], limit=1) == expected[:1]
        np.testing.assert_array_equal(
            model.score(menu, data["direct"]), [dict(expected)[k] for k in menu.slate.keys]
        )


def test_shared_direct_projection_handles_deep_shared_keys_and_duplicate_hits():
    rng = np.random.default_rng(45)
    keys = [chr(65 + i // 26) + chr(65 + i % 26) + "A" * 12 for i in range(45)]
    search = [issuer.SearchHit(k, -float(i), i % 2 == 0) for i, k in enumerate(keys)]
    search.extend([issuer.SearchHit(keys[0], -1.0, False), issuer.SearchHit(keys[28], -25.0, True)])
    writer = [keys[0], keys[44], C, C]
    menu = issuer.Menu(search, writer)
    rows = menu.slate
    assert {keys[25], keys[28], keys[44], C} <= set(rows.keys)
    assert not menu.generated[0]
    assert rows.search_rank[rows.keys.index(keys[44])] == 45
    projection = base.InverseProjection(
        rng.normal(size=(2048, 256)).astype(np.float32), rng.normal(size=256).astype(np.float32), 2.5, 0.04
    )
    projected = projection.evidence(
        rows,
        {k: rng.integers(0, 256, size=256, dtype=np.uint8) for k in rows.keys},
        {k: (-0.2, -0.5, -3.0) for k in rows.keys if k != C},
        z_spec=rng.normal(size=256).astype(np.float32),
        z_rank=rng.normal(size=2048).astype(np.float32),
    )
    slim = {k: issuer.Retrieval(row.retrieval) for k, row in projected.items()}
    packet = package()
    models = json.loads(packet)
    for variant in ("global", "direct"):
        receiver = base.DirectIssuer(json.dumps(models["receiver"]).encode(), variant=variant, fold=3)
        original = receiver.score(rows, projected)
        price = issuer.LeaderIssuer(packet, variant=variant, fold=3)
        actual = price.score(menu, projected)
        np.testing.assert_array_equal(actual[~menu.generated], original[~menu.generated])
        changed = (actual - original)[menu.generated]
        np.testing.assert_allclose(changed, changed[0], atol=1e-14)
        assert price.rank(menu, projected) == price.issue(
            search, writer, slim if variant == "global" else projected
        )


@pytest.mark.parametrize("fold", [None, 3])
def test_parse_and_validate_observations_once_per_priced_call(monkeypatch, fold):
    from unittest.mock import Mock

    search, writer, data = requests()
    menu = issuer.Menu(search, writer)
    projection = Mock(wraps=base._features)
    validation = Mock(wraps=base._observations)
    read = Mock(wraps=issuer.DirectIssuer)
    monkeypatch.setattr(base, "_features", projection)
    monkeypatch.setattr(base, "_observations", validation)
    monkeypatch.setattr(issuer, "DirectIssuer", read)
    model = issuer.LeaderIssuer(package(8), variant="direct", fold=fold)
    assert len(model.rank(menu, data["direct"])) == 3
    assert read.call_count == projection.call_count == validation.call_count == 1


def test_wrong_or_partial_full_evidence_fails_even_when_only_retrieval_is_used():
    search, writer, data = requests()
    menu = issuer.Menu(search, writer)
    model = issuer.LeaderIssuer(package(), variant="global")
    for bad in (
        data["direct"] | {"uid": 1},
        data["direct"] | {A: data["global"][A]},
        data["global"] | {C: data["direct"][C]},
        data["direct"] | {B: data["direct"][B]._replace(ppm=None)},
        data["direct"] | {C: data["direct"][C]._replace(isotope=0.3)},
        data["direct"] | {A: data["direct"][A]._replace(agreement=float("nan"))},
    ):
        with pytest.raises(ValueError):
            model.rank(menu, bad)
    with pytest.raises(ValueError):
        model.rank(menu.slate, data["direct"])


def test_shared_projections_with_absent_sources_and_single_channel_abstention():
    search, writer, data = requests()
    packet = package()
    for variant in ("global", "direct"):
        model = issuer.LeaderIssuer(packet, variant=variant)
        # The score still needs the mixed channel price when V5 is empty.
        menu = issuer.Menu(search, [])
        full = {k: data["direct"][k] for k in menu.slate.keys}
        slim = {k: data["global"][k] for k in menu.slate.keys}
        assert model.rank(menu, full) == model.rank(menu, slim)
        assert model.rank(issuer.Menu([], [C]), {C: data["direct"][C]}) == [(C, 1.0)]
        assert model.rank(issuer.Menu([], []), {}) == []
        generated_only = issuer.Menu([x._replace(generated=True) for x in search], writer)
        receiver = json.dumps(json.loads(packet)["receiver"]).encode()
        expected = np.zeros(len(generated_only.slate.keys))
        for fold in range(5):
            unpriced = base.DirectIssuer(receiver, variant=variant, fold=fold)
            expected += unpriced.score(generated_only.slate, data["direct"])
        np.testing.assert_array_equal(model.score(generated_only, data["direct"]), expected / 5)
