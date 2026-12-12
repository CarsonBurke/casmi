"""Portable v32 + V5 rendering from raw proposal lists and spectral evidence."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.discovery import choice_model
from scripts.discovery import direct_issue as direct
from scripts.discovery.choice_observations import inverse


def key(i):
    return "A" * 12 + chr(ord("A") + i // 26) + chr(ord("A") + i % 26)


@pytest.fixture
def weights():
    rng = np.random.default_rng(240)
    w = np.abs(rng.normal(size=(5, len(direct.DIRECT))))
    return w, direct.pack_weights(w, w[:, :6])


def test_shortlist_keeps_tied_exclusives_and_distant_shared_rows():
    search = [(key(i), float(-i)) for i in range(40)]
    search.append((key(0), -5.0))
    search.append((key(26), -25.0))
    writer = [key(39), key(0), key(39), key(78)]
    rows = direct.shortlist(reversed(search), writer)
    assert rows.keys == tuple(key(i) for i in [*range(27), 39, 78])
    assert rows.search_score[0] == 0 and np.isnan(rows.search_score[-1])
    np.testing.assert_array_equal(rows.writer_rank[[0, 1, -2, -1]], [2, np.inf, 1, 3])
    np.testing.assert_array_equal(rows.search_rank[-4:], [26.5, 26.5, 40, np.inf])
    np.testing.assert_allclose(rows.origin[-1], [0, 0, 1, -np.log(3), 0, 0])
    np.testing.assert_allclose(rows.origin[-2], [-np.log(40), -np.log(40), 0, 0, 1, 0])
    assert all(
        not x.flags.writeable for x in (rows.search_score, rows.search_rank, rows.origin, rows.writer_rank)
    )


def test_direct_exact_against_training_basis_and_arithmetic_logit_mean(weights):
    w, packet = weights
    search = [(key(2), 9.0), (key(1), 9.0), (key(3), -1.0)]
    rows = direct.shortlist(search, [key(2), key(5), key(4)])
    rng = np.random.default_rng(14)
    obs = rng.normal(size=(5, 4))
    phys = rng.normal(size=(5, 3))
    phys[3:] = np.nan
    ref = np.column_stack((rows.origin, choice_model.direct(obs, phys, rows.origin)))
    samples = {key(i + 1): direct.Evidence(*row, *(phys[i] if i < 3 else ())) for i, row in enumerate(obs)}
    cases = [direct.DirectIssuer(packet, fold=i).score(rows, samples) for i in range(5)]
    np.testing.assert_allclose(cases, w @ ref.T, atol=1e-14)
    model = direct.DirectIssuer(packet)
    np.testing.assert_allclose(model.score(rows, samples), np.mean(cases, axis=0), atol=1e-14)
    np.testing.assert_array_equal(
        model.score(rows, samples), model.score(rows, dict(reversed(samples.items())))
    )
    indices = np.lexsort((rows.keys, -np.mean(cases, axis=0)))
    assert model.rank(rows, samples) == [rows.keys[i] for i in indices]
    global_ = direct.DirectIssuer(packet, variant="global")
    np.testing.assert_allclose(global_.score(rows, {}), rows.origin @ w[:, :6].mean(axis=0))
    np.testing.assert_allclose(global_.score(rows, samples), global_.score(rows, {}))


def test_empty_sources_preserve_only_available_native_order(weights):
    ranker = direct.DirectIssuer(weights[1])
    assert ranker.rank(direct.shortlist([], []), {}) == []
    a = direct.shortlist([(key(3), 4), (key(2), -1), (key(1), 4)], [])
    assert ranker.rank(a, {}) == [key(1), key(3), key(2)]
    np.testing.assert_array_equal(ranker.score(a, {}), [4, 4, -1])
    b = direct.shortlist([], [key(5), key(1), key(5), key(3)])
    assert ranker.rank(b, {}) == [key(5), key(1), key(3)]
    np.testing.assert_array_equal(ranker.score(b, {}), [0.5, 1 / 3, 1])


def test_no_metadata_or_partial_evidence(weights):
    issuer = direct.DirectIssuer(weights[1])
    rows = direct.shortlist([(key(1), 3)], [key(2)])
    a = direct.Evidence(1, 0, 3, 0.5, -1.0, -2, -0.5)
    b = direct.Evidence(0, 0, 0, 0.01)
    ok = {key(1): a, key(2): b}
    for invalid in (
        {},
        {key(1): a},
        {**ok, "truth_key": key(1)},
        {**ok, key(2): a},
        {**ok, key(1): b},
        {**ok, key(1): a._asdict()},
        {**ok, key(1): a._replace(embedding=True)},
        {**ok, key(1): a._replace(agreement=np.nan)},
        {**ok, key(1): a._replace(ppm=np.inf)},
    ):
        with pytest.raises(ValueError):
            issuer.score(rows, invalid)
    for search, writer in (
        ([], [key(i) for i in range(17)]),
        ([], [key(0).lower()]),
        ([(key(0), True)], []),
        ([("wrong", 0)], []),
        ([(key(0), np.inf)], []),
        ({"truth": 1}, []),
    ):
        with pytest.raises(ValueError):
            direct.shortlist(search, writer)


def test_rank_packet_allows_only_matching_schema_and_folds(weights):
    _, packet = weights
    d = json.loads(packet)
    for changed in (
        {"label": "anything"},
        {"features": d["features"][::-1]},
        {"schema": 2},
        {"direct": d["direct"][:-1]},
        {"global": [row[:-1] for row in d["global"]]},
        {"global": [[True] * 6] * 5},
        {"global": [[np.inf] * 6] * 5},
        {"direct": [[-1] * 16] * 5},
    ):
        with pytest.raises(ValueError):
            direct.DirectIssuer(json.dumps({**d, **changed}).encode())
    for fold in (-1, 5, "0", False):
        with pytest.raises(ValueError):
            direct.DirectIssuer(packet, fold=fold)
    with pytest.raises(ValueError):
        direct.DirectIssuer(packet, variant="competitors")
    with pytest.raises(ValueError):
        direct.pack_weights(np.ones((5, 16)), np.ones((8, 6)))


def test_cached_fingerprint_projection_matches_independent_archived_specification():
    rng = np.random.default_rng(12)
    enc = {
        "mol_m2_weight_t": rng.normal(size=(2048, 256)).astype(np.float32),
        "mol_bias": rng.normal(size=256).astype(np.float32),
        "tau_joint": np.array([2.5]),
        "nb_coeff": np.array([0.04]),
        "z_spec": rng.normal(size=(1, 256)).astype(np.float32),
        "z_rank": rng.normal(size=(1, 2048)).astype(np.float32),
    }
    projector = direct.InverseProjection(
        enc["mol_m2_weight_t"], enc["mol_bias"], enc["tau_joint"][0], enc["nb_coeff"][0]
    )
    rows = direct.shortlist([(key(3), 2), (key(1), -2)], [key(1), key(2)])
    fp = rng.integers(0, 256, size=(3, 256), dtype=np.uint8)
    drawings = {k: bits for k, bits in zip(rows.keys, fp, strict=True)}
    drawings[key(2)] = drawings[key(2)].tobytes()
    phys = {key(3): (-3.0, -5.0, -7.0), key(1): (-4.0, -6.0, -8.0)}
    q = dict(z_spec=enc["z_spec"][0], z_rank=enc["z_rank"][0])
    obs = projector.evidence(rows, drawings, phys, **q)
    assert obs[key(3)][4:] == phys[key(3)] and obs[key(2)][4:] == (None, None, None)
    actual = [obs[k][:4] for k in rows.keys]
    np.testing.assert_array_equal(actual, inverse(fp, 0, enc)[:, :4])
    for bad in ({}, {**drawings, key(1): bytes(256)}, {**drawings, key(1): bytes(32)}):
        with pytest.raises(ValueError):
            projector.evidence(rows, bad, phys, **q)
    with pytest.raises(ValueError):
        projector.evidence(rows, drawings, {**phys, key(2): (1.0, 0.0, 0.0)}, **q)
    with pytest.raises(ValueError):
        projector.evidence(rows, drawings, phys, **{**q, "z_spec": np.ones(256)})


def test_issuer_has_no_archive_reader_or_training_imports():
    tree = ast.parse(Path(direct.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module in ("__future__", "collections.abc", "numbers", "typing")
        elif isinstance(node, ast.Import):
            assert {item.name for item in node.names} <= {"math", "numpy", "json", "re"}
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"open", "eval", "exec", "__import__"}
