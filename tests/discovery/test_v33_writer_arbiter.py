"""Validate the single-file, NumPy-only issue path against independent fixtures."""

import json

import numpy as np
import polars as pl
import pytest

from scripts.discovery import verify_arbiter as verify

module = verify.standalone()


def parameters():
    return {
        "schema": module.SCHEMA,
        "global": [[1, 1, -i, 1, 0, 1] for i in range(5)],
        "gate": [[1, 1, -i, 1, 0, 1, -1, 0.5, 2] for i in range(5)],
    }


def build(variant="global", fold=0):
    return module.WriterArbiter(json.dumps(parameters()).encode(), variant=variant, fold=fold)


def test_numeric_payload_omits_everything_except_ranking_weights():
    source = parameters()
    fits = {
        name: {
            str(i): {
                "uid": "ignored",
                "coefficients": {**dict(zip(names, row, strict=True)), "outside": 42, "answer": "ignored"},
            }
            for i, row in enumerate(source[name])
        }
        for name, names in (("global", verify.reference.GLOBAL), ("gate", verify.reference.FEATURES))
    }
    assert json.loads(verify.pack(module, fits)) == source


@pytest.mark.parametrize("variant", ["global", "gate"])
def test_score_and_full_key_parity_including_cutoff_and_singletons(variant):
    search = [
        [("Z", 1.0), ("B", 2.0), ("B", -2.0), ("C", 2.0), ("A", 0.0)],
        [("X", 0.0)],
        [(str(i), float(i // 2)) for i in range(35)],
    ]
    writer = [["D", "C", "A"], ["Z"], ["X", "30", "2"]]
    ids = pl.Series("uid", ["a", "b", "c"])
    first = pl.DataFrame(
        [(uid, k, x) for uid, lst in zip(ids, search, strict=True) for k, x in lst],
        schema=["uid", "mk", "score"],
        orient="row",
    )
    second = pl.DataFrame(
        [(uid, k, i) for uid, lst in zip(ids, writer, strict=True) for i, k in enumerate(lst, 1)],
        schema=["uid", "mk", "writer_rank"],
        orient="row",
    )
    keys, d = verify.reference.design(ids, first, second)
    weights = np.asarray(parameters()[variant][2])
    expected = d.x[:, : len(weights)] @ weights
    model = build(variant, 2)
    all_keys = model.infer(search, writer, limit=None)
    _, actual, error = verify.verify(keys, d.start, all_keys, expected, 25)
    np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0)
    assert error <= 1e-13
    assert model.infer(search, writer) == [a[:25] for a in all_keys]
    assert model.infer((reversed(a) for a in search), writer, limit=None) == all_keys


def test_empty_sources_are_preserved_and_duplicates_compacted():
    model = build()
    out = model.infer([[("B", 0), ("B", 1), ("A", 1)], [], []], [[], ["C", "C", "A"], []])
    assert out == [[("A", 1.0), ("B", 1.0)], [("C", 1.0), ("A", 0.5)], []]
    assert model.infer([], []) == []
    assert model.infer([[("B", 2)]], [["X", "X", "B"]]) == model.infer([[("B", 2)]], [["X", "B"]])


def test_issuance_uses_lexical_order_for_exact_ties_only():
    model = build()
    answer = model.infer([[("B", 2.0)]], [["A"]])[0]
    assert answer == [("A", 0.0), ("B", 0.0)]
    close = model.infer([[("B", 1 + 1e-13), ("A", 1.0)]], [[]])[0]
    assert close[0].key == "B"


def test_default_for_new_keys_is_mean_logit_and_independent_of_other_owners():
    a = [[("X", 1.0), ("Y", 0.0)]]
    b = [["Z", "X"]]
    merged = build("gate", None).infer(a, b)[0]
    alone = [dict(build("gate", i).infer(a, b)[0]) for i in range(5)]
    for key, value in merged:
        assert value == pytest.approx(np.mean([x[key] for x in alone]))
    assert build("gate", None).infer(a + [[]], b + [["A"]])[0] == merged


def test_invalid_package_fields_and_crossfit_index():
    for change in (
        {"ids": []},
        {"schema": "unknown"},
        {"global": []},
        {"gate": [[1] * 8] * 5},
        {"global": [[float("nan")] * 6] * 5},
        {"global": [["1"] * 6] * 5},
        {"global": [[-1] * 6] * 5},
    ):
        package = json.dumps({**parameters(), **change}).encode()
        with pytest.raises(ValueError):
            module.WriterArbiter(package, variant="global")
    for bad in (-1, 5, False, 2.1):
        with pytest.raises(ValueError):
            build("gate", bad)
    with pytest.raises(ValueError):
        build("extra")


def test_invalid_list_inputs():
    model = build()
    with pytest.raises(ValueError):
        model.infer([[]], [])
    with pytest.raises(ValueError):
        model.infer([[]], [[]], limit=0)
    with pytest.raises(ValueError):
        model.infer([[]], [[str(i) for i in range(17)]])
    for value in (np.inf, -np.inf, np.nan, "1", True):
        with pytest.raises(ValueError):
            model.infer([[("A", value)]], [[]])
    for key in ("", "abc ", None):
        with pytest.raises(ValueError):
            model.infer([[]], [[key]])


def test_unknown_answer_bounds_cover_each_realizable_delta():
    x = verify.rank_bounds([["X", "Y"], []], [["Y", "Z"], []])
    assert x == {"min_rr": -0.25, "max_rr": 0.5, "overlap": 0.75, "top1_agreement": 0.5, "top1_changes": 1}
    with pytest.raises(ValueError):
        verify.rank_bounds([["X", "X"]], [[]])
