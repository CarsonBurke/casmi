"""Deep tails can add unseen graphs only. They never change established scores."""

import numpy as np
import polars as pl
import pytest

from scripts.discovery import assembly_rank_deep as deep
from scripts.discovery import assembly_rank_deep_judge as judge
from scripts.discovery.assembly_union import pad


def stream(*names):
    return [*names] + [None] * (deep.DEPTH - len(names))


def test_existing_graph_cannot_get_another_vote_or_claim_a_rank():
    codes = {"a": 1, "alias": 1, "x": 2, "x2": 2, "y": 3}
    supplement = deep.suffix(["a"], [stream("alias", "x", "x2", "y"), stream("a", "x2"), stream()], codes)
    assert len(supplement) == 2
    assert sum(v for name, v in supplement.items() if name in ("x", "x2")) == pytest.approx(4 / 26)
    assert supplement["y"] == pytest.approx(2 / 27)


def test_capped_suffix_and_exact_last_slot_vote():
    names = [str(i) for i in range(deep.DEPTH)]
    rows = [names, stream(), stream()]
    supplement = deep.suffix([], rows, {name: name for name in names})
    assert len(supplement) == 103 and "103" not in supplement
    assert supplement["102"] == 2 / 128
    with pytest.raises(ValueError, match="changed proposal"):
        deep.suffix([], [names[:-1], stream(), stream()], {name: name for name in names})


def test_relative_order_unchanged_and_score_guard():
    control = {
        "proposals": ["x", "a"],
        "rank_prior": [0.2, 0.1],
        "physical_score": [-1.0, 1.0],
        "joint": pad(["a", "x"]),
    }
    ranked = deep.allocate(control, {"z": 0.01}, {"x": 0.0, "a": 2.0, "z": 19.0})
    assert ranked == pad(["z", "a", "x"])
    with pytest.raises(ValueError, match="different head"):
        deep.allocate(control, {}, {"x": 1.0, "a": 2.0})
    with pytest.raises(ValueError, match="double counted"):
        deep.allocate(control, {"x": 0.2}, {"x": 0.0, "a": 2.0})


def test_no_original_choice_and_empty_deep_offers():
    control = {"proposals": [], "rank_prior": [], "physical_score": [], "joint": pad([])}
    assert deep.allocate(control, {}, {}) == pad([])
    assert deep.allocate(control, {"n": 0.1}, {"n": 1.0}) == pad(["n"])


def test_refuse_malformed_graph_and_unsigned_replay(tmp_path):
    table = pl.DataFrame({"smiles": ["a"], "code": [(129).to_bytes(4, "little")]})
    with pytest.raises(ValueError, match="unsupported"):
        deep.codebook(table)
    (tmp_path / "issue.json").write_text("{}")
    with pytest.raises((ValueError, RuntimeError)):
        judge.lock(tmp_path)
    np.testing.assert_array_equal(judge.supported([["x", "y"], ["y"]], [{"x"}, {"x"}]), [True, False])


def test_diagnostic_separates_displacement_and_tail_competition():
    from scripts.discovery.assembly_rank_deep_margin import ranks

    terms = (
        ["near", "answer", "other"],
        np.array([0.05, 0.04, 0.4]),
        np.array([1.0, 4.0, -4.0]),
        np.zeros(25),
    )
    # The answer is third by rank mass and first by compatibility but remains below all incumbents.
    assert ranks({"answer"}, False, terms)[:6] == [3, 3, 1, 1, 25, 26]
    with pytest.raises(ValueError, match="inconsistent replay"):
        ranks({"answer"}, True, terms)
