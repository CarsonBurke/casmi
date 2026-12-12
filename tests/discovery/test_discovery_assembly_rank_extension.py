"""Extended proposal scores preserve the original denominator and independent endpoint controls."""

import numpy as np
import polars as pl
import pytest

from scripts.discovery import assembly_rank as original
from scripts.discovery import assembly_rank_expand as expansion
from scripts.discovery import assembly_rank_expand_judge as judge
from scripts.discovery import assembly_rank_reader as reader
from scripts.discovery.assembly_union import DENOMINATOR, ROLES


def test_alias_recovers_one_joint_vote_per_stream():
    graphs = {"x": (b"base", b"p"), "alias": (b"base", b"p"), "y": (b"second", b"q")}
    first = [["x", "alias"], ["x"], ["y"], ["y", "alias"]]
    scores = {"x": 2.0, "alias": 2.0, "y": 1.0}
    old, mass = original.graph_votes(first, graphs)
    _, (names, odds, _) = reader.weighted(first, expansion.WEIGHTS["replay"], graphs, scores)
    assert names == old
    np.testing.assert_array_equal(odds, np.log(mass / DENOMINATOR))
    _, (names, odds, _) = reader.weighted(first + [["alias", "x"]], expansion.WEIGHTS["plus"], graphs, scores)
    assert len(names) == 2
    np.testing.assert_allclose(sorted(np.exp(odds)), [4.0, 5.0])


def test_reader_accepts_no_unlogged_columns(tmp_path):
    (tmp_path / "truth_key.bin").touch()
    with pytest.raises(ValueError, match="unexpected"):
        reader.issue(tmp_path)


def test_masked_inputs_deduplicate_and_keep_unoffered_queries():
    offers = pl.DataFrame(
        {"molecule_id": ["A", "B"], **{k: [["x", None, "x"], []] for k in ROLES}, "extra": [["a"], []]}
    )
    outputs = expansion.requests(offers)
    assert outputs.columns == ["molecule_id", "names"]
    assert outputs["names"].to_list() == [["a", "x"], []]


def test_extension_refuses_unlocked_grade(tmp_path):
    (tmp_path / "issue.json").write_text("{}")
    with pytest.raises((ValueError, RuntimeError)):
        judge.lock(tmp_path)


def test_ballots_reject_extra_unbudgeted_candidates_and_implicit_weights():
    with pytest.raises(ValueError, match="over budget"):
        reader.weighted([["x"] * 26], (1,), {}, {})
    with pytest.raises(ValueError, match="invalid score"):
        reader.weighted([[]], (0,), {}, {})
    with pytest.raises(ValueError):
        reader.weighted([[]], (), {}, {})
