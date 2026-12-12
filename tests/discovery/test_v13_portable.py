"""The v13 hook accepts only aligned energy changes and paid extra candidates."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.v8_unify.replay import issue_top25_from_scores
from scripts.discovery.v13_portable_evidence import apply


@pytest.fixture
def rows():
    return pl.DataFrame(
        {
            "qid": [5, 5, 9],
            "smiles": ["CC", "OC", "N"],
            "ik14": ["b", "a", "c"],
            "member": [True, False, False],
        }
    ), np.array([1.0, 0.0, 0.0])


def test_control_is_identity(rows):
    slots, scores, report = apply(*rows, None)
    assert slots is rows[0] and scores is rows[1] and report == {"active": False, "added": 0, "changed": 0}


def test_source_merge_and_first_metric_hit(rows):
    def evidence(slots, scores, *, queries_path):
        assert queries_path == Path("queries") and "member" in slots
        assert not scores.flags.writeable
        return np.array([0.0, 2.0, 0.0]), pl.DataFrame(
            {"qid": [5, 5], "smiles": ["CO", "F"], "ik14": ["d", "e"], "score": [3.0, 1.5]}
        )

    slots, scores, report = apply(*rows, evidence, queries_path=Path("queries"))
    issued, _ = issue_top25_from_scores(
        slots, scores, key_map={"OC": "a", "CO": "a", "N": "c", "CC": "b", "F": "e"}
    )
    assert issued["smiles"].to_list() == [["CO", "F", "CC"], ["N"]]
    assert report == dict(active=True, changed=1, added=2)
    assert rows[0].height == 3 and rows[1].tolist() == [1.0, 0.0, 0.0]


@pytest.mark.parametrize("invalid", [np.ones(1), np.ones((3, 1)), np.ones(3, np.float32), np.full(3, np.nan)])
def test_misaligned_delta_refused(rows, invalid):
    with pytest.raises(ValueError, match="delta"):
        apply(*rows, lambda *_: (invalid, None))


@pytest.mark.parametrize(
    "bad", [{"qid": 42}, {"smiles": "C;O"}, {"smiles": ""}, {"score": np.inf}, {"ik14": None}]
)
def test_invalid_offer_refused(rows, bad):
    offer = pl.DataFrame([dict(qid=5, smiles="CN", ik14="e", score=3.0) | bad])
    with pytest.raises(ValueError, match="offer"):
        apply(*rows, lambda *_: (None, offer))


def test_visible_arms_once_no_hidden_diagnostics(rows, capsys):
    from scripts.discovery.v13_portable_counterfactual import issue

    calls = []

    def read(name):
        def evidence(slots, scores, **context):
            calls.append(name)
            return np.array([0.0, 3.0, 0.0]), None

        return evidence

    def issuer(slots, scores, *, key_map, workers):
        keys = key_map or {"OC": "a", "CC": "b", "N": "c"}
        return issue_top25_from_scores(slots, scores, key_map=keys, workers=workers)

    kw = dict(
        apply=apply,
        issuer=issuer,
        selected="final",
        plans={"original": {}, "final": {"model": 1.0}, "both": {"model": 0.25, "other": 1.0}},
        loader=read,
        workers=1,
    )
    _, values, visible = issue(*rows, visible=True, **kw)
    assert calls == ["model", "other"] and visible["smiles"][0].to_list() == ["OC", "CC"]
    text = capsys.readouterr().out
    assert "v13 contrasts" in text and '"first": 1' in text and "OC" not in text
    calls.clear()
    _, same, hidden = issue(*rows, visible=False, **kw)
    assert calls == ["model"] and np.array_equal(values, same) and visible.equals(hidden)
    assert not capsys.readouterr().out


def test_source_plans_fail_closed():
    from scripts.discovery.v13_portable import arm_source

    for invalid in ({"a": 0.0}, {"a": np.nan}, {"bad.name": 1.0}, {"unknown": 1.0}):
        with pytest.raises(ValueError):
            arm_source("selected", {"selected": invalid, "original": {}}, {"a": b"pass"})
